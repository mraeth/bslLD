# Moment predictor of the ES stage solve (`ESChargeForm(ion_response = :moments)`): the density of a kinetic species
# after C X(dt/2) at a trial potential, from velocity moments of the saved state f^* instead of a trial push.
#
# f^* is stored in the frame velocity w. The second X(dt/2) streams x with vth u, u = R(−eas p¾) w the lab velocity at
# the gyro-angle p¾ of that half step. The kick (advectV! at the stage angle p½) shifts the lab velocity by eas dt E;
# in u this is d = R(−δ) eas dt E, δ = eas (p¾ − p½). The moments of the kicked f in u are exact polynomials in d of
# the moments M_α = ∫ u^α f^* dw (α = (p, q, r)):
#
#   M**_α = Σ_{β ≤ α} C(α, β) d^{α−β} M_β.
#
# Periodic x1 (Fourier ions): the free streaming over τ = dt/2 is the series
#
#   n^{n+1} = Σ_α (−vth τ)^{|α|}/α! ∂^α M**_α,
#
# truncated at |α| = order: relative error ≈ (kτ)⁴/8 at order 3 and 4, (kτ)⁶/48 at order 5 for f^* near a Maxwellian
# (odd moments small); all axes spectrally.
#
# The moments are one pass over f^* for the v∥ powers, then one kernel launch for all monomials (blocks of 16 accumulated
# in registers, one thread per point and block), packed as (points, monomials); everything else is on spatial arrays.

_ep_monomials(order) = [(p, q, m - p - q) for m = 0:order for p = m:-1:0 for q = (m-p):-1:0]

struct _MomentPredictor{A,B,T,XS}
    M::Vector{A}                     # M_α of f^* in u, spatial arrays on the backend
    xs::XS                           # the spatial shape
    mons::Vector{NTuple{3,Int}}
    Rd::SMatrix{3,3,Float64,9}       # R(−δ)
    s::Float64                       # eas dt
    vτ::Float64                      # vth dt/2
    Mk::B                            # the moments packed as (points, monomials)
    tl::T                            # term lists of the kick and its derivatives (`_ep_terms`), on the backend
    xop::Base.RefValue{Any}          # x1 operators and y, z series coefficients for a geometry (`_ep_xop`), cached
end

# From the packed moments `Mall` (points × monomials, `_ep_moments_packed`) of the spatial shape xs.
function _MomentPredictor(Mall, xs, mons, Rd, s, vτ, xop)
    M = [reshape(view(Mall, :, j), xs) for j in eachindex(mons)]
    return _MomentPredictor(M, xs, mons, Rd, s, vτ, Mall, _ep_terms(mons, Mall), xop)
end

@inline _ep_fma_block(acc::NTuple{NB,T}, fv, Wt, j0, iv, nj) where {NB,T} = ntuple(
    b -> j0 + b <= nj ? muladd(fv, @inbounds(Wt[j0+b, iv]), acc[b]) : acc[b],
    Val(NB),
)

# out[c0 + c, col[j0 + b]] = scale Σ_iv F[c, off_k + iv] Wt[j0 + b, iv] for the block k = 1, 2, … (second index) of NB
# weight rows j0 + 1 … j1 (all with the same v∥ power, i.e. offset off_k into F): F is read once per block, the NB sums
# stay in registers; all blocks in one launch.
@kernel function _ep_moments_kernel!(
    out,
    @Const(F),
    @Const(Wt),
    @Const(boff),
    @Const(bj0),
    @Const(bj1),
    @Const(col),
    nv,
    scale,
    c0,
    ::Val{NB},
) where {NB}
    c, k = @index(Global, NTuple)
    off, j0, j1 = boff[k], bj0[k], bj1[k]
    acc = ntuple(_ -> zero(eltype(out)), Val(NB))
    for iv = 1:nv
        acc = _ep_fma_block(acc, F[c, off+iv], Wt, j0, iv, j1)
    end
    for b = 1:NB
        j0 + b <= j1 && (out[c0+c, col[j0+b]] = scale * acc[b])
    end
end

@inline _ep_pow_block(acc::NTuple{R,T}, fv, w) where {R,T} =
    ntuple(r -> muladd(fv, w^(r - 1), acc[r]), Val(R))

# G[c, i, r] = Σ_k w3[k]^(r−1) f[c0 + c, i, k]: the v∥ powers 0 … R − 1 of the x points c0 + 1, …, one pass over f.
@kernel function _ep_vpar_kernel!(G, @Const(f), @Const(w3), c0, ::Val{R}) where {R}
    c, i = @index(Global, NTuple)
    acc = ntuple(_ -> zero(eltype(G)), Val(R))
    for k = 1:size(f, 3)
        acc = _ep_pow_block(acc, f[c0+c, i, k], w3[k])
    end
    for r = 1:R
        G[c, i, r] = acc[r]
    end
end

const _EP_BLOCK = 16

# Moments ∫ W(w1, w2) w3^r f dw of a kinetic species, b̂ = x̂3, for the monomials α = (p, q, r) in `mons` and each weight
# function in `wfuns`: wfun(U1, U2, p, q) → the n1 × n2 weights on the (w1, w2) grid, with U1, U2 the components of
# u = R(−eas phase) w there (u3 = w3). Packed as (points, (weight function, monomial)), column (i − 1) nm + j. Two
# stages: the powers of w3 (one pass over f), then the (w1, w2) weights on the x × v⊥ fields, NB at a time.
_ep_plain(U1, U2, p, q) = U1 .^ p .* U2 .^ q

# The same as one vector of spatial arrays per weight function (tests).
function _ep_moments(sp::KineticSpecies, grid::Grid, phase, mons, wfuns = (_ep_plain,))
    Mall = _ep_moments_packed(sp, grid, phase, mons, wfuns)
    xs = size(sp.dist.data)[1:length(grid.xaxes)]
    nm = length(mons)
    return [[reshape(Mall[:, (i-1)*nm+j], xs) for j = 1:nm] for i in eachindex(wfuns)]
end

function _ep_moments_packed(
    sp::KineticSpecies,
    grid::Grid,
    phase,
    mons,
    wfuns = (_ep_plain,);
    chunks::Int = 8,
)
    f = sp.dist.data
    NX, NV = length(grid.xaxes), length(grid.vaxes)
    NV == 3 && grid.Bdir == 3 ||
        throw(ArgumentError("the moment predictor needs three velocity axes and b̂ = x̂3"))
    Ru = R(grid.Bdir, -electric_acceleration_scale(sp) * phase)
    w = collect.(grid.vaxes)
    n1, n2, n3 = length.(w)
    U1 = [Ru[1, 1] * a + Ru[1, 2] * b for a in w[1], b in w[2]]
    U2 = [Ru[2, 1] * a + Ru[2, 2] * b for a in w[1], b in w[2]]
    xs = size(f)[1:NX]
    nx, n12 = prod(xs), n1 * n2
    nm, nk = length(mons), length(wfuns)
    rmax = maximum(α -> α[3], mons)
    be = get_backend(f)
    # weight rows sorted by the v∥ power r, in blocks of NB with one r each; col: row → output column
    rows = [(r, i, j) for r = 0:rmax for i = 1:nk for j = 1:nm if mons[j][3] == r]
    Wh = zeros(length(rows), n12)
    Threads.@threads for row in eachindex(rows)
        r, i, j = rows[row]
        Wh[row, :] .= vec(wfuns[i](U1, U2, mons[j][1], mons[j][2]))
    end
    col = Int32[(i - 1) * nm + j for (r, i, j) in rows]
    boff, bj0, bj1 = Int32[], Int32[], Int32[]
    lo = 1
    while lo <= length(rows)
        r = rows[lo][1]
        hi = lo
        while hi < length(rows) && hi - lo + 1 < _EP_BLOCK && rows[hi+1][1] == r
            hi += 1
        end
        push!(boff, r * n12)
        push!(bj0, lo - 1)
        push!(bj1, hi)
        lo = hi + 1
    end
    out = similar(f, nx, nm * nk)
    dv = prod(grid.delta[(NX+1):(NX+NV)])
    up(a) = _on(f, a)
    Wd, boffd, bj0d, bj1d, cold, w3 =
        up(Wh), up(boff), up(bj0), up(bj1), up(col), _on(f, w[3])
    # in chunks of x points: G holds the v∥ powers of one chunk (R/n3 of f for all x at once)
    nc = cld(nx, max(1, min(chunks, nx)))
    G = similar(f, nc, n12, rmax + 1)
    G2 = reshape(G, nc, :)
    f3 = reshape(f, nx, n12, n3)
    for c0 = 0:nc:(nx-1)
        len = min(nc, nx - c0)
        _ep_vpar_kernel!(be)(G, f3, w3, c0, Val(rmax + 1); ndrange = (len, n12))
        _ep_moments_kernel!(be)(
            out,
            G2,
            Wd,
            boffd,
            bj0d,
            bj1d,
            cold,
            n12,
            dv,
            c0,
            Val(_EP_BLOCK);
            ndrange = (len, length(boff)),
        )
    end
    KernelAbstractions.synchronize(be)
    return out
end

"""
    _moment_predictor(sp, grid, dt, phase, order; chunks = 8, xop = Ref{Any}(nothing))

Predictor of the density of the kinetic species `sp` (holding f^* after X(dt/2)) after C X(dt/2), from its moments up
to `order` (all axes spectrally); see [`_predict_density`](@ref). The moment pass runs in `chunks` blocks of x points
(pointwise in x: the same result), with the buffer of the v∥ powers of one block. `xop`: the cache of the x operators.
"""
function _moment_predictor(
    sp::KineticSpecies,
    grid::Grid,
    dt,
    phase,
    order::Integer;
    chunks::Int = 8,
    xop = Ref{Any}(nothing),
)
    eas, vth = electric_acceleration_scale(sp), thermal_velocity(sp)
    p½ = _phase_half(sp, grid, dt, phase)
    p¾ = _kinetic_time(sp, grid, dt, phase, 0.75, 0.5).phase
    mons = _ep_monomials(order)
    Mall = _ep_moments_packed(sp, grid, p¾, mons; chunks)
    return _MomentPredictor(
        Mall,
        size(sp.dist.data)[1:length(grid.xaxes)],
        mons,
        R(grid.Bdir, -eas * (p¾ - p½)),
        eas * dt,
        vth * dt / 2,
        xop,
    )
end

# The predictor of the species, or nothing (trial push).
_moment_predictor(sp, grid, dt, phase, solver::ESChargeForm) =
    solver.ion_response === :moments && sp isa KineticSpecies ?
    _moment_predictor(
        sp,
        grid,
        dt,
        phase,
        solver.ion_moment_order;
        chunks = solver.moment_chunks,
        xop = solver.xopcache,
    ) : nothing

# Term lists of M**_k = Σ_n c_n d^γ_n M_{j_n} (the kick, `lists[1]`) and of its derivatives ∂M**_k/∂d_l (`lists[1 + l]`):
# per monomial k the terms ptr[k] … ptr[k+1] − 1 with the source monomial j, coefficient c and exponents γ, on the backend
# of `like`.
function _ep_terms(mons, like)
    idx = Dict(α => j for (j, α) in enumerate(mons))
    lists = map(0:3) do l
        ptr, js, cs, g = [1], Int32[], Float64[], NTuple{3,Int32}[]
        for α in mons
            for β in mons
                all(β .<= α) || continue
                γ = α .- β
                c = prod(binomial.(α, β))
                if l > 0
                    γ[l] == 0 && continue
                    c *= γ[l]
                    γ = γ .- ntuple(m -> m == l ? 1 : 0, 3)
                end
                push!(js, idx[β])
                push!(cs, c)
                push!(g, γ)
            end
            push!(ptr, length(js) + 1)
        end
        up(a) = _on(like, a)
        (
            ptr = up(Int32.(ptr)),
            js = up(js),
            cs = up(cs),
            g1 = up(first.(g)),
            g2 = up(getindex.(g, 2)),
            g3 = up(last.(g)),
        )
    end
    return lists
end

@inline _ep_pw(x, n) = (y = one(x); for _ = 1:n
    y *= x
end; y)

# out[i, k] = Σ_n c_n d1^γ1 d2^γ2 d3^γ3 M[i, j_n] over the terms of monomial k.
@kernel function _ep_poly_kernel!(
    out,
    @Const(M),
    @Const(d1),
    @Const(d2),
    @Const(d3),
    @Const(ptr),
    @Const(js),
    @Const(cs),
    @Const(g1),
    @Const(g2),
    @Const(g3),
)
    i, k = @index(Global, NTuple)
    a, b, c = d1[i], d2[i], d3[i]
    acc = zero(eltype(out))
    for n = ptr[k]:(ptr[k+1]-1)
        acc += cs[n] * _ep_pw(a, g1[n]) * _ep_pw(b, g2[n]) * _ep_pw(c, g3[n]) * M[i, js[n]]
    end
    out[i, k] = acc
end

function _ep_poly(M, d, t)
    out = similar(M)
    be = get_backend(M)
    _ep_poly_kernel!(be)(
        out,
        M,
        d...,
        t.ptr,
        t.js,
        t.cs,
        t.g1,
        t.g2,
        t.g3;
        ndrange = size(M),
    )
    KernelAbstractions.synchronize(be)
    return out
end

_ep_field(E) = (vec(E[1].data), vec(E[2].data), vec(E[3].data))
_ep_rot(Rm, s, e, i) = s .* (Rm[i, 1] .* e[1] .+ Rm[i, 2] .* e[2] .+ Rm[i, 3] .* e[3])

# M** after the kick by the field E (a VectorField on the backend), packed (points, monomials).
function _ep_kicked_packed(P::_MomentPredictor, E)
    e = _ep_field(E)
    d = ntuple(i -> _ep_rot(P.Rd, P.s, e, i), 3)
    return _ep_poly(P.Mk, d, P.tl[1])
end

_ep_ipow(k, n) = (y = one(complex(eltype(k))) .+ 0 .* k; for _ = 1:n
    y = y .* (im .* k)
end; y)   # (ik)^n

# The streaming as X_{qr} = Σ_n A_n M**_{k_n} along x1 (A_n = (−vth τ)^p/p! D^p: N1 × N1, D the x1 derivative of the
# geometry), then the x2, x3 series Σ_{qr} S_{qr} X_{qr}, S_{qr} = (−vth τ)^{q+r}/(q! r!) (ik2)^q (ik3)^r. Built on the
# host for the geometry g, uploaded once and cached in `P.xop` (the cache of the solver, since the predictor is rebuilt
# every step: the operators depend on the grid, the monomials and vτ, not on the step).
function _ep_xop(P::_MomentPredictor, g::_ESGeometry)
    key = (typeof(g.Dd), g.D, g.k, P.mons, P.vτ)
    c = P.xop[]
    c !== nothing && isequal(c.key, key) && return c
    qrs = unique((α[2], α[3]) for α in P.mons)
    mats, ks, ptr = Matrix{Float64}[], Int32[], Int32[1]
    for (q, r) in qrs
        for (k, α) in enumerate(P.mons)
            α[2] == q && α[3] == r || continue
            push!(mats, ((-P.vτ)^α[1] / factorial(α[1])) .* g.D^α[1])
            push!(ks, k)
        end
        push!(ptr, length(ks) + 1)
    end
    S = zeros(ComplexF64, length(qrs), size(g.k)...)
    for (n, (q, r)) in enumerate(qrs), J in CartesianIndices(g.k)
        k2, k3 = g.k[J]
        S[n, J] =
            (-P.vτ)^(q + r) / (factorial(q) * factorial(r)) * (im * k2)^q * (im * k3)^r
    end
    up(x) = _on(g.Dd, x)
    c = (
        key = key,
        A = up(reduce((x, y) -> cat(x, y; dims = 3), mats)),
        ptr = up(ptr),
        ks = up(ks),
        S = up(reshape(S, 1, size(S)...)),
        nqr = length(qrs),
    )
    P.xop[] = c
    return c
end

# X[i1, n, r] = Σ_{terms of qr n} Σ_j A[i1, j, term] K[j, r, k] (K the packed kicked moments as (N1, rest, monomials)).
@kernel function _ep_xsweep_kernel!(X, @Const(A), @Const(K), @Const(ptr), @Const(ks))
    i1, n, r = @index(Global, NTuple)
    acc = zero(eltype(X))
    for t = ptr[n]:(ptr[n+1]-1)
        k = ks[t]
        for j in axes(A, 2)
            acc += A[i1, j, t] * K[j, r, k]
        end
    end
    X[i1, n, r] = acc
end

# The density from the packed kicked moments K: x1 by the operators of `_ep_xop`, then the x2, x3 series in Fourier space
# (one batched FFT).
function _ep_stream_packed(P::_MomentPredictor, K, g::_ESGeometry)
    c = _ep_xop(P, g)
    xs = P.xs
    N1, nr = xs[1], prod(xs[2:end])
    K3 = reshape(K, N1, nr, :)
    X = similar(K, N1, c.nqr, nr)
    be = get_backend(X)
    _ep_xsweep_kernel!(be)(X, c.A, K3, c.ptr, c.ks; ndrange = size(X))
    KernelAbstractions.synchronize(be)
    X̂ = reshape(
        _planned_fft(complex(reshape(X, N1 * c.nqr, xs[2:end]...)), 2:g.nx),
        N1,
        c.nqr,
        xs[2:end]...,
    )
    n̂ = sum(c.S .* X̂; dims = 2)
    return real(_planned_fft(reshape(n̂, xs), 2:g.nx, true))
end

"""
    _predict_density(P::_MomentPredictor, E, g)

Density after C X(dt/2) with the stage field E (= −∇φ, on the backend), from the moments of f^*.
"""
_predict_density(P::_MomentPredictor, E, g::_ESGeometry) =
    _ep_stream_packed(P, _ep_kicked_packed(P, E), g)

# Linearisation of the predicted density at the field E (Newton operator of the stage solve): the kicked moments are
# polynomials in d = s R(−δ) E, so δM**_α = Σ_j δE_j L_{α,j} with L_{α,j} = s Σ_i Rd[i, j] ∂M**_α/∂d_i. The coefficient
# fields L are formed once at E (`_ep_terms` lists of the derivatives); the streaming is linear in M**.
function _ep_jacobian_fields(P::_MomentPredictor, E)
    e = _ep_field(E)
    d = ntuple(i -> _ep_rot(P.Rd, P.s, e, i), 3)
    Kd = ntuple(l -> _ep_poly(P.Mk, d, P.tl[1+l]), 3)
    return ntuple(3) do j
        P.s .* (P.Rd[1, j] .* Kd[1] .+ P.Rd[2, j] .* Kd[2] .+ P.Rd[3, j] .* Kd[3])
    end
end

"""
    _predict_density_jacobian(P::_MomentPredictor, E, g)

The linearisation of [`_predict_density`](@ref) at the field E: a function δE ↦ δn (δE a VectorField on the backend).
"""
function _predict_density_jacobian(P::_MomentPredictor, E, g::_ESGeometry)
    L = _ep_jacobian_fields(P, E)
    return δE -> (
        e = _ep_field(δE);
        _ep_stream_packed(P, L[1] .* e[1] .+ L[2] .* e[2] .+ L[3] .* e[3], g)
    )
end
