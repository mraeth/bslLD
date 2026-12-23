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
# (odd moments small); all x axes spectrally: one batched FFT of the M**_α and one inverse.
#
# The moments are one pass over f^* for the v∥ powers, then one kernel launch for all monomials (blocks of 16 accumulated
# in registers, one thread per point and block), packed as (points, monomials); everything else is on spatial arrays.

_ep_monomials(order) = [(p, q, m - p - q) for m = 0:order for p = m:-1:0 for q = (m-p):-1:0]

struct _MomentPredictor{B,T}
    M::B                             # the moments M_α of f^* in u, packed as (points, monomials), on the backend
    Rd::SMatrix{3,3,Float64,9}       # R(−δ)
    s::Float64                       # eas dt
    t::T                             # constant tables of the kick and the streaming series (`_ep_tables`)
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

# Moments ∫ u^α f dw of a kinetic species, b̂ = x̂3, for the monomials α = (p, q, r) in `mons`, with u = R(−eas phase) w
# (u3 = w3), packed as (points, monomials). Two stages: the powers of w3 (one pass over f), then the (w1, w2) weights
# U1^p U2^q on the x × v⊥ fields, _EP_BLOCK monomials at a time. In _EP_CHUNKS blocks of x points: the buffer of the w3 powers
# holds one block.
const _EP_CHUNKS = 8

function _ep_moments(sp::KineticSpecies, grid::Grid, phase, mons)
    f = sp.dist.data
    NX, NV = length(grid.xaxes), length(grid.vaxes)
    NV == 3 && grid.Bdir == 3 ||
        throw(ArgumentError("the moment predictor needs three velocity axes and b̂ = x̂3"))
    Ru = R(grid.Bdir, -gyro_angle(sp, phase))
    w = collect.(grid.vaxes)
    n1, n2, n3 = length.(w)
    U1 = [Ru[1, 1] * a + Ru[1, 2] * b for a in w[1], b in w[2]]
    U2 = [Ru[2, 1] * a + Ru[2, 2] * b for a in w[1], b in w[2]]
    xs = size(f)[1:NX]
    nx, n12 = prod(xs), n1 * n2
    nm = length(mons)
    rmax = maximum(α -> α[3], mons)
    be = get_backend(f)
    # weight rows sorted by the v∥ power r, in blocks of NB with one r each; col: row → output column
    col = Int32[j for r = 0:rmax for j = 1:nm if mons[j][3] == r]
    Wh = zeros(nm, n12)
    Threads.@threads for row in eachindex(col)
        p, q, _ = mons[col[row]]
        Wh[row, :] .= vec(U1 .^ p .* U2 .^ q)
    end
    boff, bj0, bj1 = Int32[], Int32[], Int32[]
    lo = 1
    while lo <= nm
        r = mons[col[lo]][3]
        hi = lo
        while hi < nm && hi - lo + 1 < _EP_BLOCK && mons[col[hi+1]][3] == r
            hi += 1
        end
        push!(boff, r * n12)
        push!(bj0, lo - 1)
        push!(bj1, hi)
        lo = hi + 1
    end
    out = similar(f, nx, nm)
    dv = prod(grid.delta[(NX+1):(NX+NV)])
    up(a) = _on(f, a)
    Wd, boffd, bj0d, bj1d, cold, w3 =
        up(Wh), up(boff), up(bj0), up(bj1), up(col), _on(f, w[3])
    nc = cld(nx, min(_EP_CHUNKS, nx))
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
    _moment_predictor(sp, grid, dt, phase, order, cache = Dict())

Predictor of the density of the kinetic species `sp` (holding f^* after X(dt/2)) after C X(dt/2), from its moments up
to `order`; see [`_predict_density`](@ref). `cache` keeps the tables that do not depend on the step.
"""
function _moment_predictor(
    sp::KineticSpecies,
    grid::Grid,
    dt,
    phase,
    order::Integer,
    cache = Dict(),
)
    f = sp.dist.data
    p½ = _phase_half(sp, grid, dt, phase)
    p¾ = _kinetic_time(sp, grid, dt, phase, 0.75, 0.5).phase
    vτ = thermal_velocity(sp) * dt / 2
    key = (:moment_tables, typeof(f), size(f), Tuple(grid.delta), order, vτ)
    return _MomentPredictor(
        _ep_moments(sp, grid, p¾, _ep_monomials(order)),
        R(grid.Bdir, -gyro_angle(sp, p¾ - p½)),
        electric_acceleration_scale(sp) * dt,
        get!(() -> _ep_tables(f, grid, _ep_monomials(order), vτ), cache, key),
    )
end

# The predictor of the species, or nothing (trial push).
_moment_predictor(sp, grid, dt, phase, solver::ESChargeForm) =
    solver.ion_response === :moments && sp isa KineticSpecies ?
    _moment_predictor(sp, grid, dt, phase, solver.ion_moment_order, solver.cache) : nothing

# The constant tables, on the backend of f:
#   ptr, js, cs, g   the kick M**_k = Σ_n c_n d^γ_n M_{j_n}: per monomial k the terms ptr[k] … ptr[k+1] − 1 with the source
#                    monomial j, the coefficient c and the exponents γ;
#   lower            per axis l, (the column of the monomial α − e_l, the factor α_l): ∂M**_α/∂d_l = α_l M**_{α−e_l};
#   S                per x axis the factor (−vτ i k)^p/p! of the streaming series, shaped to broadcast against (k, monomials).
function _ep_tables(f, grid, mons, vτ)
    idx = Dict(α => j for (j, α) in enumerate(mons))
    ptr, js, cs, g = Int32[1], Int32[], Float64[], NTuple{3,Int32}[]
    for α in mons
        for β in mons
            all(β .<= α) || continue
            push!(js, idx[β])
            push!(cs, prod(binomial.(α, β)))
            push!(g, α .- β)
        end
        push!(ptr, length(js) + 1)
    end
    up(a) = _on(f, a)
    lower = ntuple(3) do l
        e = ntuple(==(l), 3)
        (
            up(Int32[α[l] > 0 ? idx[α .- e] : 1 for α in mons]),
            up(Float64[α[l] for _ = 1:1, α in mons]),
        )
    end
    nx = length(grid.xaxes)
    x = zeros(Tuple(length.(grid.xaxes)))
    S = ntuple(3) do d
        k = d <= nx ? spectral_wavenumbers(x, grid, d) : zeros(1)     # no x3 axis: k = 0
        s = [(-vτ * im * κ)^α[d] / factorial(α[d]) for κ in k, α in mons]
        up(reshape(s, ntuple(i -> i == d ? length(k) : 1, nx)..., :))
    end
    gs = ntuple(l -> up(getindex.(g, l)), 3)
    return (; ptr = up(ptr), js = up(js), cs = up(cs), g = gs, lower, S)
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

# The kick displacement d = s R(−δ) E, three vectors over the points.
_ep_displacement(P::_MomentPredictor, E) =
    ntuple(i -> P.s .* sum(j -> P.Rd[i, j] .* vec(E[j].data), 1:3), 3)

# M** after the kick by the field E (a VectorField on the backend), packed (points, monomials).
function _ep_kicked(P::_MomentPredictor, E)
    M, t = P.M, P.t
    out = similar(M)
    be = get_backend(M)
    d = _ep_displacement(P, E)
    _ep_poly_kernel!(be)(out, M, d..., t.ptr, t.js, t.cs, t.g...; ndrange = size(M))
    KernelAbstractions.synchronize(be)
    return out
end

# The density Σ_α S_α ∂^α K_α from the packed kicked moments K.
function _ep_stream(P::_MomentPredictor, K, xs)
    nx = length(xs)
    K̂ = _planned_fft(complex(reshape(K, xs..., :)), 1:nx)
    K̂ .*= .*(P.t.S...)
    return real(_planned_fft(dropdims(sum(K̂; dims = nx + 1); dims = nx + 1), 1:nx, true))
end

"""
    _predict_density(P::_MomentPredictor, E)

Density after C X(dt/2) with the stage field E (= −∇φ, on the backend), from the moments of f^*.
"""
_predict_density(P::_MomentPredictor, E) = _ep_stream(P, _ep_kicked(P, E), size(E[1].data))

"""
    _predict_density_jacobian(P::_MomentPredictor, E)

The linearisation of [`_predict_density`](@ref) at the field E (Newton operator of the stage solve): a function
δE ↦ δn = Σ_l stream(∂M**/∂d_l δd_l) (δE a VectorField on the backend).
"""
function _predict_density_jacobian(P::_MomentPredictor, E)
    K = _ep_kicked(P, E)
    ∂K = map(((col, fac),) -> K[:, col] .* fac, P.t.lower)
    return δE -> begin
        δd = _ep_displacement(P, δE)
        _ep_stream(P, .+(map((a, b) -> a .* b, ∂K, δd)...), size(δE[1].data))
    end
end
