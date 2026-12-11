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
# Walls (`Kinetic(dist; boundary = Mirror(), method = Lagrange(W))` along x1): x1 reproduces the push. Per velocity point the push
# shifts by s = κ u1, κ = vth τ/Δx1 (one sub-step, |s| ≤ 1), and evaluates f_j ← Σ_m w_m(α) f_{j−c+m−1−W/2} with
# c = floor(s), α = s − c; before the sweep it sets the wall nodes to the mean of f(v) and f(Rv), R the reflection
# (u1, u2) → (−u1, −u2), and fills the halo by f_{1−h}(v) = f_{1+h}(Rv), f_{N+h}(v) = f_{N−h}(Rv). For s ≥ 0 (c = 0)
# and s < 0 (c = −1) the weights are polynomials of degree W − 1 in s, so the x1 sweep acts on the half-range moments
# M^±_α = ∫_{u1 ≷ 0} u^α f dw with p ≤ W − 1 exactly; the reflection maps M^± to (−1)^{p+q} M^∓. x2, x3 use the series
# above in (q, r), q + r ≤ order. The kick: the binomial shift of M^± misses the grid points that the push's spectral v
# shift moves across u1 = 0, an error linear in the kick that grows with k_x (3e-3 at |k⊥| ≈ 9 on the case grid);
# edge-correction moments with the push's spectral v derivative remove it to first order in the kick
# (`_ep_half_weights`). Point-mirror walls (`PointMirror()` with Lagrange(W)): the image is (x1, x2, v⊥) → (2x_w − x1, −x2, −v⊥), so the
# partner half enters the wall and halo rows at the x2-reflected column (`_ep_xop`, `_ep_xsweep_kernel!`).
#
# The moments are one pass over f^* for the v∥ powers, then one kernel launch for all monomials (blocks of 16 accumulated
# in registers, one thread per point and block), packed as (points, monomials); everything else is on spatial arrays.

_ep_monomials(order) = [(p, q, m - p - q) for m in 0:order for p in m:-1:0 for q in (m-p):-1:0]
_ep_wall_monomials(order, W) = [(p, q, m - q) for m in 0:order for q in m:-1:0 for p in 0:W-1]

struct _MomentPredictor{A,X,B,T}
    M::Vector{A}                     # M_α of f^* in u (walls: M^+_α), spatial arrays on the backend
    Mm::Vector{A}                    # walls: M^-_α; empty otherwise
    C::Vector{Vector{A}}             # walls: edge corrections (C^+_1, C^+_2, C^-_1, C^-_2) per α; empty otherwise
    Rk::SMatrix{3,3,Float64,9}       # R(eas p½): the kick in the frame velocity w
    mons::Vector{NTuple{3,Int}}
    Rd::SMatrix{3,3,Float64,9}       # R(−δ)
    s::Float64                       # eas dt
    vτ::Float64                      # vth dt/2
    xw::X                            # walls: (κ, weight coefficients a[σ][m, p+1], offsets) or nothing
    Mk::Vector{B}                    # the moments packed as (points, monomials), one per half (periodic: one)
    Ck::Vector{NTuple{2,B}}          # walls: the edge corrections (C_1, C_2) packed, per half; empty otherwise
    tl::T                            # term lists of the kick and its derivatives (`_ep_terms`), on the backend
    xop::Base.RefValue{Any}          # x1 operators and y, z series coefficients for a geometry (`_ep_xop`), cached
end

# From the packed moments `Mall` (points × (weight function, monomial), `_ep_moments_packed`) of the spatial shape xs:
# weight function 1 (periodic: the only one; walls: M^+), 2 (M^-), 3–6 (C^+_1, C^+_2, C^-_1, C^-_2).
function _MomentPredictor(Mall, xs, Rk, mons, Rd, s, vτ, xw)
    nm = length(mons)
    blk(i) = Mall[:, (i-1)*nm+1:i*nm]
    spatial(Mb) = [reshape(view(Mb, :, j), xs) for j in 1:nm]
    nk = size(Mall, 2) ÷ nm
    Mk = nk == 1 ? [blk(1)] : [blk(1), blk(2)]
    Ck = nk == 1 ? NTuple{2,eltype(Mk)}[] : [(blk(3), blk(4)), (blk(5), blk(6))]
    M, Mm = spatial(Mk[1]), nk == 1 ? empty(spatial(Mk[1])) : spatial(Mk[2])
    C = nk == 1 ? typeof(M)[] : [spatial(Ck[1][1]), spatial(Ck[1][2]), spatial(Ck[2][1]), spatial(Ck[2][2])]
    return _MomentPredictor(M, Mm, C, Rk, mons, Rd, s, vτ, xw, Mk, Ck, _ep_terms(mons, Mk[1]), Ref{Any}(nothing))
end

# Coefficients of the Lagrange(W) weights of bslLD's x1 sweep as polynomials in the shift s: w_m = Σ_p a[m, p+1] s^p,
# for s ≥ 0 (σ = 1, c = 0, α = s) and s < 0 (σ = 2, c = −1, α = s + 1). Node of weight m: j + o_σ + m − 1 − W/2.
function _ep_lagrange_coeffs(W)
    mul(a, b) = [sum(a[i] * b[k-i+1] for i in max(1, k - length(b) + 1):min(k, length(a))) for k in 1:length(a)+length(b)-1]
    map((W ÷ 2, W ÷ 2 - 1)) do c0                    # u = W/2 − α = c0 − s
        a = zeros(W, W)
        for m in 1:W
            poly = [1.0]
            for k in 0:W-1
                k == m - 1 && continue
                poly = mul(poly, [(c0 - k) / (m - 1 - k), -1 / (m - 1 - k)])
            end
            a[m, :] .= poly
        end
        a
    end
end

@inline _ep_fma_block(acc::NTuple{NB,T}, fv, Wt, j0, iv, nj) where {NB,T} =
    ntuple(b -> j0 + b <= nj ? muladd(fv, @inbounds(Wt[j0+b, iv]), acc[b]) : acc[b], Val(NB))

# out[c0 + c, col[j0 + b]] = scale Σ_iv F[c, off_k + iv] Wt[j0 + b, iv] for the block k = 1, 2, … (second index) of NB
# weight rows j0 + 1 … j1 (all with the same v∥ power, i.e. offset off_k into F): F is read once per block, the NB sums
# stay in registers; all blocks in one launch.
@kernel function _ep_moments_kernel!(out, @Const(F), @Const(Wt), @Const(boff), @Const(bj0), @Const(bj1), @Const(col), nv,
                                     scale, c0, ::Val{NB}) where {NB}
    c, k = @index(Global, NTuple)
    off, j0, j1 = boff[k], bj0[k], bj1[k]
    acc = ntuple(_ -> zero(eltype(out)), Val(NB))
    for iv in 1:nv
        acc = _ep_fma_block(acc, F[c, off+iv], Wt, j0, iv, j1)
    end
    for b in 1:NB
        j0 + b <= j1 && (out[c0+c, col[j0+b]] = scale * acc[b])
    end
end

@inline _ep_pow_block(acc::NTuple{R,T}, fv, w) where {R,T} = ntuple(r -> muladd(fv, w^(r - 1), acc[r]), Val(R))

# G[c, i, r] = Σ_k w3[k]^(r−1) f[c0 + c, i, k]: the v∥ powers 0 … R − 1 of the x points c0 + 1, …, one pass over f.
@kernel function _ep_vpar_kernel!(G, @Const(f), @Const(w3), c0, ::Val{R}) where {R}
    c, i = @index(Global, NTuple)
    acc = ntuple(_ -> zero(eltype(G)), Val(R))
    for k in 1:size(f, 3)
        acc = _ep_pow_block(acc, f[c0+c, i, k], w3[k])
    end
    for r in 1:R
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
    return [[reshape(Mall[:, (i-1)*nm+j], xs) for j in 1:nm] for i in eachindex(wfuns)]
end

function _ep_moments_packed(sp::KineticSpecies, grid::Grid, phase, mons, wfuns = (_ep_plain,))
    f = sp.dist.data
    NX, NV = length(grid.xaxes), length(grid.vaxes)
    NV == 3 && grid.Bdir == 3 || throw(ArgumentError("the moment predictor needs three velocity axes and b̂ = x̂3"))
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
    rows = [(r, i, j) for r in 0:rmax for i in 1:nk for j in 1:nm if mons[j][3] == r]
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
        push!(boff, r * n12); push!(bj0, lo - 1); push!(bj1, hi)
        lo = hi + 1
    end
    out = similar(f, nx, nm * nk)
    dv = prod(grid.delta[NX+1:NX+NV])
    up(a) = _on(f, a)
    Wd, boffd, bj0d, bj1d, cold, w3 = up(Wh), up(boff), up(bj0), up(bj1), up(col), _on(f, w[3])
    # in chunks of x points: G holds the v∥ powers of one chunk (R/n3 of f for all x at once: 5 GiB at the case size)
    nc = cld(nx, max(1, min(MOMENT_PASS_CHUNKS[], nx)))
    G = similar(f, nc, n12, rmax + 1)
    G2 = reshape(G, nc, :)
    f3 = reshape(f, nx, n12, n3)
    for c0 in 0:nc:nx-1
        len = min(nc, nx - c0)
        _ep_vpar_kernel!(be)(G, f3, w3, c0, Val(rmax + 1); ndrange = (len, n12))
        _ep_moments_kernel!(be)(out, G2, Wd, boffd, bj0d, bj1d, cold, n12, dv, c0, Val(_EP_BLOCK);
                                ndrange = (len, length(boff)))
    end
    KernelAbstractions.synchronize(be)
    return out
end

"""
    MOMENT_PASS_CHUNKS

`Ref(8)`: the moment pass of the ion moment predictor runs in this many chunks of x points, with the v∥-power buffer of
one chunk (R/n_v∥ of f for all x at once). Pointwise in x: the same result. `1`: all x at once.
"""
const MOMENT_PASS_CHUNKS = Ref(8)

# Spectral derivative on the n nodes of a v axis as the kick of the push uses it (FFT over the n nodes, period n Δv).
function _ep_vderiv(n, dv)
    k = (2π / (n * dv)) .* fftfreq(n, n)
    Id = [i == j ? 1.0 : 0.0 for i in 1:n, j in 1:n]
    return real(ifft(im .* k .* fft(Id, 1), 1))
end

# Half-range weights m_σ u1^p u2^q (σ = 1: u1 ≥ 0, σ = 2: u1 < 0) and their edge corrections for the kick along w_i,
# D_i(m_σ u1^p u2^q) − m_σ ∂_{w_i}(u1^p u2^q): the push shifts f on the v grid spectrally, f ↦ f(w − Δw), whose first
# order on a sum over the grid is Σ (D_i W) f Δw_i (D antisymmetric), while the binomial shift of the half-range moments
# has m_σ ∂_i W. The two differ at the edge u1 = 0 of the half (linearly in the kick; ∝ Δv, growing with k_x through the
# difference of the Lagrange branches there).
function _ep_half_weights(Ru, D1, D2)
    mask(σ, U1) = σ == 1 ? U1 .>= 0 : U1 .< 0
    plain(σ) = (U1, U2, p, q) -> mask(σ, U1) .* U1 .^ p .* U2 .^ q
    function edge(σ, i)
        (U1, U2, p, q) -> begin
            Wm = mask(σ, U1) .* U1 .^ p .* U2 .^ q
            DW = i == 1 ? D1 * Wm : Wm * transpose(D2)
            dW = (p == 0 ? 0 .* U1 : p .* U1 .^ (p - 1) .* U2 .^ q .* Ru[1, i]) .+
                 (q == 0 ? 0 .* U1 : q .* U1 .^ p .* U2 .^ (q - 1) .* Ru[2, i])
            DW .- mask(σ, U1) .* dW
        end
    end
    return (plain(1), plain(2), edge(1, 1), edge(1, 2), edge(2, 1), edge(2, 2))
end

"""
    _moment_predictor(sp, grid, dt, phase, order)

Predictor of the density of the kinetic species `sp` (holding f^* after X(dt/2)) after C X(dt/2), from its moments up
to `order` (x2, x3 and, periodic, x1; with walls x1 is exact); see [`_predict_density`](@ref).
"""
function _moment_predictor(sp::KineticSpecies, grid::Grid, dt, phase, order::Integer)
    eas, vth = electric_acceleration_scale(sp), thermal_velocity(sp)
    p½ = _phase_half(sp, grid, dt, phase)
    p¾ = _kinetic_time(sp, grid, dt, phase, 0.75, 0.5).phase
    Rd = R(grid.Bdir, -eas * (p¾ - p½))
    md = getfield(sp, :model)
    md.boundary isa PointMirror && md.method isa Fourier &&
        throw(ArgumentError("the moment predictor of a PointMirror() Fourier species runs on the doubled box " *
                            "(PointMirrorKinetic, point_mirror.jl)"))
    xw = _x_wall_method(md)
    if xw === nothing
        mons = _ep_monomials(order)
        Mall = _ep_moments_packed(sp, grid, p¾, mons)
        return _MomentPredictor(Mall, size(sp.dist.data)[1:length(grid.xaxes)], R(grid.Bdir, eas * p½), mons, Rd, eas * dt,
                                vth * dt / 2, nothing)
    end
    grid.Bdir == 3 || throw(ArgumentError("the walled moment predictor needs b̂ = x̂3"))
    vmax = maximum(ax -> maximum(abs, ax), grid.vaxes)
    nsub = max(1, ceil(Int, sqrt(2) * vmax * vth * dt * 0.5 / grid.delta[1]))   # as push_free!
    nsub == 1 || throw(ArgumentError("the walled moment predictor needs the x1 shift of the half step within one " *
                                     "cell (push_free! takes $nsub sub-steps)"))
    W = _ep_width(xw)
    mons = _ep_wall_monomials(order, W)
    NX = length(grid.xaxes)
    D1, D2 = (_ep_vderiv(length(grid.vaxes[i]), grid.delta[NX+i]) for i in 1:2)
    Mall = _ep_moments_packed(sp, grid, p¾, mons, _ep_half_weights(R(grid.Bdir, -eas * p¾), D1, D2))
    κ = vth * dt / 2 / grid.delta[1]
    return _MomentPredictor(Mall, size(sp.dist.data)[1:NX], R(grid.Bdir, eas * p½), mons, Rd, eas * dt, vth * dt / 2,
                            (κ = κ, a = _ep_lagrange_coeffs(W), W = W, point = md.boundary isa PointMirror))
end

_ep_width(::Lagrange{W}) where {W} = W

# The predictor of the species, or nothing (trial push).
_moment_predictor(sp, grid, dt, phase, solver::ESChargeForm) =
    solver.ion_response === :moments && sp isa KineticSpecies ?
    _moment_predictor(sp, grid, dt, phase, solver.ion_moment_order) : nothing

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
                push!(js, idx[β]); push!(cs, c); push!(g, γ)
            end
            push!(ptr, length(js) + 1)
        end
        up(a) = _on(like, a)
        (ptr = up(Int32.(ptr)), js = up(js), cs = up(cs), g1 = up(first.(g)), g2 = up(getindex.(g, 2)), g3 = up(last.(g)))
    end
    return lists
end

@inline _ep_pw(x, n) = (y = one(x); for _ in 1:n; y *= x; end; y)

# out[i, k] = Σ_n c_n d1^γ1 d2^γ2 d3^γ3 M[i, j_n] over the terms of monomial k.
@kernel function _ep_poly_kernel!(out, @Const(M), @Const(d1), @Const(d2), @Const(d3), @Const(ptr), @Const(js), @Const(cs),
                                  @Const(g1), @Const(g2), @Const(g3))
    i, k = @index(Global, NTuple)
    a, b, c = d1[i], d2[i], d3[i]
    acc = zero(eltype(out))
    for n in ptr[k]:ptr[k+1]-1
        acc += cs[n] * _ep_pw(a, g1[n]) * _ep_pw(b, g2[n]) * _ep_pw(c, g3[n]) * M[i, js[n]]
    end
    out[i, k] = acc
end

function _ep_poly(M, d, t)
    out = similar(M)
    be = get_backend(M)
    _ep_poly_kernel!(be)(out, M, d..., t.ptr, t.js, t.cs, t.g1, t.g2, t.g3; ndrange = size(M))
    KernelAbstractions.synchronize(be)
    return out
end

_ep_field(E) = (vec(E[1].data), vec(E[2].data), vec(E[3].data))
_ep_rot(Rm, s, e, i) = s .* (Rm[i, 1] .* e[1] .+ Rm[i, 2] .* e[2] .+ Rm[i, 3] .* e[3])

# M** of each half after the kick by the field E (a VectorField on the backend), packed (points, monomials); with walls
# plus the edge term Δw · C (first order in the kick Δw in the frame velocity).
function _ep_kicked_packed(P::_MomentPredictor, E)
    e = _ep_field(E)
    d = ntuple(i -> _ep_rot(P.Rd, P.s, e, i), 3)
    K = [_ep_poly(M, d, P.tl[1]) for M in P.Mk]
    if !isempty(P.Ck)
        w = ntuple(i -> _ep_rot(P.Rk, P.s, e, i), 2)
        foreach((Kh, C) -> (Kh .+= w[1] .* C[1] .+ w[2] .* C[2]), K, P.Ck)
    end
    return K
end

# M**_α as spatial arrays (periodic; tests).
_ep_kicked(P::_MomentPredictor, E) =
    (K = _ep_kicked_packed(P, E)[1]; [reshape(K[:, k], size(P.M[1])) for k in eachindex(P.mons)])

_ep_ipow(k, n) = (y = one(complex(eltype(k))) .+ 0 .* k; for _ in 1:n; y = y .* (im .* k); end; y)   # (ik)^n

# The x1 sweep of the walled push for the moments of order p in u1: per half σ the Lagrange weights κ^p a[σ][m, p+1] on
# the extended rows, after symmetrising the wall rows with the partner half B and filling the halo from it (parity par).
# Linear in (A, B); applied to identity matrices it gives the N1 × N1 operators of `_ep_xop`.
function _ep_sweep(A, B, p, par, σ, κ, a, W)
    H = W ÷ 2 + 1
    N = size(A, 1)
    As = copy(A)
    for b in (1, N)
        selectdim(As, 1, b:b) .= (selectdim(A, 1, b:b) .+ par .* selectdim(B, 1, b:b)) ./ 2
    end
    Ext = cat(par .* selectdim(B, 1, H+1:-1:2), As, par .* selectdim(B, 1, N-1:-1:N-H); dims = 1)
    o = σ == 1 ? 0 : 1
    X = zero(A)
    for m in 1:W
        c = κ^p * a[σ][m, p+1]
        c == 0 && continue
        lo = H + o + m - W ÷ 2                 # Ext row of node 1 + o + m − 1 − W/2
        X .+= c .* selectdim(Ext, 1, lo:lo+N-1)
    end
    return X
end

# The streaming as X_{qr} = Σ_n A_n M**_{k_n, h_n} along x1 (A_n: N1 × N1, h_n the half), then the x2, x3 series
# Σ_{qr} S_{qr} X_{qr}, S_{qr} = (−vth τ)^{q+r}/(q! r!) (ik2)^q (ik3)^r. Periodic: A = (−vth τ)^p/p! D^p (D the even x1
# derivative of the geometry); walls: the x1 sweep (`_ep_sweep`) of each half and of its partner. Built on the host for the
# geometry g, uploaded once and cached in the predictor.
# The operators depend on the grid, the monomials, the wall stencil and vτ, not on the step: the predictor is rebuilt
# every step, so they are kept across steps in `_EP_XOP` (last key) as well as in `P.xop`.
const _EP_XOP = Ref{Any}(nothing)

function _ep_xop(P::_MomentPredictor, g::_ESGeometry)
    c = P.xop[]
    c !== nothing && c.g === g && return c
    key = (typeof(g.Dd), g.D, g.De, g.k, P.mons, P.xw, P.vτ)
    c = _EP_XOP[]
    if c !== nothing && isequal(c.key, key)
        c = merge(c, (g = g,))
        P.xop[] = c
        return c
    end
    qrs = unique((α[2], α[3]) for α in P.mons)
    idx = Dict(α => j for (j, α) in enumerate(P.mons))
    N1 = size(g.D, 1)
    Id = _es_diag(ones(N1))
    mats, ks, hs, ptr = Matrix{Float64}[], Int32[], Int32[], Int32[1]
    for (q, r) in qrs
        if P.xw === nothing
            for (k, α) in enumerate(P.mons)
                α[2] == q && α[3] == r || continue
                push!(mats, ((-P.vτ)^α[1] / factorial(α[1])) .* g.De^α[1]); push!(ks, k); push!(hs, 1)
            end
        else
            κ, a, W = P.xw.κ, P.xw.a, P.xw.W
            for p in 0:W-1
                k = idx[(p, q, r)]
                par = iseven(p + q) ? 1.0 : -1.0
                Z = zero(Id)
                # X = Σ_σ sweep(own half σ, partner) : M^+ enters as own (σ = 1) and as partner (σ = 2), M^- the reverse
                if !P.xw.point
                    push!(mats, _ep_sweep(Id, Z, p, par, 1, κ, a, W) .+ _ep_sweep(Z, Id, p, par, 2, κ, a, W)); push!(ks, k); push!(hs, 1)
                    push!(mats, _ep_sweep(Z, Id, p, par, 1, κ, a, W) .+ _ep_sweep(Id, Z, p, par, 2, κ, a, W)); push!(ks, k); push!(hs, 2)
                else
                    # point mirror: the partner (halo and wall rows) is the moment of the other half at −x2 (hs 3, 4)
                    push!(mats, _ep_sweep(Id, Z, p, par, 1, κ, a, W)); push!(ks, k); push!(hs, 1)
                    push!(mats, _ep_sweep(Z, Id, p, par, 2, κ, a, W)); push!(ks, k); push!(hs, 3)
                    push!(mats, _ep_sweep(Id, Z, p, par, 2, κ, a, W)); push!(ks, k); push!(hs, 2)
                    push!(mats, _ep_sweep(Z, Id, p, par, 1, κ, a, W)); push!(ks, k); push!(hs, 4)
                end
            end
        end
        push!(ptr, length(ks) + 1)
    end
    S = zeros(ComplexF64, length(qrs), size(g.k)...)
    for (n, (q, r)) in enumerate(qrs), J in CartesianIndices(g.k)
        k2, k3 = g.k[J]
        S[n, J] = (-P.vτ)^(q + r) / (factorial(q) * factorial(r)) * (im * k2)^q * (im * k3)^r
    end
    up(x) = _on(g.Dd, x)
    A = up(reduce((x, y) -> cat(x, y; dims = 3), mats))
    # column map of the x2-reflected partner (point mirror): r = (j, l, …) → (mod(−(j − 1), N2) + 1, l, …)
    ys = size(g.k)
    rmap = Int32[LinearIndices(ys)[mod(-(J[1] - 1), ys[1]) + 1, Tuple(J)[2:end]...] for J in CartesianIndices(ys)]
    c = (g = g, key = key, A = A, ptr = up(ptr), ks = up(ks), hs = up(hs), S = up(reshape(S, 1, size(S)...)),
         nqr = length(qrs), rmap = up(vec(rmap)))
    P.xop[] = c
    _EP_XOP[] = c
    return c
end

# X[i1, n, r] = Σ_{terms of qr n} Σ_j A[i1, j, term] K_h[j, r', k] (K_h the packed kicked moments of half h as (N1, rest,
# monomials); h = hs mod 2 (1: hs 1, 3; 2: hs 2, 4); r' = r, or rmap[r] (the column at −x2) for hs 3, 4 (point mirror)).
@kernel function _ep_xsweep_kernel!(X, @Const(A), @Const(K1), @Const(K2), @Const(ptr), @Const(ks), @Const(hs), @Const(rmap))
    i1, n, r = @index(Global, NTuple)
    acc = zero(eltype(X))
    for t in ptr[n]:ptr[n+1]-1
        k = ks[t]
        h = hs[t]
        rr = h <= 2 ? r : Int(rmap[r])
        if h == 1 || h == 3
            for j in axes(A, 2)
                acc += A[i1, j, t] * K1[j, rr, k]
            end
        else
            for j in axes(A, 2)
                acc += A[i1, j, t] * K2[j, rr, k]
            end
        end
    end
    X[i1, n, r] = acc
end

# The density from the packed kicked moments K (one per half): x1 by the operators of `_ep_xop`, then the x2, x3 series in
# Fourier space (one batched FFT).
function _ep_stream_packed(P::_MomentPredictor, K, g::_ESGeometry)
    c = _ep_xop(P, g)
    xs = size(P.M[1])
    N1, nr = xs[1], prod(xs[2:end])
    K3 = map(Kh -> reshape(Kh, N1, nr, :), K)
    X = similar(K[1], N1, c.nqr, nr)
    be = get_backend(X)
    _ep_xsweep_kernel!(be)(X, c.A, K3[1], K3[end], c.ptr, c.ks, c.hs, c.rmap; ndrange = size(X))
    KernelAbstractions.synchronize(be)
    X̂ = reshape(_planned_fft(complex(reshape(X, N1 * c.nqr, xs[2:end]...)), 2:g.nx), N1, c.nqr, xs[2:end]...)
    n̂ = sum(c.S .* X̂; dims = 2)
    return real(_planned_fft(reshape(n̂, xs), 2:g.nx, true))
end

"""
    _predict_density(P::_MomentPredictor, E, g)

Density after C X(dt/2) with the stage field E (= −∇φ, on the backend), from the moments of f^*.
"""
_predict_density(P::_MomentPredictor, E, g::_ESGeometry) = _ep_stream_packed(P, _ep_kicked_packed(P, E), g)

# Linearisation of the predicted density at the field E (Newton operator of the stage solve): the kicked moments are
# polynomials in d = s R(−δ) E plus, with walls, the edge term linear in Δw = s R(eas p½) E, so
# δM**_α = Σ_j δE_j L_{α,j} with L_{α,j} = s Σ_i Rd[i, j] ∂M**_α/∂d_i + s Σ_{i ≤ 2} Rk[i, j] C_i[α]. The coefficient fields
# L are formed once at E (`_ep_terms` lists of the derivatives); the streaming is linear in M**.
function _ep_jacobian_fields(P::_MomentPredictor, E)
    e = _ep_field(E)
    d = ntuple(i -> _ep_rot(P.Rd, P.s, e, i), 3)
    map(eachindex(P.Mk)) do h
        Kd = ntuple(l -> _ep_poly(P.Mk[h], d, P.tl[1+l]), 3)
        ntuple(3) do j
            L = P.s .* (P.Rd[1, j] .* Kd[1] .+ P.Rd[2, j] .* Kd[2] .+ P.Rd[3, j] .* Kd[3])
            isempty(P.Ck) || (L .+= P.s .* (P.Rk[1, j] .* P.Ck[h][1] .+ P.Rk[2, j] .* P.Ck[h][2]))
            L
        end
    end
end

"""
    _predict_density_jacobian(P::_MomentPredictor, E, g)

The linearisation of [`_predict_density`](@ref) at the field E: a function δE ↦ δn (δE a VectorField on the backend).
"""
function _predict_density_jacobian(P::_MomentPredictor, E, g::_ESGeometry)
    L = _ep_jacobian_fields(P, E)
    return δE -> begin
        e = _ep_field(δE)
        _ep_stream_packed(P, [Lh[1] .* e[1] .+ Lh[2] .* e[2] .+ Lh[3] .* e[3] for Lh in L], g)
    end
end
