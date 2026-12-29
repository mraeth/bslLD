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
# Point-mirror walls along x1 (`PointMirror()`): the moments, the kick and the density are on the half box; the streaming series
# extends M**_α to the doubled box with its parity (−1)^{p+q} (u⊥ → −u⊥ under the image) and restricts the density.
#
# The moments are one matrix product of f^* with the weights u^α (on an H100 1 % of the cost of one X(dt/2)), packed as
# (points, monomials); everything else is on spatial arrays.

_ep_monomials(order) = [(p, q, m - p - q) for m = 0:order for p = m:-1:0 for q = (m-p):-1:0]

struct _MomentPredictor{B,T,BC}
    M::B                             # the moments M_α of f^* in u, packed as (points, monomials), on the backend
    Rd::SMatrix{3,3,Float64,9}       # R(−δ)
    s::Float64                       # eas dt
    t::T                             # constant tables of the kick and the streaming series (`_ep_tables`)
    boundary::BC                     # of x1
end

# Moments ∫ u^α f dw of a kinetic species, b̂ = x̂3, for the monomials α in `mons`, with u = R(−eas phase) w, packed as
# (points, monomials): one matrix product of f with the weights.
function _ep_moments(sp::KineticSpecies, grid::Grid, phase, mons)
    f = sp.dist.data
    NX, NV = length(grid.xaxes), length(grid.vaxes)
    NV == 3 && grid.Bdir == 3 ||
        throw(ArgumentError("the moment predictor needs three velocity axes and b̂ = x̂3"))
    Ru = R(grid.Bdir, -gyro_angle(sp, phase))
    u = [
        vec([
            Ru[l, 1] * a + Ru[l, 2] * b + Ru[l, 3] * c for
            a in grid.vaxes[1], b in grid.vaxes[2], c in grid.vaxes[3]
        ]) for l = 1:3
    ]
    W = ones(length(u[1]), length(mons))
    for (j, α) in enumerate(mons)                  # u^α = u^(α − e_l) u_l; the lower monomials come first in `mons`
        l = findfirst(>(0), α)
        l === nothing && continue
        lower = findfirst(==(α .- ntuple(==(l), 3)), mons)
        W[:, j] .= view(W, :, lower) .* u[l]
    end
    return _v_products(f, NX, W, _dv(sp.dist, grid))
end

"""
    _moment_predictor(sp, grid, simTime, order, cache = Dict())

Predictor of the density of the kinetic species `sp` (holding f^* after X(dt/2)) after C X(dt/2), from its moments up
to `order`; see [`_predict_density`](@ref). `cache` keeps the tables that do not depend on the step.
"""
function _moment_predictor(
    sp::KineticSpecies,
    grid::Grid,
    simTime::SimulationTime,
    order::Integer,
    cache = Dict(),
)
    f = sp.dist.data
    dt = simTime.dt
    p½ = substep(simTime, grid, 0, 1).phase             # of the kick
    p¾ = substep(simTime, grid, 1 / 2, 1).phase         # of the second X(dt/2)
    vτ = thermal_velocity(sp) * dt / 2
    b1 = sp.boundary[1]
    key = (:moment_tables, typeof(f), size(f), Tuple(grid.delta), order, vτ, b1)
    return _MomentPredictor(
        _ep_moments(sp, grid, p¾, _ep_monomials(order)),
        R(grid.Bdir, -gyro_angle(sp, p¾ - p½)),
        electric_acceleration_scale(sp) * dt,
        get!(() -> _ep_tables(f, grid, _ep_monomials(order), vτ, b1), cache, key),
        b1,
    )
end

# The predictor of the species, or nothing (trial push).
_moment_predictor(sp, grid, simTime, solver::ESChargeForm) =
    solver.ion_response === :moments && sp isa KineticSpecies ?
    _moment_predictor(sp, grid, simTime, solver.ion_moment_order, solver.cache) : nothing

# The constant tables, on the backend of f:
#   ptr, js, cs, g   the kick M**_k = Σ_n c_n d^γ_n M_{j_n}: per monomial k the terms ptr[k] … ptr[k+1] − 1 with the source
#                    monomial j, the coefficient c and the exponents γ;
#   lower            per axis l, (the column of the monomial α − e_l, the factor α_l): ∂M**_α/∂d_l = α_l M**_{α−e_l};
#   S                per x axis the factor (−vτ i k)^p/p! of the streaming series, shaped to broadcast against (k, monomials);
#   parity           of M**_α under the point mirror, per index (x3, monomial).
function _ep_tables(f, grid, mons, vτ, boundary)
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
    x = zeros(_x1_nodes(length(grid.xaxes[1]), boundary), length.(grid.xaxes)[2:end]...)
    S = ntuple(3) do d
        k = d <= nx ? spectral_wavenumbers(x, grid, d) : zeros(1)     # no x3 axis: k = 0
        s = [(-vτ * im * κ)^α[d] / factorial(α[d]) for κ in k, α in mons]
        up(reshape(s, ntuple(i -> i == d ? length(k) : 1, nx)..., :))
    end
    gs = ntuple(l -> up(getindex.(g, l)), 3)
    parity = up(repeat([(-1.0)^(p + q) for (p, q, _) in mons]; inner = size(x, 3)))
    return (; ptr = up(ptr), js = up(js), cs = up(cs), g = gs, lower, S, parity)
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
    Kx = _extended(reshape(K, xs..., :), P.boundary, P.t.parity)
    K̂ = _planned_fft(complex(Kx), 1:nx)
    K̂ .*= .*(P.t.S...)
    n = _planned_fft(dropdims(sum(K̂; dims = nx + 1); dims = nx + 1), 1:nx, true)
    return real.(_half(n, P.boundary))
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
