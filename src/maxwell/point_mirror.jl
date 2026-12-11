# Point-mirror walls along x1 for the charge-form ES step on the doubled periodic box. The species itself is a plain
# kinetic species on the half box [0, L] (nodes 1 … N1, walls on the first and last node), `Kinetic(dist; boundary =
# PointMirror())`: its free streaming is the advector's (`advectX!(…; boundary = PointMirror())`, advectorPointMirror.jl,
# exact Fourier by default, or Lagrange(W)). The field solve and the other species (FullDK electrons) run on the doubled
# periodic box [0, 2L) (2N1 − 2 nodes, x1 node i ↔ x = (i − 1)Δx); `PointMirrorKinetic` is the adapter that presents the
# half-box species there:
#   - its charge density (and moments) on the doubled box: the half-box values on nodes 1 … N1 and their point image on
#     N1 + 1 … 2N1 − 2 (node i ↦ half node 2N1 − i at −x2; the ⊥ current changes sign);
#   - the field for its kick: the doubled-box field restricted to nodes 1 … N1;
#   - φ projected on the point-symmetric states (`_es_symmetrize`);
#   - its moment predictor (ion_response = :moments): Fourier, the periodic predictor of the doubled box built from the
#     half-box moments extended by the image (moment (p, q, r) in (u1, u2, u∥) gets the sign (−1)^{p+q}); Lagrange, the
#     walled predictor of the half box, with the field restricted and the predicted density (and its Jacobian) extended.
#
# The point mirror about a wall line is the rotation by π around B: (x1, x2, v⊥) → (2x_w − x1, −x2, −v⊥), z and v∥ kept. It
# is a symmetry of the magnetised dynamics, and the doubled box with a profile symmetric about L is invariant under it, so the
# point-symmetric states of the doubled box are the states of the half box with point-mirror walls (periodic in x2). The
# other species must stay point-symmetric (their initial state; the dynamics keeps the symmetry, trials/point_mirror_check.jl).
#
# The Lagrange x push is unstable when coupled to the field: Lagrange interpolation hardly moves the density at k_xΔx → π,
# so the grid-scale k_z = 0 component of φ is not restored (γ ≈ 1.2 at k_y = 1 in the C2 case setup; the doubled box with a
# Lagrange x push grows the same way). Kept for comparison.

"""
    PointMirrorKinetic(inner::Species, gh::Grid, gd::Grid; x_push = :fourier)

Adapter of the kinetic species `inner` on the half-box grid `gh` (`Kinetic(dist; boundary = PointMirror())`) for steps on
the doubled periodic grid `gd` (x1 period 2L with 2N1 − 2 nodes, the other axes equal). Build the species with
`Species(inner.m, inner.q, PointMirrorKinetic(inner, gh, gd))`. `x_push = :fourier` (default): the exact spectral push
(the adapter's inner species gets `method = Fourier()`, sharing the distribution of `inner`); `:lagrange`: the Lagrange(W)
method of `inner` (unstable when coupled to the field).
"""
struct PointMirrorKinetic{S,GH,GD,I,E} <: DistributionModel
    inner::S
    gh::GH
    gd::GD
    ix::I            # doubled node → half node, on the backend
    iy::I            # x2 index on the image nodes (−x2), on the backend
    ixr::I           # doubled node → its image node (2L − x1), on the backend
    gcache::E        # Ref: the half-box _ESGeometry of the walled (Lagrange) predictor, by the type of the field arrays
end
function PointMirrorKinetic(inner::Species, gh::Grid, gd::Grid; x_push::Symbol = :fourier)
    m = getfield(inner, :model)
    (m isa Kinetic && m.boundary isa PointMirror) ||
        throw(ArgumentError("PointMirrorKinetic needs an inner Kinetic species with boundary = PointMirror()"))
    x_push in (:fourier, :lagrange) || throw(ArgumentError("x_push must be :fourier or :lagrange, got :$x_push"))
    if x_push === :fourier && !(m.method isa Fourier)
        inner = Species(inner.m, inner.q, Kinetic(m.dist, PointMirror(), Fourier()))
    elseif x_push === :lagrange
        m.method isa Lagrange || throw(ArgumentError("x_push = :lagrange needs an inner Lagrange(W) method"))
    end
    N1, Nd = length(gh.xaxes[1]), length(gd.xaxes[1])
    Nd == 2N1 - 2 || throw(ArgumentError("the doubled grid needs 2N1 − 2 = $(2N1 - 2) x1 nodes, got $Nd"))
    isapprox(gd.delta[1], gh.delta[1]; rtol = 1e-12) || throw(ArgumentError("half and doubled grids need the same Δx1"))
    length.(gd.xaxes)[2:end] == length.(gh.xaxes)[2:end] || throw(ArgumentError("x2, x3 of the two grids differ"))
    first(gh.xaxes[2]) == 0 && first(gd.xaxes[2]) == 0 || throw(ArgumentError("x2 needs a node at 0 (the mirror lines)"))
    getfield(inner, :model).method isa Fourier && _check_point_mirror_fourier(inner.dist, gh)
    N2 = length(gh.xaxes[2])
    ix = backend_array([i <= N1 ? i : 2N1 - i for i in 1:Nd])
    iy = backend_array([mod(-(j - 1), N2) + 1 for j in 1:N2])
    ixr = backend_array([mod(-(i - 1), Nd) + 1 for i in 1:Nd])
    return PointMirrorKinetic(inner, gh, gd, ix, iy, ixr, Ref{Any}(nothing))
end

const PointMirrorSpecies = Species{<:AbstractFloat,<:PointMirrorKinetic}
response_class(::PointMirrorKinetic) = Magnetised()
_pm(sp::PointMirrorSpecies) = getfield(sp, :model)
_pm_fourier(m::PointMirrorKinetic) = getfield(m.inner, :model).method isa Fourier

# Half box → doubled box: a(i ≤ N1) = a_h(i), a(i > N1) = s a_h(2N1 − i, −x2) (s = −1 for the ⊥ current components).
function _pm_extend(m::PointMirrorKinetic, a, s = 1)
    N1 = size(a, 1)
    e = a[m.ix, ntuple(_ -> Colon(), ndims(a) - 1)...]
    img = selectdim(e, 1, N1+1:size(e, 1))
    img .= s .* img[:, m.iy, ntuple(_ -> Colon(), ndims(a) - 2)...]
    return e
end
_pm_restrict(m::PointMirrorKinetic, a) = a[1:length(m.gh.xaxes[1]), ntuple(_ -> Colon(), ndims(a) - 1)...]
_pm_field(m::PointMirrorKinetic, E::VectorField) =
    VectorField([ScalarField(_pm_restrict(m, E[d].data)) for d in 1:length(E.data)])

push_free!(sp::PointMirrorSpecies, grid::Grid, dt::Real, half::StepHalf; phase = 0, B = nothing) =
    (push_free!(_pm(sp).inner, _pm(sp).gh, dt, half; phase); sp)
push_field!(sp::PointMirrorSpecies, E::VectorField, grid::Grid, dt::Real; phase = 0) =
    (push_field!(_pm(sp).inner, _pm_field(_pm(sp), E), _pm(sp).gh, dt; phase); sp)
_charge_density(sp::PointMirrorSpecies, grid, phase) =
    sp.q .* _pm_extend(_pm(sp), compute_density(_pm(sp).inner.dist, _pm(sp).gh).data)
function moments_at(sp::PointMirrorSpecies, grid::Grid, phase::Real)
    m = _pm(sp)
    ρ, J = moments_at(m.inner, m.gh, phase)
    return (_pm_extend(m, ρ), ntuple(d -> _pm_extend(m, J[d], d == grid.Bdir ? 1 : -1), length(J)))
end
# φ on the doubled box projected on the point-symmetric states, (φ + Pφ)/2 with Pφ(x1, x2, …) = φ(2L − x1, −x2, …): this
# species presents only point-symmetric charge, so the antisymmetric part of φ has no ion response (es_charge_form.jl).
_es_symmetrize(sp::PointMirrorSpecies, φ) =
    (m = _pm(sp); (φ .+ φ[m.ixr, m.iy, ntuple(_ -> Colon(), ndims(φ) - 2)...]) ./ 2)
save_state(sp::PointMirrorSpecies) = save_state(_pm(sp).inner)
restore_state!(sp::PointMirrorSpecies, s) = (restore_state!(_pm(sp).inner, s); sp)
_kinetic_time(sp::PointMirrorSpecies, grid::Grid, dt, phase, at, fraction) =
    _kinetic_time(_pm(sp).inner, _pm(sp).gh, dt, phase, at, fraction)
phase_advance(sp::PointMirrorSpecies, grid, dt) = phase_advance(_pm(sp).inner, _pm(sp).gh, dt)

# The moment predictor of the half box, seen from the doubled box.
struct _PointMirrorPredictor{P,M,G}
    inner::P
    m::M
    gh::G
end
# The half-box geometry of the predictor (its x2, x3 wavenumbers and backend), built once.
function _pm_geometry(m::PointMirrorKinetic, like)
    m.gcache[] === nothing && (m.gcache[] = _es_geometry(m.gh, like; x_boundary = :dirichlet))
    return m.gcache[]
end
function _moment_predictor(sp::PointMirrorSpecies, grid, dt, phase, solver::ESChargeForm)
    solver.ion_response === :moments || return nothing
    m = _pm(sp)
    _pm_fourier(m) && return _pm_periodic_predictor(m, dt, phase, solver.ion_moment_order)
    return _PointMirrorPredictor(_moment_predictor(m.inner, m.gh, dt, phase, solver.ion_moment_order), m, nothing)
end
function _predict_density(P::_PointMirrorPredictor, E, g::_ESGeometry)
    Eh = _pm_field(P.m, E)
    return _pm_extend(P.m, _predict_density(P.inner, Eh, _pm_geometry(P.m, Eh[1].data)))
end
function _predict_density_jacobian(P::_PointMirrorPredictor, E, g::_ESGeometry)
    Eh = _pm_field(P.m, E)
    J = _predict_density_jacobian(P.inner, Eh, _pm_geometry(P.m, Eh[1].data))
    return δE -> _pm_extend(P.m, J(_pm_field(P.m, δE)))
end

# The merged free streaming of es_charge_form.jl (`_free_merge!`, `_free_applied_ahead!`, `es_sync_free!`) on this species.
# The density after the first shifts comes back on the half box and is extended here.
_can_merge(sp::PointMirrorSpecies) = _pm_fourier(_pm(sp))
_free_key(sp::PointMirrorSpecies) = objectid(_pm(sp).inner.dist.data)
function _fused_advect_x!(sp::PointMirrorSpecies, grid::CartGrid, shifts; density_after::Int = 0, vdirs = nothing)
    m = _pm(sp)
    n = _pm_fused_advect_x!(m.inner, m.gh, shifts; density_after)
    return n === nothing ? nothing : _pm_extend(m, n)
end

# The periodic moment predictor of the doubled box from the half-box moments extended by the image: M_(p,q,r) of the image
# node is (−1)^{p+q} M_(p,q,r) of its half node at −x2 (u⊥ → −u⊥).
function _pm_periodic_predictor(m::PointMirrorKinetic, dt, phase, order::Integer)
    sp, gh = m.inner, m.gh
    eas, vth = electric_acceleration_scale(sp), thermal_velocity(sp)
    p½ = _phase_half(sp, gh, dt, phase)
    p¾ = _kinetic_time(sp, gh, dt, phase, 0.75, 0.5).phase
    mons = _ep_monomials(order)
    Mh = _ep_moments_packed(sp, gh, p¾, mons)
    xs = size(sp.dist.data)[1:3]
    Md = _pm_extend(m, reshape(Mh, xs..., length(mons)))
    sgn = _on(Mh, [iseven(α[1] + α[2]) ? 1.0 : -1.0 for α in mons])
    selectdim(Md, 1, xs[1]+1:size(Md, 1)) .*= reshape(sgn, 1, 1, 1, :)
    xd = (size(Md, 1), xs[2:3]...)
    return _MomentPredictor(reshape(Md, prod(xd), :), xd, R(gh.Bdir, eas * p½), mons, R(gh.Bdir, -eas * (p¾ - p½)),
                            eas * dt, vth * dt / 2, nothing)
end

# The point-mirror species makes the stage and quasineutrality preconditioners point-symmetric (es_charge_form.jl,
# `_es_mode_map`): only a quarter of the (k2, k3) modes are built and inverted.
_es_point_symmetric_species(sp::PointMirrorSpecies) = true
