# Point-mirror walls along x1 for the charge-form ES step: a kinetic species on the half box [0, L] (nodes 1 … N1, walls on
# the first and last node, Lagrange x1 push with the point-mirror image, `Kinetic(dist; x_boundary = :point_mirror)`),
# coupled to a field solve and to the other species on the doubled periodic box [0, 2L) (2N1 − 2 nodes, x1 node i ↔
# x = (i − 1)Δx).
#
# The point mirror about a wall line is the rotation by π around B: (x1, x2, v⊥) → (2x_w − x1, −x2, −v⊥), z and v∥ kept. It
# is a symmetry of the magnetised dynamics, and the doubled box with a profile symmetric about L is invariant under it, so the
# point-symmetric states of the doubled box are the states of the half box with point-mirror walls (periodic in x2). The
# field solve and the other species (FullDK electrons) run on the doubled box unchanged; this species presents itself there:
#   - its charge density (and moments) on the doubled box: the half-box values on nodes 1 … N1 and their point image on
#     N1 + 1 … 2N1 − 2 (node i ↦ half node 2N1 − i at −x2; the ⊥ current changes sign);
#   - the field for its kick: the doubled-box field restricted to nodes 1 … N1;
#   - its moment predictor (ion_response = :moments): the walled predictor of the half box (point mirror), with the field
#     restricted and the predicted density (and its Jacobian) extended in the same way.
# The other species must stay point-symmetric (their initial state; the dynamics keeps the symmetry, trials/point_mirror_check.jl).
#
# The x push of this species (`x_push`):
#   - `:fourier` (default): exact. Each slice along v∥ is extended by the image to the doubled x line, shifted by the fused
#     real-to-complex free streaming of the doubled box (advectorFused.jl, the same tables) and restricted; so this species
#     equals the periodic Fourier species of the doubled box to round-off, at half the memory. Merged half-steps
#     (`ESChargeForm(merge_free = true)`) work as on the doubled box. The moment predictor is the periodic one of the doubled
#     box, built from the half-box moments extended by the image (moment (p, q, r) in (u1, u2, u∥) gets the sign (−1)^{p+q}).
#   - `:lagrange`: the Lagrange(W) x1 sweep of the inner species with the point-mirror halo, and its walled predictor.
#     Unstable when coupled to the field: Lagrange interpolation hardly moves the density at k_xΔx → π, so the grid-scale
#     k_z = 0 component of φ is not restored (γ ≈ 1.2 at k_y = 1 in the C2 case setup; the doubled box with a Lagrange x
#     push grows the same way). Kept for comparison.

"""
    PointMirrorKinetic(inner::Species, gh::Grid, gd::Grid; x_push = :fourier)

Model of a kinetic species `inner` (on the half-box grid `gh`, with `Kinetic(dist; x_boundary = :point_mirror)`) for steps
on the doubled periodic grid `gd` (x1 period 2L with 2N1 − 2 nodes, the other axes equal). Build the species with
`Species(inner.m, inner.q, PointMirrorKinetic(inner, gh, gd))`. `x_push = :fourier` (exact, the doubled-box push) or
`:lagrange` (the inner species' Lagrange sweep with the point-mirror halo; unstable when coupled to the field).
"""
struct PointMirrorKinetic{S,GH,GD,I,E} <: DistributionModel
    inner::S
    gh::GH
    gd::GD
    ix::I            # doubled node → half node, on the backend
    iy::I            # x2 index on the image nodes (−x2), on the backend
    ixr::I           # doubled node → its image node (2L − x1), on the backend
    gcache::E        # Ref: the half-box _ESGeometry of the predictor, by the type of the field arrays
    fourier::Bool    # x_push = :fourier
    fbuf::E          # Ref: buffers and plans of the extended slice (`_pm_fused_buffers`)
end
function PointMirrorKinetic(inner::Species, gh::Grid, gd::Grid; x_push::Symbol = :fourier)
    x_push in (:fourier, :lagrange) || throw(ArgumentError("x_push must be :fourier or :lagrange, got :$x_push"))
    m = getfield(inner, :model)
    (m isa Kinetic && m.xwall !== nothing && m.point) ||
        throw(ArgumentError("PointMirrorKinetic needs an inner Kinetic species with x_boundary = :point_mirror"))
    N1, Nd = length(gh.xaxes[1]), length(gd.xaxes[1])
    Nd == 2N1 - 2 || throw(ArgumentError("the doubled grid needs 2N1 − 2 = $(2N1 - 2) x1 nodes, got $Nd"))
    isapprox(gd.delta[1], gh.delta[1]; rtol = 1e-12) || throw(ArgumentError("half and doubled grids need the same Δx1"))
    length.(gd.xaxes)[2:end] == length.(gh.xaxes)[2:end] || throw(ArgumentError("x2, x3 of the two grids differ"))
    first(gh.xaxes[2]) == 0 && first(gd.xaxes[2]) == 0 || throw(ArgumentError("x2 needs a node at 0 (the mirror lines)"))
    N2 = length(gh.xaxes[2])
    ix = backend_array([i <= N1 ? i : 2N1 - i for i in 1:Nd])
    iy = backend_array([mod(-(j - 1), N2) + 1 for j in 1:N2])
    if x_push === :fourier
        (length(gh.xaxes) == 3 && length(gh.vaxes) == 3 && gh.Bdir == 3) ||
            throw(ArgumentError("x_push = :fourier needs three x and v axes and b̂ = x̂3"))
        all(ax -> isapprox(ax[1], -ax[end]; atol = 1e-12 * maximum(abs, ax)), gh.vaxes[1:2]) ||
            throw(ArgumentError("x_push = :fourier needs v⊥ grids symmetric about 0 (the image reverses them)"))
    end
    ixr = backend_array([mod(-(i - 1), Nd) + 1 for i in 1:Nd])
    return PointMirrorKinetic(inner, gh, gd, ix, iy, ixr, Ref{Any}(nothing), x_push === :fourier, Ref{Any}(nothing))
end

const PointMirrorSpecies = Species{<:AbstractFloat,<:PointMirrorKinetic}
response_class(::PointMirrorKinetic) = Magnetised()
_pm(sp::PointMirrorSpecies) = getfield(sp, :model)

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

function push_free!(sp::PointMirrorSpecies, grid::Grid, dt::Real, half::Int; phase = 0, B = nothing)
    m = _pm(sp)
    m.fourier || (push_free!(m.inner, m.gh, dt, half; phase); return sp)
    _pm_fused_advect!(m, (_kinetic_time(m.inner, m.gh, dt, phase, half == 1 ? 0.25 : 0.75, 0.5),))
    return sp
end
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
_save(sp::PointMirrorSpecies) = _save(_pm(sp).inner)
_restore!(sp::PointMirrorSpecies, s) = (_restore!(_pm(sp).inner, s); sp)
_kinetic_time(sp::PointMirrorSpecies, grid::Grid, dt, phase, at, fraction) =
    _kinetic_time(_pm(sp).inner, _pm(sp).gh, dt, phase, at, fraction)
_stage_phase(sp::PointMirrorSpecies, grid, dt, phase) = _stage_phase(_pm(sp).inner, _pm(sp).gh, dt, phase)
_end_phase(sp::PointMirrorSpecies, grid, dt, phase) = _end_phase(_pm(sp).inner, _pm(sp).gh, dt, phase)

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
    m.fourier && return _pm_periodic_predictor(m, dt, phase, solver.ion_moment_order)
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

# --- x_push = :fourier ----------------------------------------------------------------------------------------------
# One slice along v∥ of the half box (N1, N2, N3, n1, n2) → the doubled x line (Nd = 2N1 − 2): node i > N1 is the image of
# half node 2N1 − i at −x2 with v⊥ reversed (the v⊥ grids are symmetric, so −v⊥ is the reversed index).
#
# v⊥ pairs (`PM_PAIR_VPERP[]`, default true). With the v⊥ nodes of a slice flattened to c = a + n1 (b − 1) (nv = n1 n2 of
# them), −v⊥ is c' = nv + 1 − c. The doubled-box state is point-symmetric, F(x, y, v⊥) = F(−x, −y, −v⊥), and the shift commutes
# with P, so the shifted line of c already holds the shifted line of c' on its image half: half node h at c' is doubled node
# −x_h (index mod(1 − h, Nd) + 1) at −y on the line of c. Only the representatives c ≤ nr = ⌈nv/2⌉ are transformed (half
# the FFT and table work, and half the buffer); the self-paired c = (nv + 1)/2 (v⊥ = 0, nv odd) is its own image.
const PM_PAIR_VPERP = Ref(true)

@kernel function _pm_extend_slice_kernel!(sd, @Const(hs), N1, N2, n1, n2)
    i, j, k, a, b = @index(Global, NTuple)
    if i <= N1
        @inbounds sd[i, j, k, a, b] = hs[i, j, k, a, b]
    else
        @inbounds sd[i, j, k, a, b] = hs[2N1 - i, mod(1 - j, N2) + 1, k, n1 + 1 - a, n2 + 1 - b]
    end
end

# The representatives c ≤ nr of one slice (hs: (N1, N2, N3, nv)) on the doubled line (sd: (Nd, N2, N3, nr)).
@kernel function _pm_extend_pairs_kernel!(sd, @Const(hs), N1, N2, nv)
    i, j, k, c = @index(Global, NTuple)
    if i <= N1
        @inbounds sd[i, j, k, c] = hs[i, j, k, c]
    else
        @inbounds sd[i, j, k, c] = hs[2N1 - i, mod(1 - j, N2) + 1, k, nv + 1 - c]
    end
end

# Back to the half box: c ≤ nr from nodes 1 … N1 of its own line, c > nr from the image half of the line of nv + 1 − c.
@kernel function _pm_restrict_pairs_kernel!(hs, @Const(sd), Nd, N2, nv, nr)
    h, j, k, c = @index(Global, NTuple)
    if c <= nr
        @inbounds hs[h, j, k, c] = sd[h, j, k, c]
    else
        @inbounds hs[h, j, k, c] = sd[mod(1 - h, Nd) + 1, mod(1 - j, N2) + 1, k, nv + 1 - c]
    end
end

# The extended slice, its real-to-complex buffer and plans, the density transform on the doubled x grid, and the
# wavenumbers of the doubled box (x1) and of the half box (x2, x3) for the shift tables. With v⊥ pairs the slice buffers hold
# the nr representatives only.
function _pm_fused_buffers(m::PointMirrorKinetic)
    pair = PM_PAIR_VPERP[]
    m.fbuf[] !== nothing && m.fbuf[].pair == pair && return m.fbuf[]
    m.fbuf[] = nothing
    f = m.inner.dist
    DT = eltype(f.data)
    sz = size(f.data)
    Nd = length(m.gd.xaxes[1])
    dsz = (Nd, sz[2:end]...)                                 # the extended f (never allocated whole)
    nv = sz[4] * sz[5]
    nr = (nv + 1) ÷ 2
    ssz = pair ? (dsz[1:3]..., nr) : dsz[1:end-1]            # one extended slice (its representatives with pairs)
    csz = (Nd ÷ 2 + 1, Base.tail(ssz)...)
    sd = similar(f.data, DT, ssz)
    buf = similar(f.data, Complex{DT}, csz)
    fwd = plan_rfft(sd, 1:3; _fft_kw(sd)...)
    inv = plan_brfft(buf, Nd, 1:3; _fft_kw(sd)...)
    nhat = similar(f.data, Complex{DT}, csz[1:3])
    n = similar(f.data, DT, dsz[1:3])
    dinv = plan_brfft(nhat, Nd, 1:3)
    hp = _get_plan(f, m.gh)
    k1 = similar(f.data, DT, Nd)
    copyto!(k1, DT.((2pi / (Nd * m.gd.delta[1])) .* fftfreq(Nd, Nd)))
    plan = (kx = (k1, hp.kx[2], hp.kx[3]), vaxes = hp.vaxes)
    m.fbuf[] = (; sd, buf, fwd, inv, nhat, n, dinv, plan, dsz, csz = (csz[1:3]..., sz[4:end]...), nslice = sz[end], pair,
                nv, nr)
    return m.fbuf[]
end

# Free streaming of the half-box species by the composition of `shifts` (as `_fused_advect_x!`): per slice along v∥,
# extend to the doubled x line, one forward real-to-complex FFT over (x1, x2, x3), the doubled-box shift tables, one inverse,
# restrict to nodes 1 … N1 (with v⊥ pairs: the representatives only, both halves written back). With `density_after = m > 0`,
# returns the density on the doubled box after the first m shifts (with pairs: reduced over the representatives, the
# self-paired one at weight ½, then n = n_r + P n_r).
function _pm_fused_advect!(m::PointMirrorKinetic, shifts; density_after::Int = 0)
    sp, gh = m.inner, m.gh
    f = sp.dist
    DT = eltype(f.data)
    fb = _pm_fused_buffers(m)
    N1, N2, N3 = size(f.data, 1), size(f.data, 2), size(f.data, 3)
    n1, n2 = size(f.data, 4), size(f.data, 5)
    Nd = fb.dsz[1]
    N = prod(fb.dsz[1:3])
    vdirs = _default_vdirs(gh)
    Cs = map(s -> _shift_coefficients(sp, gh, s, vdirs), Tuple(shifts))
    T = _shift_tables(fb.plan, f, Cs, fb.csz; scale = DT(1 / N), sz = fb.dsz)
    D = density_after > 0 ? _shift_tables(fb.plan, f, Cs[1:density_after], fb.csz; scale = DT(1 / N), sz = fb.dsz) : nothing
    D === nothing || fill!(fb.nhat, zero(eltype(fb.nhat)))
    nvs = size(T[1], 2) ÷ fb.nslice
    be = get_backend(f.data)
    if fb.pair
        nv, nr = fb.nv, fb.nr
        nv == nvs || error("point mirror: v⊥ nodes per slice $nvs ≠ n1 n2 = $nv")
        D === nothing || isodd(nv) && (view(D[1], :, nr:nv:size(D[1], 2)) .*= DT(1 / 2))   # the self-paired v⊥ = 0
        ext! = _pm_extend_pairs_kernel!(be)
        res! = _pm_restrict_pairs_kernel!(be)
        for i in 1:fb.nslice
            hs = reshape(_last_slice(f.data, i), N1, N2, N3, nv)
            cols = (i-1)*nvs+1:(i-1)*nvs+nr
            ext!(fb.sd, hs, N1, N2, nv; ndrange = size(fb.sd))
            _mul!(fb.buf, fb.fwd, fb.sd)
            D === nothing || _reduce_density!(fb.nhat, fb.buf, map(t -> view(t, :, cols), D), 3)
            _multiply_tables!(fb.buf, map(t -> view(t, :, cols), T), 3)
            _mul!(fb.sd, fb.inv, fb.buf)
            res!(hs, fb.sd, Nd, N2, nv, nr; ndrange = size(hs))
        end
    else
        ext! = _pm_extend_slice_kernel!(be)
        for i in 1:fb.nslice
            hs = _last_slice(f.data, i)
            cols = (i-1)*nvs+1:i*nvs
            ext!(fb.sd, hs, N1, N2, n1, n2; ndrange = size(fb.sd))
            _mul!(fb.buf, fb.fwd, fb.sd)
            D === nothing || _reduce_density!(fb.nhat, fb.buf, map(t -> view(t, :, cols), D), 3)
            _multiply_tables!(fb.buf, map(t -> view(t, :, cols), T), 3)
            _mul!(fb.sd, fb.inv, fb.buf)
            hs .= view(fb.sd, 1:N1, :, :, :, :)
        end
    end
    KernelAbstractions.synchronize(be)
    D === nothing && return nothing
    _mul!(fb.n, fb.dinv, fb.nhat)
    fb.pair && return (fb.n .+ fb.n[m.ixr, m.iy, :]) .* DT(prod(gh.delta[4:6]))
    return fb.n .* DT(prod(gh.delta[4:6]))
end

# The merged free streaming of es_charge_form.jl (`_free_merge!`, `_free_applied_ahead!`, `es_sync_free!`) on this species.
_can_merge(sp::PointMirrorSpecies) = _pm(sp).fourier
_free_key(sp::PointMirrorSpecies) = objectid(_pm(sp).inner.dist.data)
_fused_advect_x!(sp::PointMirrorSpecies, grid::CartGrid, shifts; density_after::Int = 0, vdirs = nothing) =
    _pm_fused_advect!(_pm(sp), shifts; density_after)

# The periodic moment predictor of the doubled box from the half-box moments extended by the image: M_(p,q,r) of the image
# node is (−1)^{p+q} M_(p,q,r) of its half node at −x2 (u⊥ → −u⊥).
function _pm_periodic_predictor(m::PointMirrorKinetic, dt, phase, order::Integer)
    sp, gh = m.inner, m.gh
    eas, vth = electric_acceleration_scale(sp), thermal_velocity(sp)
    p½ = _stage_phase(sp, gh, dt, phase)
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
