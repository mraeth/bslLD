# Full-f drift-kinetic species (no δf split).
#
# State F(x, v∥) on its own 1V grid (the x axes of the field grid and one v∥ axis, in units of 1/√m),
# no perpendicular temperature (no mirror force), uniform B0 = b0 b̂ with b̂ = x̂3. Guiding-centre
# Vlasov equation
#
#   ∂t F + u_E·∇F + v ∂∥F + (q/√m) E∥ ∂_v F = 0,   u_E = E×b̂/b0 = b̂×∇φ/b0.
#
# Free part (`advectX!`): parallel streaming. Field part:
# the parallel kick (`advectV!`) and the E×B advection (`advectExB!`) of the spectral
# bracket with φ frozen over the step, by classical RK4 (`exb_rk4!`; stable for k_max|u_E|Δt ≤ 2.8; at linear order about an
# x-dependent F the same as one Euler step), with the 3/2-padded bracket. In the charge-form step the
# kick is applied in halves around the E×B push (`_push_stage!`), second order in their commutator.
# A drift species: E×B density response and polarisation density in the field solve.
# Filamentation filter (`vfilter`): the streaming makes F ∝ exp(−i k∥ v∥ t), whose v∥-Fourier wavenumber k∥t grows until it
# wraps at the grid Nyquist and recurs at T_R = 2π/(k∥Δv∥). The filter σ(η) = exp(−α η^p), η = |k_v|/k_v,max, on the v∥
# spectrum (Hou–Li form) removes the filaments before they wrap; it keeps k_v = 0 (the density) exactly and the low k_v
# (the moments that carry the current) to round-off. Applied once per step, after the second streaming half.
# Hyperviscous filter in k_y (`kyfilter`): F̂(k_y) ← F̂(k_y) exp(−ν Δt (|k_y|/k_c)^(2n)) along x2 once per step (with the v∥ filter),
# a damping rate ν (|k_y|/k_c)^(2n) on every k_y ≠ 0 component (k_y = 0, the y average, exactly kept): it cuts the fast ETG-like
# modes above k_c while leaving k_y ≪ k_c alone. The trial pushes of the stage solve apply it too, so the solve stays consistent.

struct FullDK{DG<:DistributionGrid,G<:Grid,MT,VM,KF} <: DistributionModel
    dist::DG      # F on `grid`
    grid::G       # x axes and boundaries of the field grid, one v∥ axis
    T_e::Vector{Float64}  # electron temperature along x1 (the Maxwellian of the initial state and of G(k∥))
    method::MT    # Fourier() or Lagrange(order) for the parallel streaming
    dealias::Padded  # the 3/2-padded bracket of the RK4 E×B push, with its number of chunks
    vmask::VM     # nothing, or the filter σ on the v∥ FFT wavenumbers (backend vector, shaped to broadcast against F)
    kyrate::KF    # nothing, or the damping rate ν (|k_y|/k_c)^(2n) on the x2 FFT wavenumbers, shaped to broadcast against F
end

"""
    FullDK(field_grid, n; T_e, Nv = 64, vmax = 6, method = Fourier(), dealias = Padded(), vfilter = nothing, kyfilter = nothing)

Full-f drift-kinetic model on the x axes of `field_grid` with a v∥ axis of `Nv` intervals (`Nv + 1`
nodes) on ±`vmax` √max T_e, initialised as n(x) F_M(v∥; T_e(x1)) with the density `n` (a host or device array of the spatial
shape) and a Maxwellian normalised on the grid at every x1. `T_e`: a number, a vector along x1, or a function of x1. Species: `Species(FullDK(grid, n; T_e); q = -1, m = μ)`.
The boundaries are those of `field_grid`: periodic, or [`PointMirror`](@ref) walls along x1. The species is refused on a
grid with other x axes or boundaries.
The E×B advection needs b̂ = x̂3 (`field_grid.Bdir == 3`); it is integrated over the step by RK4
with φ frozen and the 3/2-padded bracket `dealias` ([`Padded`](@ref); `Padded(; chunks)` trades memory for time).
`vfilter`: nothing, or `(α, p)` of the filamentation filter exp(−α (|k_v|/k_v,max)^p) on the v∥ spectrum once per step
(e.g. `(36, 36)`), against the recurrence at 2π/(k∥Δv∥).
`kyfilter`: nothing, or `(ν, k_c, n)` of the hyperviscous damping exp(−ν Δt (|k_y|/k_c)^(2n)) of F in k_y (x2, periodic) once per
step (e.g. `(0.5, 20.0, 8)`). `advectX!` does not filter: a step calls [`apply_filters!`](@ref) after its last streaming.
"""
function FullDK(
    field_grid::CartGrid,
    n::AbstractArray;
    T_e,
    Nv::Int = 64,
    vmax::Real = 6,
    method = Fourier(),
    dealias::Padded = Padded(),
    vfilter = nothing,
    kyfilter = nothing,
)
    x1 = collect(field_grid.xaxes[1])
    Te =
        T_e isa Real ? fill(Float64(T_e), length(x1)) :
        T_e isa AbstractVector ? Vector{Float64}(T_e) : Float64.(T_e.(x1))
    length(Te) == length(x1) ||
        throw(ArgumentError("T_e has $(length(Te)) values, the x1 axis $(length(x1))"))
    all(>(0), Te) || throw(ArgumentError("T_e must be positive"))
    field_grid.Bdir == 3 ||
        throw(ArgumentError("FullDK needs b̂ = x̂3 (Bdir = 3) for the E×B bracket"))
    nx = length(field_grid.xaxes)
    _check_walls(field_grid, method, ())             # no streaming along x1
    size(n) == Tuple(length.(field_grid.xaxes)) || throw(
        ArgumentError(
            "density of size $(size(n)), grid $(Tuple(length.(field_grid.xaxes)))",
        ),
    )
    vm = vmax * sqrt(maximum(Te))
    grid = Grid(
        vcat(Vector{Float64}(field_grid.min[1:nx]), -vm),
        vcat(Vector{Float64}(field_grid.max[1:nx]), vm),
        vcat(collect(length.(field_grid.xaxes)), Nv),
        nx,
        field_grid.b0,
        field_grid.Bdir;
        field_grid.boundary,
    )
    v, dv = collect(grid.vaxes[1]), grid.delta[nx+1]
    g = exp.(-reshape(v, 1, :) .^ 2 ./ (2 .* Te))          # (x1, v∥)
    g ./= dv .* sum(g; dims = 2)
    sf = ScalarField(
        backend_array(
            Array{Float64}(n) .* reshape(g, length(x1), ntuple(_ -> 1, nx - 1)..., :),
        ),
    )
    dist = DistributionGridImpl{nx,1,Cart,typeof(sf)}(sf)
    along(w, d) = _on(sf.data, reshape(w, ntuple(i -> i == d ? length(w) : 1, nx + 1)))
    vmask = nothing
    if vfilter !== nothing
        α, p = vfilter
        nv = length(v)
        vmask = along(exp.(-α .* (abs.(fftfreq(nv, nv)) ./ (nv / 2)) .^ p), nx + 1)
    end
    kyrate = nothing
    if kyfilter !== nothing
        ν, kc, nn = kyfilter
        (ν >= 0 && kc > 0 && nn >= 1) ||
            throw(ArgumentError("kyfilter = (ν ≥ 0, k_c > 0, n ≥ 1), got $kyfilter"))
        Ny = length(grid.xaxes[2])
        ky = 2π / (Ny * grid.delta[2]) .* abs.(fftfreq(Ny, Ny))          # periodic x2: L_y = N_y Δy
        kyrate = along(ν .* (ky ./ kc) .^ (2nn), 2)
    end
    return FullDK(dist, grid, Te, method, dealias, vmask, kyrate)
end

const FullDKSpecies = Species{<:AbstractFloat,<:FullDK}

# The grid of a `FullDK` species, for use with `grid`, which must have the same x axes and boundaries. All pushes, moments
# and field solves of the species check it, except `exb_rk4!`, which works on the grid it is given.
_check_model_grid(sp, grid) = nothing
_check_model_grid(sp::FullDKSpecies, grid) = (_model_grid(sp, grid); nothing)
function _model_grid(sp::FullDKSpecies, grid)
    own = getfield(sp, :model).grid
    own.xaxes == grid.xaxes && own.boundary == grid.boundary && return own
    throw(
        ArgumentError(
            "FullDK was built on a field grid with the x axes $(own.xaxes) and boundaries $(own.boundary), " *
            "and is used with $(grid.xaxes), $(grid.boundary)",
        ),
    )
end

# A model without a parallel axis has k∥ = 0: no streaming and no kick.
_has_parallel(md::FullDK) = md.grid.Bdir <= length(md.grid.xaxes)

# Parallel streaming and parallel kick. The gyro-phase of `simTime` has no effect along b̂. Direction and method are
# fixed by the model; without these methods such a call would reach the one of the kinetic species.
function advectX!(sp::FullDKSpecies, grid::CartGrid, simTime::SimulationTime; kw...)
    isempty(kw) || _fulldk_fixed()
    md, pz, own = getfield(sp, :model), grid.Bdir, _model_grid(sp, grid)
    _has_parallel(md) && _advect_x!(sp, own, simTime, pz:pz, md.method, (pz,))
    return nothing
end
function advectV!(
    sp::FullDKSpecies,
    grid::CartGrid,
    simTime::SimulationTime,
    E::VectorField;
    kw...,
)
    isempty(kw) || _fulldk_fixed()
    md, pz, own = getfield(sp, :model), grid.Bdir, _model_grid(sp, grid)
    _has_parallel(md) && _advect_v!(sp, own, simTime, E, 1:1, md.method, (pz,))
    return nothing
end

advectX!(::FullDKSpecies, ::CartGrid, ::SimulationTime, ::Int; kw...) = _fulldk_fixed()
advectV!(::FullDKSpecies, ::CartGrid, ::SimulationTime, ::VectorField, ::Int; kw...) =
    _fulldk_fixed()
_fulldk_fixed() = throw(
    ArgumentError(
        "FullDK is advected along b̂ with its own method: no direction, no keywords",
    ),
)

"""
    apply_filters!(sp, dt)

The filters of a species for one step of length `dt`, once per step after the last streaming: `vfilter` and `kyfilter` of
[`FullDK`](@ref); nothing for other species.
"""
apply_filters!(sp, dt) = nothing
function apply_filters!(sp::FullDKSpecies, dt)
    md = getfield(sp, :model)
    F = md.dist.data
    md.vmask !== nothing && _has_parallel(md) && _filter!(F, md.vmask, ndims(F):ndims(F))
    md.kyrate !== nothing && _filter!(F, exp.(-dt .* md.kyrate), 1:2)
    return nothing
end

# F ← F times the factors σ on its Fourier modes along `dims` (σ of k_y uses the dims 1:2, which rocFFT can batch, unlike 2:2).
function _filter!(f, σ, dims)
    f .= real.(_planned_fft(σ .* _planned_fft(complex(f), dims), dims, true))
    return f
end

"""
    advectExB!(sp, grid, simTime, φ::ScalarField)

E×B advection of a drift species by the frozen potential `φ`, over `simTime.fraction_dt * simTime.dt`.
"""
function advectExB!(sp::FullDKSpecies, grid::Grid, simTime::SimulationTime, φ::ScalarField)
    md = getfield(sp, :model)
    dt = _effective_dt(simTime)
    _exb_rk4!(md.dist, φ, _model_grid(sp, grid), dt, md.dealias)
    return nothing
end
function exb_rk4!(
    sp::FullDKSpecies,
    phi::ScalarField,
    grid::CartGrid,
    dt::Real;
    dealias::Union{Collocation,Padded} = Padded(),
)
    _exb_rk4!(sp.dist, phi, grid, dt, dealias)
    return sp
end

# Charge density q ∫F and the parallel current q (1/√m) ∫v F at index Bdir.
function moments_at(sp::FullDKSpecies, grid::Grid, phase::Real)
    dist, own = sp.dist, _model_grid(sp, grid)
    n = compute_density(dist, own).data
    J = sp.q * thermal_velocity(sp) .* compute_current(dist, own)[1].data
    z = zero(n)
    return (sp.q .* n, ntuple(d -> d == grid.Bdir ? J : z, 3))
end

response_class(::FullDK) = Drift()
