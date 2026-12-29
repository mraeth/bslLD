# A species is a mass m and charge q (ion units) plus a model: the model type carries the
# equations of motion and owns the whole state (a distribution, or the moments a fluid evolves).
# Methods dispatch on the model parameter, e.g. `advectX!(sp::Species{<:Any,<:Kinetic}, ...)`.
# Fields of the model are reachable from the species (`sp.dist`, ...); the names `m`, `q`, `model` belong to
# the species, reach a model field of that name by `sp.model.m`. `sp.data` is `sp.dist.data` for distribution models;
# every `DistributionModel` must therefore have a field `dist` (all `DistSpecies` methods use `sp.dist`).
#
# What a model provides for the explicit-species time steps, and where it is defined (kinetic model). Pushes and
# moments dispatch on the species (they use its m, q); the model decides only through its type parameter:
#   advectX!, advectV!          free streaming and field kick over a `substep`                     kinetics/advectorCart.jl
#   apply_filters!              filters at the end of a step (default: none)                      maxwell/dk_full.jl
#   advectExB!                  E×B push (drift species only)                                     maxwell/dk_full.jl
#   moments_at                  charge density and current                                         kinetics/moments.jl
#   response_class              coupling to a field solve (Magnetised, Drift)                      maxwell/species_coupling.jl
#   save_state, restore_state!  trial-push protocol of the corrector steps                         time_stepping.jl

abstract type AbstractModel end
# Models whose state is a distribution function on a phase-space grid.
abstract type DistributionModel <: AbstractModel end

struct Species{PDT<:AbstractFloat,M<:AbstractModel}
    m::PDT
    q::PDT
    model::M
    function Species{PDT,M}(m, q, model) where {PDT<:AbstractFloat,M<:AbstractModel}
        m > 0 || throw(ArgumentError("species mass m must be positive"))
        clash = filter(in((:m, :q, :model)), collect(fieldnames(M)))
        isempty(clash) || throw(
            ArgumentError(
                "model $M has fields $clash, which the species' own m, q, model would shadow",
            ),
        )
        return new{PDT,M}(m, q, model)
    end
end

"""
    Species(m, q, model)
    Species(m, q, dist)
    Species(model; q, m)

A species: mass `m`, charge `q` and an equation-of-motion model that owns the state (here `Kinetic`).
Methods dispatch on the model type, e.g. `Species{<:Any,<:Kinetic}`. The model's fields are reachable
from the species (`sp.dist`), except the names `m`, `q`, `model`. `Species(m, q, dist)` wraps a
distribution in `Kinetic`; `Species(model; q, m)` takes both keywords (no defaults: a forgotten
`q = -1` would make a unit ion silently).
"""
Species

# Full-orbit kinetic model (gyration in the rotating frame of the advectors).
"""
    Kinetic(grid; boundary = Periodic(), method = Fourier())
    Kinetic(dist; boundary = Periodic(), method = Fourier())

Full-orbit kinetic model: the distribution `dist` on the phase-space grid, with the gyration in
the rotating frame of the advectors. `Kinetic(grid)` allocates f = 0 on the
active backend, to be filled through the species: `sp.data .= backend_array(f)`.

- `boundary`: the boundary of each x direction, a tuple like `(PointMirror(), Periodic(), Periodic())`, or one for all
  directions: `Periodic()`, [`Mirror()`](@ref Mirror) (needs `method = Lagrange(W)`) or
  [`PointMirror()`](@ref PointMirror) (along x1 only, the others periodic).
- `method`: the default method of `advectX!` and `advectV!`, e.g. `Fourier(; chunks = 8)` or `Lagrange(W)`.

`Kinetic(grid)` checks that the grid and the method support the walls (for the default `vdirs`). `Kinetic(dist)` has no
grid: there the same checks run at the first push.
"""
struct Kinetic{DG<:DistributionGrid,B<:Tuple,MT} <: DistributionModel
    dist::DG
    boundary::B
    method::MT
    function Kinetic(dist::DistributionGrid{DT,NX}, boundary, method) where {DT,NX}
        b = _x_boundaries(boundary, NX)
        _check_mirror_method(b, method)
        return new{typeof(dist),typeof(b),typeof(method)}(dist, b, method)
    end
end
Kinetic(dist::DistributionGrid; boundary = Periodic(), method = Fourier()) =
    Kinetic(dist, boundary, method)
function Kinetic(grid::Grid; boundary = Periodic(), method = Fourier())
    NX, NV = length(grid.xaxes), length(grid.vaxes)
    boundary = _x_boundaries(boundary, NX)
    _check_walls(grid, boundary, method)
    sf = ScalarField(zeros(Tuple(length.((grid.xaxes..., grid.vaxes...)))))
    ID = grid isa CartGrid ? Cart : Polar
    return Kinetic(DistributionGridImpl{NX,NV,ID,typeof(sf)}(sf); boundary, method)
end

function Species(m::Real, q::Real, model::AbstractModel)
    T = promote_type(typeof(float(m)), typeof(float(q)))
    return Species{T,typeof(model)}(T(m), T(q), model)
end
Species(m::Real, q::Real, dist::DistributionGrid) = Species(m, q, Kinetic(dist))
Species(model::AbstractModel; q::Real, m::Real) = Species(m, q, model)

const DistSpecies = Species{<:AbstractFloat,<:DistributionModel}
const KineticSpecies = Species{<:AbstractFloat,<:Kinetic}

function Base.getproperty(sp::Species, sym::Symbol)
    hasfield(Species, sym) && return getfield(sp, sym)
    model = getfield(sp, :model)
    sym === :data && model isa DistributionModel && return model.dist.data
    return getproperty(model, sym)
end
Base.propertynames(sp::Species{<:Any,M}) where {M} = (
    fieldnames(Species)...,
    propertynames(getfield(sp, :model))...,
    (M <: DistributionModel ? (:data,) : ())...,
)

@inline thermal_velocity(s::Species) = inv(sqrt(s.m))
@inline electric_acceleration_scale(s::Species) = s.q / sqrt(s.m)
gyro_frequency(s::Species, grid::Grid) = abs(s.q) / s.m * grid.b0

# There is one gyro-phase for all species, the reference phase φ = b0 t of a particle with m = q = 1 (normalised ion
# units; `simTime.phase`, the `phase` arguments). The velocity frame of a species is rotated by its own angle (q/m) φ.
# φ must not be wrapped to 2π: (q/m) φ would jump for a q/m that is not an integer.
@inline gyro_angle(s::Species, phase) = s.q / s.m * phase

import PlasmaCore: backend_copy
backend_copy(model::Kinetic) =
    Kinetic(backend_copy(model.dist), model.boundary, model.method)
backend_copy(sp::Species) = Species(sp.m, sp.q, backend_copy(getfield(sp, :model)))
