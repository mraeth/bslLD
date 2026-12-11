# A species is a mass m and charge q (ion units) plus a model: the model type carries the
# equations of motion and owns the whole state (a distribution, or the moments a fluid evolves).
# Methods dispatch on the model parameter, e.g. `push_free!(sp::Species{<:Any,<:Kinetic}, ...)`.
# Fields of the model are reachable from the species (`sp.dist`, `sp.delta_n`, ...); the names `m`, `q`, `model` belong to
# the species, reach a model field of that name by `sp.model.m`. `sp.data` is `sp.dist.data` for distribution models.
#
# What a model provides for the explicit-species time steps, and where it is defined (kinetic model). Pushes and
# moments dispatch on the species (they use its m, q); the model decides only through its type parameter:
#   push_free!, push_field!     field-free half step (FirstHalf/SecondHalf below) and field kick   maxwell/charge_form.jl
#   moments_at                  charge density and current                                         maxwell/charge_form.jl
#   response_class              coupling to a field solve (Magnetised, Drift)                      maxwell/charge_form.jl
#   save_state, restore_state!  trial-push protocol of the corrector steps                         time_stepping.jl
#   phase_advance

abstract type AbstractModel end
# Models whose state is a distribution function on a phase-space grid.
abstract type DistributionModel <: AbstractModel end

struct Species{PDT<:AbstractFloat,M<:AbstractModel}
    m::PDT
    q::PDT
    model::M
    function Species{PDT,M}(m, q, model) where {PDT<:AbstractFloat,M<:AbstractModel}
        m > 0 || throw(ArgumentError("species mass m must be positive"))
        return new{PDT,M}(m, q, model)
    end
end

"""
    Kinetic(dist; boundary = Periodic(), method = default_x_method(boundary))

Full-orbit kinetic model: the distribution `dist` on the phase-space grid, with the gyration in the rotating frame of
the advectors. `boundary` is the x1 boundary of its free streaming (`Periodic()`, `Mirror()` or `PointMirror()`, walls on
the first and last x1 node; x2, x3 stay periodic) and `method` the interpolation of the x advection (`Fourier()` or
`Lagrange(W)`; default `Fourier()`, and `Lagrange(8)` for `Mirror()`, which has no spectral push).
`Kinetic(dist; x_boundary = :periodic | :mirror | :point_mirror, order = 8)`: the earlier form, walls with
`Lagrange(order)`.
"""
struct Kinetic{DG<:DistributionGrid,B<:XBoundary,XM} <: DistributionModel
    dist::DG
    boundary::B
    method::XM
    function Kinetic(dist::DG, boundary::B, method::XM) where {DG<:DistributionGrid,B<:XBoundary,XM}
        method isa Union{Fourier,Lagrange} ||
            throw(ArgumentError("Kinetic: method must be Fourier() or Lagrange(W), got $method"))
        boundary isa Mirror && method isa Fourier &&
            throw(ArgumentError("Kinetic: Mirror() has no Fourier push; use Lagrange(W) or PointMirror()"))
        return new{DG,B,XM}(dist, boundary, method)
    end
end
function Kinetic(dist::DistributionGrid; boundary::XBoundary = Periodic(), method = default_x_method(boundary),
                 x_boundary::Union{Symbol,Nothing} = nothing, order::Int = 8)
    x_boundary === nothing && return Kinetic(dist, boundary, method)
    x_boundary in (:periodic, :mirror, :point_mirror) ||
        throw(ArgumentError("x_boundary must be :periodic, :mirror or :point_mirror"))
    x_boundary === :periodic && return Kinetic(dist, Periodic(), Fourier())
    return Kinetic(dist, x_boundary === :mirror ? Mirror() : PointMirror(), Lagrange(order))
end

# The Lagrange method of an x1 wall push, or nothing (periodic x1, or the spectral point mirror).
_x_wall_method(m::Kinetic) = m.boundary isa Periodic || m.method isa Fourier ? nothing : m.method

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

# The two field-free half steps of an X–C–X step: before and after the kick by the stage field.
abstract type StepHalf end
struct FirstHalf <: StepHalf end
struct SecondHalf <: StepHalf end

import PlasmaCore: backend_copy
backend_copy(model::Kinetic) = Kinetic(backend_copy(model.dist), model.boundary, model.method)
backend_copy(sp::Species) = Species(sp.m, sp.q, backend_copy(getfield(sp, :model)))
