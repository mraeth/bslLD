# Interface of a species model for the explicit-species time steps (X–C–X, kick–drift splittings).
#
# A species is a charge q and mass m plus a model (species.jl) that owns the state and the equations of
# motion. Every model provides
#   push_free!(sp, grid, dt, half; phase, B)  field-free half step, half = FirstHalf() before / SecondHalf()
#                                             after the kick; B = B^n (first) or B^{n+1} (second), used by
#                                             drift-kinetic models
#   push_field!(sp, E, grid, dt; phase)       kick by the field E over dt
#   moments_at(sp, grid, phase)               (charge density q n, field-indexed current J)
# and the helpers of the steps that push trial copies: `_save` / `_restore!` (state of a trial push),
# `_stage_phase` / `_end_phase` (gyro-phase of the stage, ½ dt, and of the end of the step).
#
# The response class of a model selects its coupling to a field solve:
#   Magnetised   ⊥ current responds through (q²n/m) E (kinetic, Lorentz fluid)
#   Drift        E×B current; carries the polarisation density (drift-kinetic and drift-fluid electrons)
#
# This file defines the interface for the kinetic model; further models add their methods.

abstract type ResponseClass end
struct Magnetised <: ResponseClass end
struct Drift <: ResponseClass end
response_class(::Kinetic) = Magnetised()
response_class(sp::Species) = response_class(getfield(sp, :model))
is_drift(sp) = response_class(sp) isa Drift

# ── Kinetic species ───────────────────────────────────────────────────────────
# Velocities in units of the species thermal speed 1/√m: the physical current is q/√m times
# `compute_current`, and its response to a kick is (q²/m) n E. The gyration is in the rotating
# frame: the phase points ¼, ½, ¾, 1 of the step follow stepMidpoint!.

function _kinetic_time(sp::KineticSpecies, grid::Grid, dt, phase, at, fraction)
    t = SimulationTime(dt, dt)
    t.phase = phase + at * gyro_frequency(sp, grid) * dt
    t.fraction_dt = fraction
    return t
end

_free_phase(::FirstHalf) = 0.25
_free_phase(::SecondHalf) = 0.75

push_free!(sp::KineticSpecies, grid::Grid, dt::Real, half::StepHalf; phase = 0, B = nothing) =
    (advectX!(sp, grid, _kinetic_time(sp, grid, dt, phase, _free_phase(half), 0.5)); sp)

push_field!(sp::KineticSpecies, E::VectorField, grid::Grid, dt::Real; phase = 0) =
    (advectV!(sp, grid, _kinetic_time(sp, grid, dt, phase, 0.5, 1.0), E); sp)

function moments_at(sp::KineticSpecies, grid::Grid, phase::Real)
    J = compute_current(sp, grid, phase)
    s = sp.q * thermal_velocity(sp)
    z = zero(J[1].data)
    return (sp.q .* compute_density(sp.dist, grid).data,
            ntuple(d -> d <= length(J) ? s .* J[d].data : z, 3))
end

# State saved and restored around the trial push (distribution models; other models define theirs).
_save(sp::DistSpecies) = copy(sp.dist.data)
_restore!(sp::DistSpecies, s) = (sp.dist.data .= s; sp)

# Phase of the stage (½) and of the end of the step (1) for the moments: only the gyrating kinetic
# species advance it, the others (fluids, DK) ignore the gyro-phase.
_stage_phase(sp, grid, dt, phase) = phase
_end_phase(sp, grid, dt, phase) = phase
_stage_phase(sp::KineticSpecies, grid, dt, phase) = phase + 0.5 * gyro_frequency(sp, grid) * dt
_end_phase(sp::KineticSpecies, grid, dt, phase) = phase + gyro_frequency(sp, grid) * dt
