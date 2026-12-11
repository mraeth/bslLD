# Pushes of a kinetic species in the rotating frame of the advectors, the building blocks of the
# explicit-species time steps (see the model interface in species.jl):
#   push_free!(sp, grid, dt, half; phase, B)  field-free half step, `FirstHalf()` before / `SecondHalf()` after the kick
#   push_field!(sp, E, grid, dt; phase)       kick by the field E over dt
# Velocities are in units of the species thermal speed 1/√m. The gyration is in the rotating frame:
# the phase points ¼, ½, ¾, 1 of a step (`phase` = gyro-phase at t^n) follow the kinetic steppers of the
# examples. `B` (the magnetic field of the drift-kinetic models) is ignored by the kinetic model.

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
