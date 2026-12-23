# Pushes of a kinetic species in the rotating frame of the advectors, the building blocks of the
# explicit-species time steps (see the model interface in species.jl):
#   push_free!(sp, grid, dt, half; phase, B)  field-free half step, `FirstHalf()` before / `SecondHalf()` after the kick
#   push_field!(sp, E, grid, dt; phase)       kick by the field E over dt
# Velocities are in units of the species thermal speed 1/√m. The gyration is in the rotating frame:
# the reference gyro-phase (`phase` = value at t^n, see `gyro_angle`) is evaluated at the midpoints of the sub-steps of an X–V–X Strang step:
# ¼ of the step for the first half step, ½ for the kick, ¾ for the second half step.
# `B` is the magnetic field of the drift-kinetic models; the keyword is part of the interface and the kinetic model
# ignores it (the field is the grid's `b0`). Cartesian grids only (the polar advectors have no gyro-phase argument).

function _kinetic_time(sp::KineticSpecies, grid::CartGrid, dt, phase, at, fraction)
    t = SimulationTime(dt, dt)
    t.phase = phase + at * phase_advance(sp, grid, dt)
    t.fraction_dt = fraction
    return t
end

_free_phase(::FirstHalf) = 0.25
_free_phase(::SecondHalf) = 0.75

push_free!(
    sp::KineticSpecies,
    grid::CartGrid,
    dt::Real,
    half::StepHalf;
    phase = 0,
    B = nothing,
) = (
    advectX!(
        sp,
        grid,
        _kinetic_time(sp, grid, dt, phase, _free_phase(half), 0.5);
        sp.method,
    );
    sp
)

push_field!(sp::KineticSpecies, E::VectorField, grid::CartGrid, dt::Real; phase = 0) =
    (advectV!(sp, grid, _kinetic_time(sp, grid, dt, phase, 0.5, 1.0), E; sp.method); sp)
