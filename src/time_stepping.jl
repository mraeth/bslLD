# Time stepping. Library steppers (`step_<scheme>!(state, sol, grid, solver, dt; kwargs...)`, built only from the
# public building blocks of the models and solvers) and the helpers they share.
#
# Trial-push protocol of the steps that correct a prediction (a trial push with a predicted field, its defect
# fed back, the state restored): every species provides save_state(sp) and restore_state!(sp, state).

# State saved and restored around the trial push (distribution models; other models define theirs).
save_state(sp::DistSpecies) = copy(sp.dist.data)
restore_state!(sp::DistSpecies, s) = (sp.dist.data .= s; sp)

"""
    substep(simTime, grid, a, b; at = (a + b) / 2) -> SimulationTime

The part from `a dt` to `b dt` of the step of `simTime`, for [`advectX!`](@ref) and [`advectV!`](@ref): its length is
(b − a) dt, and the reference gyro-phase is the one at `at dt`, by default the middle. `simTime` is the
whole step, with the phase at its start (not itself a `substep`), and is not changed. An X–V–X Strang step:

    advectX!(sp, grid, substep(simTime, grid, 0, 1/2))
    advectV!(sp, grid, substep(simTime, grid, 0, 1), E)
    advectX!(sp, grid, substep(simTime, grid, 1/2, 1))

A V–X–V step that kicks with the fields at its ends takes `at = 0` and `at = 1` for the kicks. `b < a` undoes a sub-step.
"""
function substep(
    simTime::SimulationTime,
    grid::Grid,
    a::Real,
    b::Real;
    at::Real = (a + b) / 2,
)
    t = SimulationTime(simTime.dt, simTime.dt)
    t.phase = simTime.phase + at * grid.b0 * simTime.dt
    t.fraction_dt = b - a
    return t
end

"""
    advance!(simTime, grid)

Advance the time by one step and the reference gyro-phase `simTime.phase` by `grid.b0 * dt`, the same for all species and
not wrapped to 2π (each species rotates by q/m times this phase).
"""
advance!(t::SimulationTime, grid::Grid) = advance!(t, grid.b0; wrap_phase = false)
