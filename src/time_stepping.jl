# Time stepping. Library steppers (`step_<scheme>!(state, sol, grid, solver, dt; kwargs...)`, built only from the
# public building blocks of the models and solvers) and the helpers they share.
#
# Trial-push protocol of the steps that correct a prediction (a trial push with a predicted field, its defect
# fed back, the state restored): every species provides
#   save_state(sp) / restore_state!(sp, state)   copy of the state of a trial push and its restoration
#   phase_advance(sp, grid, dt)                  reference gyro-phase advanced over a step dt (the stage is at ½ of it)
# Only gyrating species advance the phase; the default is zero.

# State saved and restored around the trial push (distribution models; other models define theirs).
save_state(sp::DistSpecies) = copy(sp.dist.data)
restore_state!(sp::DistSpecies, s) = (sp.dist.data .= s; sp)

phase_advance(sp::Species, grid, dt) = zero(dt)
phase_advance(sp::KineticSpecies, grid, dt) = grid.b0 * dt
_phase_half(sp, grid, dt, phase) = phase + phase_advance(sp, grid, dt) / 2
_phase_end(sp, grid, dt, phase) = phase + phase_advance(sp, grid, dt)

"""
    advance!(simTime, grid)

Advance the time by one step and the reference gyro-phase `simTime.phase` by `grid.b0 * dt`, the same for all species and
not wrapped to 2π (each species rotates by q/m times this phase).
"""
advance!(t::SimulationTime, grid::Grid) = advance!(t, grid.b0; wrap_phase = false)
