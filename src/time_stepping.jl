# Time stepping. Library steppers (`step_<scheme>!(state, sol, grid, solver, dt; kwargs...)`, built only from the
# public building blocks of the models and solvers) and the helpers they share.
#
# Trial-push protocol of the steps that correct a prediction (a trial push with a predicted field, its defect
# fed back, the state restored): every species provides
#   _save(sp) / _restore!(sp, state)           copy of the state of a trial push and its restoration
#   _stage_phase(sp, grid, dt, phase)          gyro-phase of the stage (½ dt) at which the moments of the stage are taken
#   _end_phase(sp, grid, dt, phase)            gyro-phase at the end of the step
# Only gyrating species advance the phase; the default returns it unchanged.

# State saved and restored around the trial push (distribution models; other models define theirs).
_save(sp::DistSpecies) = copy(sp.dist.data)
_restore!(sp::DistSpecies, s) = (sp.dist.data .= s; sp)

_stage_phase(sp, grid, dt, phase) = phase
_end_phase(sp, grid, dt, phase) = phase
_stage_phase(sp::KineticSpecies, grid, dt, phase) = phase + 0.5 * gyro_frequency(sp, grid) * dt
_end_phase(sp::KineticSpecies, grid, dt, phase) = phase + gyro_frequency(sp, grid) * dt
