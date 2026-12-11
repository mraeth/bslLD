# Trial-push protocol of the steps that correct a prediction (a trial push with a predicted field, its defect
# fed back, the state restored): every species provides
#   save_state(sp) / restore_state!(sp, state)   copy of the state of a trial push and its restoration
#   phase_advance(sp, grid, dt)                  gyro-phase advanced over a step dt (the stage is at ½ of it)
# Only gyrating species advance the phase; the default is zero.

# State saved and restored around the trial push (distribution models; other models define theirs).
save_state(sp::DistSpecies) = copy(sp.dist.data)
restore_state!(sp::DistSpecies, s) = (sp.dist.data .= s; sp)

phase_advance(sp, grid, dt) = zero(dt)
phase_advance(sp::KineticSpecies, grid, dt) = gyro_frequency(sp, grid) * dt

# Gyro-phase at the stage (½) and at the end (1) of a step that starts at `phase`.
_phase_half(sp, grid, dt, phase) = phase + phase_advance(sp, grid, dt) / 2
_phase_end(sp, grid, dt, phase) = phase + phase_advance(sp, grid, dt)
