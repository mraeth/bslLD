# Library time steppers. One place for every stepper of the package; a stepper is
#
#   step_<scheme>!(state, sol, grid, solver, dt; kwargs...)
#
# built only from the public building blocks of the models and solvers (`push_free!`, `push_field!`,
# `moments_at`, `stage_response`, `solve_fields!`, ...), without code specific to one model, and
# documented with its time order. Included after the models and solvers it uses (bslLD.jl).
#
#   step_cold!         Strang-split V–X–solve–X–V step of the linearised cold-ion fluid, rate-form field solve
#   step_charge_form!  X–C–X step in charge form over explicit species (kinetic, cold fluid, linear DK)
#
# The rate-form kinetic steppers (stepMidpoint!, stepLie!, stepStrang!) are still defined in the examples
# and in bin/.

# ── Cold-ion fluid, rate form ────────────────────────────────────────────────

# One full Strang-split step for the Lorentz fluid + EM field solve.
function step_cold!(
    fluid::ColdIonFluid,
    sol::FieldSolution,
    grid::Grid,
    solver::AbstractFieldSolver,
    dt::Real,
)
    # V(dt/2) with E^n
    _advance_u_half!(fluid, sol.E, grid, dt)
    # X(dt/2)
    _advance_n_half!(fluid, grid, dt)

    # Midpoint moments -> field solve
    moments_mid = compute_moments(fluid, grid)
    solve_fields!(sol, moments_mid, grid, solver, dt)

    # X(dt/2)
    _advance_n_half!(fluid, grid, dt)
    # V(dt/2) with E^{n+1}
    _advance_u_half!(fluid, sol.Enew, grid, dt)

    sol.E .= sol.Enew
    return nothing
end

# Overload matching the notebook step!(f_i, sol, grid, simTime, solver) convention.
function step_cold!(
    fluid::ColdIonFluid,
    sol::FieldSolution,
    grid::Grid,
    simTime::SimulationTime,
    solver::AbstractFieldSolver,
)
    step_cold!(fluid, sol, grid, solver, simTime.dt)
end

# ── Charge form ──────────────────────────────────────────────────────────────
"""
    step_charge_form!(species, sol, grid, solver::EMSolverDKPolDensity, dt; phase = 0, damping_rate = 0)

One X–C–X step in charge form for a tuple of species (`Species` with a `Kinetic` or `ColdFluid` model): X(dt/2),
stage field from the moment-implicit solve, one corrector for the non-exact species (trial push
with the predicted field, fixed defect), C with the stage field, X(dt/2), then Faraday.
`phase` is the gyro-phase of the kinetic species at t^n; `damping_rate` κ gives θ = 1/2 + κ dt.
"""
function step_charge_form!(
    species,
    sol::FieldSolution,
    grid::Grid,
    solver::EMSolverDKPolDensity,
    dt::Real;
    phase::Real = 0,
    damping_rate::Real = 0,
)
    θ = 1 / 2 + damping_rate * dt
    foreach(sp -> push_free!(sp, grid, dt, FirstHalf(); phase, B = sol.B), species)
    saved = map(_save, species)
    P = _polarisation_coefficient(species, solver)
    responses = [stage_response(sp, grid, dt, θ; phase, B = sol.B) for sp in species]
    solve_fields_moment_implicit!(sol, responses, grid, solver, dt; P, theta = θ)

    if !all(exact_response, species)
        Ep = VectorField([copy(sol.Enew[d].data) for d = 1:3])
        Bp = apply_faraday!(VectorField([copy(sol.B[d].data) for d = 1:3]), Ep, grid, dt)
        for (i, sp) in enumerate(species)
            exact_response(sp) && continue
            Ja = moments_at(sp, grid, _stage_phase(sp, grid, dt, phase))[2]
            push_field!(sp, Ep, grid, dt; phase)
            Jb = moments_at(sp, grid, _stage_phase(sp, grid, dt, phase))[2]
            push_free!(sp, grid, dt, SecondHalf(); phase, B = Bp)
            ρ1, J1 = moments_at(sp, grid, _end_phase(sp, grid, dt, phase))
            responses[i] = _with_defect(responses[i], is_drift(sp), Ja, Jb, ρ1, J1, Ep, grid, θ)
            _restore!(sp, saved[i])
        end
        solve_fields_moment_implicit!(sol, responses, grid, solver, dt; P, theta = θ)
    end

    foreach(sp -> push_field!(sp, sol.Enew, grid, dt; phase), species)
    apply_faraday!(sol.B, sol.Enew, grid, dt)
    foreach(sp -> push_free!(sp, grid, dt, SecondHalf(); phase, B = sol.B), species)
    sol.E .= sol.Enew
    return nothing
end
