# Charge-form Darwin field solve (EMSolverDKPolDensity) over explicit species, and its X–C–X step.
#
# A species is a charge q and mass m plus an equation-of-motion model (species.jl): kinetic
# (`Kinetic`), or a cold fluid with Lorentz or drift closure (`ColdFluid`, cold_plasma.jl). Every
# model provides
#   push_free!(sp, grid, dt, half; phase, B) field-free half step, half = FirstHalf() before /
#                                            SecondHalf() after C; B = B^n (first) or B^{n+1}
#                                            (second), used by DK models
#   push_field!(sp, E, grid, dt; phase)      kick by the stage field over dt (C)
#   moments_at(sp, grid, phase)              (charge density q n, field-indexed current J)
#   stage_response(sp, grid, dt, θ; phase, B) per Fourier mode, the affine map of the stage field
#                                            E^m to J^θ, ρ^{n+1} and J⊥^{n+1} (see below)
# The field solve sums the species responses. Exact responses (`exact_response(sp)`: drift fluid,
# Fourier-streamed LinearDK) need no corrector; the others (Lorentz fluid, kinetic) get one
# kinetic corrector with a fixed defect.
#
# The response class of a model selects its coupling to the field solve:
#   Magnetised   ⊥ current responds through (q²n/m) E (kinetic, Lorentz fluid)
#   Drift        E×B current; carries the polarisation density (drift fluid). A drift species
#                provides drift_density_hat(sp, sw) and set_drift_density!(sp, N̂, sw).

abstract type ResponseClass end
struct Magnetised <: ResponseClass end
struct Drift <: ResponseClass end
response_class(::Kinetic) = Magnetised()
response_class(::ColdFluid{LorentzFluid}) = Magnetised()
response_class(::ColdFluid{DriftFluid}) = Drift()
response_class(sp::Species) = response_class(getfield(sp, :model))
is_drift(sp) = response_class(sp) isa Drift

# Whether the stage response reproduces the push exactly (no corrector needed).
exact_response(::Kinetic) = false
exact_response(::ColdFluid{LorentzFluid}) = false
exact_response(::ColdFluid{DriftFluid}) = true
exact_response(sp::Species) = exact_response(getfield(sp, :model))

# The single drift species of a tuple of species, or `nothing`.
function drift_species(species)
    drifts = filter(is_drift, collect(species))
    length(drifts) <= 1 || throw(ArgumentError("the polarisation density needs a single drift species"))
    return isempty(drifts) ? nothing : only(drifts)
end

# P = w m_d / q_d of the drift species d; 0 without one.
function _polarisation_coefficient(species, solver::EMSolverDKPolDensity)
    d = drift_species(species)
    return d === nothing ? 0.0 : solver.w * d.m / d.q
end

drift_density_hat(sp::FluidSpecies{DriftFluid}, sw) = _fft_c(sp.delta_n.data, sw)
set_drift_density!(sp::FluidSpecies{DriftFluid}, N, sw) = (ifft_spatial!(sp.delta_n.data, N, sw); sp)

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

# State saved and restored around the trial push (distribution models; the fluids define theirs).
_save(sp::DistSpecies) = copy(sp.dist.data)
_restore!(sp::DistSpecies, s) = (sp.dist.data .= s; sp)

# Phase of the stage (½) and of the end of the step (1) for the moments: only the gyrating kinetic
# species advance it, the others (fluids, DK) ignore the gyro-phase.
_stage_phase(sp, grid, dt, phase) = phase
_end_phase(sp, grid, dt, phase) = phase
_stage_phase(sp::KineticSpecies, grid, dt, phase) = phase + 0.5 * gyro_frequency(sp, grid) * dt
_end_phase(sp::KineticSpecies, grid, dt, phase) = phase + gyro_frequency(sp, grid) * dt

# ── Stage responses ───────────────────────────────────────────────────────────
# Frame (a, b, ∥), right-handed with ∥ = Bdir. An affine response is (c0, ca, cb, c∥): arrays of
# Fourier coefficients with value c0 + ca e_a + cb e_b + c∥ e_∥ for the stage field e. A response
# holds J (stage current, 3 components), rho (charge density at t^{n+1}) and Jp (⊥ current at t^{n+1},
# a and b; zero for the drift species, whose ⊥ current is the E×B current).

function _cf_frame(grid::Grid)
    pz = grid.Bdir
    d1, d2 = [d for d = 1:3 if d != pz]
    return d2 % 3 + 1 == pz ? (d1, d2, pz) : (d2, d1, pz)
end

function _cf_kviews(arr, grid)
    a, b, pz = _cf_frame(grid)
    sw = spectral_workspace(arr, grid)
    kv(d) = _make_kview_or_zero(sw, d, spatial_ndims(grid), ndims(arr), arr)
    return sw, kv(a), kv(b), kv(pz)
end

_affine(c0) = (c0, zero(c0), zero(c0), zero(c0))
_affine_at(A, Ea, Eb, Ez) = @. A[1] + A[2] * Ea + A[3] * Eb + A[4] * Ez
_affine_add(A, B) = map(.+, A, B)

# Lorentz fluid and kinetic species: J^θ = J^a + θ dt α E (α = (q²/m) n0 on the directions that
# have a velocity), ρ^{n+1} = ρ^a − (dt/2) ∇·(J^a + dt α E), J⊥^{n+1} = J⊥^a + dt α E⊥. The model
# ignores the gyration of the second X(dt/2); the corrector supplies it.
function _magnetised_response(ρ, J, α, grid, dt, θ)
    a, b, pz = _cf_frame(grid)
    sw, ka, kb, kz = _cf_kviews(ρ, grid)
    F(x) = _fft_c(x, sw)
    Jh = (F(J[a]), F(J[b]), F(J[pz]))
    Z = zero(Jh[1])
    unit(i, c) = ntuple(j -> j == i ? fill!(similar(Z), c) : Z, 3)
    Jθ = ntuple(i -> (Jh[i], unit(i, θ * dt * α[i])...), 3)
    Jend = ntuple(i -> (Jh[i], unit(i, dt * α[i])...), 3)
    ρh = F(ρ)
    rho = (@.(ρh - dt / 2 * im * (ka * Jh[1] + kb * Jh[2] + kz * Jh[3])),
           @.(-dt^2 / 2 * im * ka * α[1] + 0 * Z), @.(-dt^2 / 2 * im * kb * α[2] + 0 * Z),
           @.(-dt^2 / 2 * im * kz * α[3] + 0 * Z))
    return (J = Jθ, rho = rho, Jp = (Jend[1], Jend[2]))
end

function stage_response(fluid::FluidSpecies{LorentzFluid}, grid::Grid, dt, θ; phase = 0, B = nothing)
    ρ, J = moments_at(fluid, grid, phase)
    α = ntuple(_ -> fluid.q^2 / fluid.m, 3)
    return _magnetised_response(ρ, J, α, grid, dt, θ)
end

function stage_response(sp::KineticSpecies, grid::Grid, dt, θ; phase = 0, B = nothing)
    ρ, J = moments_at(sp, grid, _stage_phase(sp, grid, dt, phase))
    n0 = sum(ρ) / length(ρ) / sp.q
    a, b, pz = _cf_frame(grid)
    nv = length(grid.vaxes)
    α = ntuple(i -> (a, b, pz)[i] <= nv ? sp.q^2 / sp.m * n0 : zero(n0), 3)
    return _magnetised_response(ρ, J, α, grid, dt, θ)
end

# Drift species, shared by the drift fluid and `LinearDK`: stage current
# J^θ = q (E × b̂)/b0 + q (U + θ dt (q/m) E∥) b̂ (U = parallel flow), as affine coefficients, and the
# E×B compression of the density, −q dt b̂·∇×E / b0, as the (a, b) coefficients of ρ^{n+1}.
function _drift_current(q, m, b0, θ, dt, U, Z)
    c(x) = fill!(similar(Z), x)
    return ((Z, Z, c(q / b0), Z), (Z, c(-q / b0), Z, Z), (q .* U, Z, Z, c(θ * dt * q^2 / m)))
end
_drift_exb_density(q, b0, dt, ka, kb, Z) =
    (@.(q * dt / b0 * im * kb + 0 * Z), @.(-q * dt / b0 * im * ka + 0 * Z))

# Drift fluid (exact): J^θ = q (E × b̂)/b0 + q (u∥ + θ dt (q/m) E∥) b̂,
# ρ^{n+1} = q [δN^a − dt b̂·∇×E / b0 − (dt/2) ∂∥(u∥ + dt (q/m) E∥)].
function stage_response(fluid::FluidSpecies{DriftFluid}, grid::Grid, dt, θ; phase = 0, B = nothing)
    a, b, pz = _cf_frame(grid)
    q, m, b0 = fluid.q, fluid.m, grid.b0
    sw, ka, kb, kz = _cf_kviews(fluid.delta_n.data, grid)
    F(x) = _fft_c(x, sw)
    N, U = F(fluid.delta_n.data), F(fluid.u[pz].data)
    Z = zero(N)
    J = _drift_current(q, m, b0, θ, dt, U, Z)
    rho = (@.(q * (N - dt / 2 * im * kz * U)), _drift_exb_density(q, b0, dt, ka, kb, Z)...,
           @.(-dt^2 / 2 * q^2 / m * im * kz + 0 * Z))
    return (J = J, rho = rho, Jp = (_affine(Z), _affine(Z)))
end

# Defect of a non-exact response: the actual moments after a trial push with the field Ep
# (Ja, Jb: stage current before and after the kick; ρ1, J1 at the end of the step) minus the
# model at Ep. Added to the constant parts. A drift species' moments carry only J∥: its E×B
# current is exact in the model, so only J∥ and ρ are corrected.
function _with_defect(r, drift::Bool, Ja, Jb, ρ1, J1, Ep, grid, θ)
    a, b, pz = _cf_frame(grid)
    sw, _, _, _ = _cf_kviews(ρ1, grid)
    F(x) = _fft_c(x, sw)
    E = (F(Ep[a].data), F(Ep[b].data), F(Ep[pz].data))
    fix(A, actual) = (A[1] .+ (F(actual) .- _affine_at(A, E...)), A[2], A[3], A[4])
    idx = (a, b, pz)
    fixed = drift ? (3,) : (1, 2, 3)
    J = ntuple(i -> i in fixed ? fix(r.J[i], Ja[idx[i]] .+ θ .* (Jb[idx[i]] .- Ja[idx[i]])) : r.J[i], 3)
    Jp = drift ? r.Jp : ntuple(i -> fix(r.Jp[i], J1[idx[i]]), 2)
    return (J = J, rho = fix(r.rho, ρ1), Jp = Jp)
end

# ── Field solve ──────────────────────────────────────────────────────────────

# Residual of one Fourier mode for the stage field e: transverse Ampère at the stage
# (c i k × B^θ = J^θ, B^θ = B^n − θ dt i k × e) and, along k̂, quasineutrality at t^{n+1},
# ρ^{n+1} + P [c k² B∥^{n+1} − i (k_a Jp_b − k_b Jp_a)] = 0 with P = w m_d / q_d (k ≠ 0);
# the mean of Ampère's law, J^θ = 0 (k = 0).
@inline function _cf_residual(e, k, p, B, A)
    ea, eb, ez = e
    ka, kb, kz = k
    c, P, dt, θ = p
    at(i) = A[4i-3] + A[4i-2] * ea + A[4i-1] * eb + A[4i] * ez
    Ja, Jb, Jz, ρ1, Pa, Pb = at(1), at(2), at(3), at(4), at(5), at(6)
    k2 = ka^2 + kb^2 + kz^2
    iszero(k2) && return (-Ja, -Jb, -Jz)
    ca, cb, cz = im * (kb * ez - kz * eb), im * (kz * ea - ka * ez), im * (ka * eb - kb * ea)
    Ba, Bb, Bz = B[1] - θ * dt * ca, B[2] - θ * dt * cb, B[3] - θ * dt * cz
    Ra = c * im * (kb * Bz - kz * Bb) - Ja
    Rb = c * im * (kz * Ba - ka * Bz) - Jb
    Rz = c * im * (ka * Bb - kb * Ba) - Jz
    L = (ka * Ra + kb * Rb + kz * Rz) / k2
    Q = (ρ1 + P * (c * k2 * (B[3] - dt * cz) - im * (ka * Pb - kb * Pa))) / (dt * sqrt(k2))
    return (Ra - ka * (L - Q), Rb - kb * (L - Q), Rz - kz * (L - Q))
end

_det3(u, v, w) =
    u[1] * (v[2] * w[3] - v[3] * w[2]) + u[2] * (v[3] * w[1] - v[1] * w[3]) +
    u[3] * (v[1] * w[2] - v[2] * w[1])

# Stage field of one mode: the residual is affine in e; its columns give a 3×3 system (Cramer).
function _cf_solve(ka, kb, kz, p, Ba, Bb, Bz, A...)
    k, B = (ka, kb, kz), (Ba, Bb, Bz)
    z, o = zero(complex(ka)), one(complex(ka))
    r = _cf_residual((z, z, z), k, p, B, A)
    m1 = _cf_residual((o, z, z), k, p, B, A) .- r
    m2 = _cf_residual((z, o, z), k, p, B, A) .- r
    m3 = _cf_residual((z, z, o), k, p, B, A) .- r
    d = _det3(m1, m2, m3)
    return (_det3(.-r, m2, m3) / d, _det3(m1, .-r, m3) / d, _det3(m1, m2, .-r) / d)
end

"""
    solve_fields_moment_implicit!(sol, responses, grid, solver::EMSolverDKPolDensity, dt;
                                  P = 0, theta = 0.5, B_n = sol.B)

Stage field E^m of an X–C–X step in charge form, any grid geometry, from the species
`responses` (`stage_response`, summed). Per Fourier mode it solves transverse Ampère at the
stage t^n + θ dt, (2/β_i) ∇×B^θ = J^θ transverse with B^θ = B^n − θ dt ∇×E^m, and
quasineutrality at t^{n+1} with the polarisation density of the drift species d,
Σ q n = P [(2/β_i) ΔB_∥ + b̂·∇×J⊥] (J⊥ of the other species), B^{n+1} = B^n − dt ∇×E^m,
with P = w m_d / q_d of the drift species (the default 0 means none).
The k = 0 mode imposes J^θ = 0. θ = 1/2 + κ dt keeps second order and damps the undamped
parallel-Ampère defect mode of θ = 1/2. Writes E^m to `sol.Enew`; `sol.B` is not modified.
"""
function solve_fields_moment_implicit!(
    sol::FieldSolution,
    responses,
    grid::Grid,
    solver::EMSolverDKPolDensity,
    dt::Real;
    P::Real = 0,
    theta::Real = 0.5,
    B_n::VectorField = sol.B,
)
    1 / 2 <= theta <= 1 || throw(ArgumentError("theta must lie in [1/2, 1], got $theta"))
    a, b, pz = _cf_frame(grid)
    arr = sol.B[1].data
    DT = eltype(arr)
    sw, ka, kb, kz = _cf_kviews(arr, grid)
    Bh = (_fft_c(B_n[a].data, sw), _fft_c(B_n[b].data, sw), _fft_c(B_n[pz].data, sw))
    total = reduce((x, y) -> map(_affine_add, x, y),
                   [(r.J..., r.rho, r.Jp...) for r in responses])
    p = (DT(2 / solver.beta_i), DT(P), DT(dt), DT(theta))
    Eh = _cf_solve.(ka, kb, kz, Ref(p), Bh..., Iterators.flatten(total)...)
    for (d, j) in ((a, 1), (b, 2), (pz, 3))
        ifft_spatial!(sol.Enew[d].data, getindex.(Eh, j), sw)
    end
    return sol
end

# ── Quasineutral start and diagnostics ───────────────────────────────────────

# Fourier quasineutrality residual ρ + P [c k² B∥ − i (k_a J_b − k_b J_a)] of the current state,
# without the drift species' own charge density, which is returned separately (q_d, δN̂_d).
function _qn_parts(species, B, grid, solver, phase)
    a, b, pz = _cf_frame(grid)
    sw, ka, kb, kz = _cf_kviews(B[1].data, grid)
    F(x) = _fft_c(x, sw)
    c = 2 / solver.beta_i
    ρ, Ja, Jb = zero(F(B[1].data)), zero(F(B[1].data)), zero(F(B[1].data))
    drift = drift_species(species)
    for sp in species
        sp === drift && continue
        ρs, Js = moments_at(sp, grid, phase)
        ρ .+= F(ρs); Ja .+= F(Js[a]); Jb .+= F(Js[b])
    end
    P = _polarisation_coefficient(species, solver)
    k2 = @. ka^2 + kb^2 + kz^2
    r = @. ρ + P * (c * k2 * $F(B[pz].data) - im * (ka * Jb - kb * Ja))
    return r, k2, drift, sw
end

"""
    quasineutral_drift!(species, B, grid, solver::EMSolverDKPolDensity; phase = 0)

Set δn of the drift species from quasineutrality with the other species and `B`; k = 0 is kept.
"""
function quasineutral_drift!(species, B::VectorField, grid::Grid, solver::EMSolverDKPolDensity; phase = 0)
    r, k2, drift, sw = _qn_parts(species, B, grid, solver, phase)
    drift === nothing && throw(ArgumentError("no drift species"))
    N = drift_density_hat(drift, sw)
    @. N = ifelse(iszero(k2), N, -r / drift.q)
    set_drift_density!(drift, N, sw)
    return species
end

"""
    quasineutrality_residual(species, B, grid, solver::EMSolverDKPolDensity; phase = 0)

max over x of |Σ q n − (w m_d / q_d)[(2/β_i) ΔB_∥ + b̂·∇×J⊥]| without the k = 0 mode.
"""
function quasineutrality_residual(species, B::VectorField, grid::Grid, solver::EMSolverDKPolDensity; phase = 0)
    r, k2, drift, sw = _qn_parts(species, B, grid, solver, phase)
    drift === nothing || (r .+= drift.q .* drift_density_hat(drift, sw))
    @. r = ifelse(iszero(k2), zero(r), r)
    out = similar(B[1].data)
    ifft_spatial!(out, r, sw)
    return maximum(abs, out)
end

# ── Energy ───────────────────────────────────────────────────────────────────
# Energy of a species at t^n (`B` = δB^n, used by `LinearDK`). Kinetic: ½ ∫ v² f (velocities in
# units of 1/√m, so ½ m v_phys² = ½ v²), including the thermal energy. Fluids, linearised around
# n0 = 1: ½ m |δu|², the drift fluid only ½ m δu∥² (its E×B energy is the polarisation term).

_cell_volume(grid::Grid) = prod(grid.delta[1:length(grid.xaxes)])

function species_energy(sp::KineticSpecies, grid::Grid, B)
    nx, nv = length(grid.xaxes), length(grid.vaxes)
    shape(d) = ntuple(i -> i == nx + d ? length(grid.vaxes[d]) : 1, nx + nv)
    v2 = sum(reshape(collect(grid.vaxes[d]) .^ 2, shape(d)) for d = 1:nv)
    return prod(grid.delta) * sum(sp.dist.data .* v2) / 2
end

species_energy(sp::FluidSpecies{LorentzFluid}, grid::Grid, B) =
    _cell_volume(grid) * sp.m / 2 * sum(sum(abs2, sp.u[d].data) for d = 1:3)
species_energy(sp::FluidSpecies{DriftFluid}, grid::Grid, B) =
    _cell_volume(grid) * sp.m / 2 * sum(abs2, sp.u[grid.Bdir].data)

"""
    charge_form_energy(species, sol, grid, solver::EMSolverDKPolDensity; phase = 0)

Energy of the linear charge-form model at t^n, a named tuple `(magnetic, species, polarisation,
total)`: magnetic (1/β_i) ∫|δB|², per species `species_energy(sp, grid, B)`, and the E×B energy of
the drift species d from the state, (b0²/2 w m_d) ∫|∇⊥⁻¹ σ|² with the polarisation charge
σ = −Σ_s q_s n_s. Conserved to O(dt²) for k ⊥ b̂ (k∥ = 0). For oblique k it is not an invariant:
the density form keeps only the divergence of the polarisation current, whose longitudinal
remainder also works on E∥, which leaves a defect independent of dt (~10⁻³ relative).
"""
function charge_form_energy(species, sol::FieldSolution, grid::Grid, solver::EMSolverDKPolDensity; phase = 0)
    a, b, _ = _cf_frame(grid)
    sw, ka, kb, _ = _cf_kviews(sol.B[1].data, grid)
    dV = _cell_volume(grid)
    magnetic = dV / solver.beta_i * sum(sum(abs2, sol.B[d].data) for d = 1:3)
    Ws = map(sp -> species_energy(sp, grid, sol.B), species)
    drift = drift_species(species)
    polarisation = if drift === nothing
        zero(magnetic)
    else
        σ = -_fft_c(sum(sp -> moments_at(sp, grid, phase)[1], species), sw)
        kp2 = @. ka^2 + kb^2
        dV / length(σ) * grid.b0^2 / (2 * solver.w * drift.m) *
            sum(@. ifelse(iszero(kp2), zero(kp2), abs2(σ) / kp2))
    end
    return (magnetic = magnetic, species = Ws, polarisation = polarisation,
            total = magnetic + sum(Ws) + polarisation)
end

# ── X–C–X step ───────────────────────────────────────────────────────────────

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
