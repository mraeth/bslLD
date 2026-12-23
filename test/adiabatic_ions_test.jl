# Boltzmann ions without a species (`ESChargeForm(adiabatic = (n = n0, T = T))`, es_charge_form.jl): n_i = n0 (1 − φ/T) with
# FullDK electrons. The final quasineutrality solve satisfies Σ q n + n0 − (n0/T) φ + P φ = 0 on the solved space; in a step
# φ^{n+1} of the final solve equals the stage relation (φ^m − (1 − θ) φ^n)/θ (the Boltzmann term imposed at t^{n+1} like P);
# the n̄ preconditioner is the exact inverse for a density uniform in y, z; the Boltzmann term
# moves φ as the analytic single-mode response.

function adi_setup(; N = (16, 8, 4), L = (40.0, 20.0, 300.0), ε = 1e-4, yz = true)
    grid = bslLD.Grid([0.0, 0.0, 0.0, -1.0], [L..., 1.0], [N..., 2], 3, 1.0, 3)
    x, y, z = collect.(grid.xaxes)
    n0 = [1 + 0.2 * cos(2π * xi / L[1]) for xi in x]
    T = [1 + 0.1 * sin(2π * xi / L[1] + 0.4) for xi in x]
    pert = [
        ε * (
            sin(2π * x[i] / L[1] + 0.3) *
            cos(2π * y[j] / L[2]) *
            (yz ? 1 + 0.5cos(2π * z[l] / L[3]) : 1.0) +
            0.5 * cos(4π * x[i] / L[1]) * sin(4π * y[j] / L[2] + 0.1)
        ) for i = 1:N[1], j = 1:N[2], l = 1:N[3]
    ]
    ne = n0 .* (1 .+ pert)
    return grid, n0, T, ne
end

adi_el(grid, ne) =
    bslLD.Species(bslLD.FullDK(grid, ne; T_e = 1.0, Nv = 16); q = -1.0, m = 1 / 3670)
adi_sol(sz) = (
    z3() = bslLD.VectorField([bslLD.ScalarField(zeros(sz)) for _ = 1:3]);
    bslLD.FieldSolution(z3(), z3())
)

@testset "Boltzmann ions (ESChargeForm adiabatic)" begin
    @testset "final quasineutrality solve" begin
        grid, n0, T, ne = adi_setup()
        el = adi_el(grid, ne)
        solver = bslLD.ESChargeForm(;
            adiabatic = (n = n0, T = T),
            rtol = 1e-13,
            precondition_every = 1,
        )
        sol = adi_sol(size(ne))
        bslLD.es_quasineutral_phi!(sol, (el,), grid, solver)
        φ = sol.phi.data
        g = bslLD._es_geometry(grid, φ, solver)
        cp = el.m / grid.b0^2
        nd = bslLD._species_density(el, grid)
        res = -nd .+ n0 .- (n0 ./ T) .* φ .+ cp .* bslLD._es_perp(nd, φ, g)
        ρ = n0 .- nd
        @test maximum(abs, bslLD._es_project(res, g)) / maximum(abs, ρ) < 1e-10
        # dominated by the Boltzmann term: φ ≈ T (n0 − n_e)/n0 up to the tiny electron polarisation (m_e k⊥² ≲ 1e-3)
        @test maximum(abs, φ .- bslLD._es_project(T .* ρ ./ n0, g)) / maximum(abs, φ) < 2e-2
        # without `adiabatic` the solve is the old one (polarisation only): φ much larger, different
        sol0 = adi_sol(size(ne))
        bslLD.es_quasineutral_phi!(
            sol0,
            (el,),
            grid,
            bslLD.ESChargeForm(;
                background = n0 .* ones(size(ne)),
                rtol = 1e-13,
                precondition_every = 1,
            ),
        )
        @test maximum(abs, sol0.phi.data) > 100 * maximum(abs, φ)
    end
    @testset "k⊥ = 0: the Boltzmann ions respond, φ = T (n0 − n_e)/n0" begin
        grid, _, _, ne = adi_setup()
        z = collect(grid.xaxes[3])
        ne .= reshape(1 .+ 1e-3 .* cos.(2π .* z ./ 300), 1, 1, :)
        solver = bslLD.ESChargeForm(; adiabatic = (n = ones(16), T = fill(2.0, 16)))
        φ = bslLD.init_fields((adi_el(grid, ne),), grid, solver).phi.data
        @test φ ≈ 2 .* (1 .- ne) rtol = 1e-6
    end
    @testset "the preconditioner is exact for a density uniform in y, z" begin
        grid, n0, T, _ = adi_setup()
        x, y, z = collect.(grid.xaxes)
        ne0 = n0 .* ones(length(x), length(y), length(z))
        # electrons with a y-uniform density, perturbed charge as a fixed background (the solve is linear in it)
        el = adi_el(grid, ne0)
        bg =
            n0 .* (
                1e-4 .* [
                    sin(2π * x[i] / 40 + 0.3) * cos(2π * y[j] / 20) for
                    i in eachindex(x), j in eachindex(y), l in eachindex(z)
                ]
            )
        solver =
            bslLD.ESChargeForm(; adiabatic = (n = n0, T = T), background = bg, rtol = 1e-9)
        it = Int[]
        sol = adi_sol(size(ne0))
        bslLD.es_quasineutral_phi!(sol, (el,), grid, solver; iters = it)
        @test it == [1]
    end
    @testset "step: φ^{n+1} = the stage relation" begin
        grid, n0, T, ne = adi_setup(; ε = 1e-3)
        dt, κ = 0.05, 0.5
        θ = 1 / 2 + κ * dt
        let
            el = adi_el(grid, ne)
            solver = bslLD.ESChargeForm(;
                adiabatic = (n = n0, T = T),
                rtol = 1e-13,
                precondition_every = 1,
            )
            sol = adi_sol(size(ne))
            bslLD.es_quasineutral_phi!(sol, (el,), grid, solver)
            for n = 1:3
                φn = copy(sol.phi.data)
                φm = bslLD.step_es_charge_form!(
                    (el,),
                    sol,
                    grid,
                    solver,
                    bslLD.SimulationTime(dt, dt; phase = (n - 1) * dt);
                    damping_rate = κ,
                    corrections = 12,
                )
                φrel = (φm .- (1 - θ) .* φn) ./ θ
                @test all(isfinite, sol.phi.data)
                @test maximum(abs, sol.phi.data .- φrel) / maximum(abs, sol.phi.data) < 1e-7
            end
        end
    end
end
