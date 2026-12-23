# Moment predictor of the ES stage solve (ESChargeForm(ion_response = :moments), es_moment_predictor.jl): kick formula,
# streaming series and one step against the trial push (periodic x1, Fourier ions).

# M** after the kick as spatial arrays.
ep_kicked(P, E) =
    (K = bslLD._ep_kicked_packed(P, E); [reshape(K[:, k], P.xs) for k in eachindex(P.mons)])

function ep_ions(; Nx = 8, Ny = 4, Nv = 32, vm = 8.0, L = 20.0, m = 1.0, q = 1.0)
    grid = bslLD.Grid(
        [0.0, 0.0, -vm, -vm, -vm],
        [L, L, vm, vm, vm],
        [Nx, Ny, Nv, Nv, Nv],
        2,
        1.0,
        3,
    )
    x, y, v = collect(grid.xaxes[1]), collect(grid.xaxes[2]), collect(grid.vaxes[1])
    M = exp.(-v .^ 2 ./ 2)
    M ./= sum(M) * grid.delta[3]
    # guiding centre X = x + v_y vth/Ω
    f = [
        exp(0.2 * sin(2π * (x[i] + v[b] * sqrt(m) / q) / L)) * M[a] * M[b] * M[c] for
        i = 1:Nx, j = 1:Ny, a in eachindex(v), b in eachindex(v), c in eachindex(v)
    ]
    sf = bslLD.ScalarField(f)
    sp = bslLD.Species(m, q, bslLD.DistributionGridImpl{2,3,bslLD.Cart,typeof(sf)}(sf))
    φ = [
        0.05 * cos(2π * x[i] / L + 0.3) * cos(2π * y[j] / L + 0.2) +
        0.02 * sin(4π * x[i] / L) for i = 1:Nx, j = 1:Ny
    ]
    return grid, sp, φ
end

@testset "moment predictor (ion_response = :moments)" begin
    @testset "kick moments (1) = moments of the kicked f" begin
        for (m, q) in ((1.0, 1.0), (4.0, 2.0), (2.0, 1.0))
            grid, sp, φ = ep_ions(; m, q)
            g = bslLD._es_geometry(grid)
            dt, phase = 0.5, 0.3
            bslLD.push_free!(sp, grid, dt, bslLD.FirstHalf(); phase)
            E = bslLD.es_field(φ, grid, g)
            P = bslLD._moment_predictor(sp, grid, dt, phase, 3)
            Mk = ep_kicked(P, E)
            bslLD.push_field!(sp, E, grid, dt; phase)
            P2 = bslLD._moment_predictor(sp, grid, dt, phase, 3)
            err = maximum(eachindex(Mk)) do j
                c = maximum(abs, Mk[j] .- P.M[j])          # the change by the kick
                c < 1e-14 ? 0.0 : maximum(abs, P2.M[j] .- Mk[j]) / c
            end
            @test err < 1e-6                                 # spectral v shift at Δv = 0.5: 1.8e-7
        end
    end

    @testset "streaming series against the trial push (without Nyquist modes)" begin
        # Relative response error (n[φ] − n[0]) and free part n[0]; Ω_i = 1, q/m = 1 and 1/2.
        function errs(; dt, order, m = 1.0, q = 1.0)
            grid, sp, φ = ep_ions(; Nx = 16, m, q)
            g = bslLD._es_geometry(grid)
            phase = 0.3
            bslLD.push_free!(sp, grid, dt, bslLD.FirstHalf(); phase)
            saved = bslLD.save_state(sp)
            E, E0 = bslLD.es_field(φ, grid, g), bslLD.es_field(zero(φ), grid, g)
            push(E_, φ_) =
                bslLD._es_trial_rho((sp,), (saved,), φ_, E_, grid, dt, phase) ./ q
            n0 = push(E0, zero(φ))
            Δ = push(E, φ) .- n0
            P = bslLD._moment_predictor(sp, grid, dt, phase, order)
            p0 = bslLD._predict_density(P, E0, g)
            nonyq(a) = (
                â = bslLD.fft(a);
                â[size(a, 1)÷2+1, :] .= 0;
                â[:, size(a, 2)÷2+1] .= 0;
                real(bslLD.ifft(â))
            )
            return (
                maximum(abs, nonyq(bslLD._predict_density(P, E, g) .- p0 .- Δ)) /
                maximum(abs, Δ),
                maximum(abs, nonyq(p0 .- n0)) / maximum(abs, n0 .- sum(n0) / length(n0)),
            )
        end
        r1, r3, r5 = (errs(; dt = 0.5, order) for order in (1, 3, 5))
        @test r1[1] > 10r3[1] && r3[1] > 10r5[1]
        @test r5[1] < 3e-6 && r5[2] < 1e-6
        @test 5 < r3[1] / errs(; dt = 0.25, order = 3)[1] < 40     # ∝ (kτ)⁴: 16
        @test errs(; dt = 0.5, order = 5, m = 4.0, q = 2.0)[1] < 3e-6
        @test errs(; dt = 0.5, order = 5, m = 2.0, q = 1.0)[1] < 3e-6     # q/m not an integer, |q| ≠ √m
    end

    @testset "one step: :moments = :push to the predictor accuracy" begin
        # 8 corrections: the :push corrections converge to 1e-12. Δv = 0.5: at Δv = 0.75 (N_v = 16) the spectral v shift
        # of the kick limits the kick formula to 3e-4.
        μ = 1 / 3670
        stepφ(resp, order = 3) = begin
            grid, ions, _ = ep_ions(; Nx = 16, Ny = 8, Nv = 24, vm = 6.0, L = 40.0)
            x, y = collect(grid.xaxes[1]), collect(grid.xaxes[2])
            ni = bslLD.compute_density(ions.dist, grid).data
            ne =
                ni .* [
                    1 + 1e-3 * cos(2π * y[j] / 40 + 0.3) * sin(4π * x[i] / 40) for
                    i in eachindex(x), j in eachindex(y)
                ]
            el = bslLD.Species(
                bslLD.FullDK(grid, ne; T_e = 1.0, Nv = 4, dealias = bslLD.Padded());
                q = -1.0,
                m = μ,
            )
            z3() = bslLD.VectorField([
                bslLD.ScalarField(zeros(length(x), length(y))) for _ = 1:3
            ])
            sol = bslLD.FieldSolution(z3(), z3())
            solver = bslLD.ESChargeForm(;
                ion_response = resp,
                ion_moment_order = order,
                rtol = 1e-10,
                precondition_every = 1,
            )
            bslLD.es_quasineutral_phi!(sol, (ions, el), grid, solver)
            bslLD.step_es_charge_form!(
                (ions, el),
                sol,
                grid,
                solver,
                bslLD.SimulationTime(0.25, 0.25);
                damping_rate = 1.0,
                corrections = 8,
            )
        end
        φp = stepφ(:push)
        rd(a) = maximum(abs, a .- φp) / maximum(abs, φp)
        @test rd(stepφ(:moments, 3)) < 3e-5          # truncation (kτ)⁴/8: 1.6e-5
        @test rd(stepφ(:moments, 5)) < 1e-7          # 2.3e-8
        @test_throws ArgumentError bslLD.ESChargeForm(; ion_response = :fluid)
    end

    @testset "Jacobian of the prediction (the ion part of the stage operator)" begin
        # against the 4-point central difference of the prediction along δφ at φ (truncation ε⁴, round-off ∝ 1/ε)
        dt, phase, ε = 0.25, 0.3, 0.1
        begin
            grid, sp, φ = ep_ions()
            x, y = collect(grid.xaxes[1]), collect(grid.xaxes[2])
            L = grid.max[2] - grid.min[2]
            δφ = [
                0.03 * sin(π * x[i] / L) * sin(4π * y[j] / L + 0.7) for
                i in eachindex(x), j in eachindex(y)
            ]
            g = bslLD._es_geometry(grid)
            bslLD.push_free!(sp, grid, dt, bslLD.FirstHalf(); phase)
            P = bslLD._moment_predictor(sp, grid, dt, phase, 3)
            pr(a) = bslLD._predict_density(P, bslLD.es_field(φ .+ a .* δφ, grid, g), g)
            fd = (8 .* (pr(ε) .- pr(-ε)) .- (pr(2ε) .- pr(-2ε))) ./ (12ε)
            J = bslLD._predict_density_jacobian(P, bslLD.es_field(φ, grid, g), g)
            res = maximum(abs, J(bslLD.es_field(δφ, grid, g)) .- fd) / maximum(abs, fd)
            @test res < 1e-8                                 # 2.8e-11
        end
    end
end
