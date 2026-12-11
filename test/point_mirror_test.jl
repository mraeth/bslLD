# Point-mirror walls along x1 (Kinetic(x_boundary = :point_mirror), point_mirror.jl): the half-box push equals the periodic
# push of the point-extended state on the doubled box; the walled predictor with the point image against the push; the step of
# the half-box ions (PointMirrorKinetic) with FullDK electrons on the doubled box.

# Half box [0, L] (N1 nodes, walls on nodes 1 and N1) and doubled box [0, 2L) (2N1 − 2 nodes), x2 periodic with a node at 0.
function pm_grids(; N1 = 17, Ny = 6, Nv = 12, vm = 5.0, L = 20.0, Ly = 15.0)
    Δ = L / (N1 - 1)
    gh = bslLD.Grid([0.0, 0.0, -vm, -vm, -vm], [L + Δ, Ly, vm, vm, vm], [N1, Ny, Nv, Nv, Nv], 2, 1.0, 3)
    gd = bslLD.Grid([0.0, 0.0, -vm, -vm, -vm], [2L, Ly, vm, vm, vm], [2N1 - 2, Ny, Nv, Nv, Nv], 2, 1.0, 3)
    return gh, gd, L, Ly
end

# A smooth f on the half box with y and v⊥ structure (no point symmetry in the interior), its wall nodes made point-symmetric
# (f(x_w, y, v) = f(x_w, −y, Rv)), and its point extension to the doubled box. `eq = true`: the equilibrium F = n(x + v_y) M(v)
# instead (point-symmetric about both walls), for the steps.
function pm_state(gh, gd, L, Ly; eq = false)
    x, y, v = collect(gh.xaxes[1]), collect(gh.xaxes[2]), collect(gh.vaxes[1])
    N1, Ny, Nv = length(x), length(y), length(v)
    M = exp.(-v .^ 2 ./ 2)
    M ./= sum(M) * gh.delta[3]
    c1 = eq ? 0.0 : 1.0
    f = [exp(0.2 * cos(π * (x[i] + v[b]) / L)) * (1 + c1 * (0.1 * sin(2π * y[j] / Ly + 0.3) * cos(π * x[i] / L + 0.2) +
                                                    0.05 * v[a] * sin(2π * y[j] / Ly) + 0.03 * v[b] * cos(π * x[i] / L))) *
         M[a] * M[b] * M[c] for i in 1:N1, j in 1:Ny, a in 1:Nv, b in 1:Nv, c in 1:Nv]
    jf = [mod(-(j - 1), Ny) + 1 for j in 1:Ny]
    for i in (1, N1)
        w = f[i:i, :, :, :, :]
        f[i:i, :, :, :, :] .= (w .+ w[:, jf, end:-1:1, end:-1:1, :]) ./ 2
    end
    fd = vcat(f, f[N1-1:-1:2, jf, end:-1:1, end:-1:1, :])
    mk(a, g, xb) = (sf = bslLD.ScalarField(copy(a));
                    bslLD.Species(1.0, 1.0, bslLD.Kinetic(bslLD.DistributionGridImpl{2,3,bslLD.Cart,typeof(sf)}(sf); x_boundary = xb)))
    return mk(f, gh, :point_mirror), mk(fd, gd, :periodic)
end
pm_rel(a, b) = maximum(abs, a .- b) / maximum(abs, b)

@testset "point-mirror walls" begin
    @testset "half-box push = periodic Lagrange push of the point-extended state" begin
        gh, gd, L, Ly = pm_grids()
        N1 = length(gh.xaxes[1])
        for (dt, phase) in ((0.3, 0.0), (0.5, 0.7))            # 1 and 2 sub-steps of the x1 sweep
            sh, sd = pm_state(gh, gd, L, Ly)
            for (half, at) in ((bslLD.FirstHalf(), 0.25), (bslLD.SecondHalf(), 0.75))
                bslLD.push_free!(sh, gh, dt, half; phase)
                vmax = maximum(ax -> maximum(abs, ax), gd.vaxes)
                nsub = max(1, ceil(Int, sqrt(2) * vmax * dt * 0.5 / gd.delta[1]))
                t1 = bslLD._kinetic_time(sd, gd, dt, phase, at, 0.5 / nsub)
                for _ in 1:nsub
                    bslLD.advectX!(sd, gd, t1, 1; method = bslLD.Lagrange(8), boundary = bslLD.Periodic())
                end
                bslLD.advectX!(sd, gd, bslLD._kinetic_time(sd, gd, dt, phase, at, 0.5), 2)
                @test pm_rel(sh.dist.data, sd.dist.data[1:N1, :, :, :, :]) < 1e-13
            end
        end
        # without the y flip (x_boundary = :mirror) the halo is a different image: not equal
        gh, gd, L, Ly = pm_grids()
        sh, sd = pm_state(gh, gd, L, Ly)
        sm = bslLD.Species(1.0, 1.0, bslLD.Kinetic(sh.dist; x_boundary = :mirror))
        bslLD.push_free!(sm, gh, 0.3, bslLD.FirstHalf(); phase = 0.0)
        t = bslLD._kinetic_time(sd, gd, 0.3, 0.0, 0.25, 0.5)
        bslLD.advectX!(sd, gd, t, 1; method = bslLD.Lagrange(8), boundary = bslLD.Periodic())
        bslLD.advectX!(sd, gd, t, 2)
        @test pm_rel(sm.dist.data, sd.dist.data[1:N1, :, :, :, :]) > 1e-6
    end
    @testset "walled predictor with the point image against the push" begin
        # as "walls: x1 by the Lagrange sweep of the push" (es_moment_predictor_test.jl), with y structure and the point image
        gh, gd, L, Ly = pm_grids(; N1 = 33, Ny = 4, Nv = 24, vm = 6.0, L = 40.0, Ly = 40.0)
        dt, phase = 0.25, 0.3
        x, y = collect(gh.xaxes[1]), collect(gh.xaxes[2])
        φ = [0.05 * ((sin(π * x[i] / L) + 0.5sin(3π * x[i] / L)) * cos(2π * y[j] / Ly + 0.2) + 0.4sin(2π * x[i] / L))
             for i in eachindex(x), j in eachindex(y)]
        res = map((3, 5)) do order
            sp, _ = pm_state(gh, gd, L, Ly)
            g = bslLD._es_geometry(gh; x_boundary = :dirichlet)
            bslLD.push_free!(sp, gh, dt, bslLD.FirstHalf(); phase)
            saved = bslLD.save_state(sp)
            E, E0 = bslLD.es_field(φ, gh, g), bslLD.es_field(zero(φ), gh, g)
            push(E_, φ_) = bslLD._es_trial_rho((sp,), (saved,), φ_, E_, gh, dt, phase)
            n0 = push(E0, zero(φ))
            Δ = push(E, φ) .- n0
            P = bslLD._moment_predictor(sp, gh, dt, phase, order)
            p0 = bslLD._predict_density(P, E0, g)
            eB = maximum(abs, bslLD._predict_density(P, E, g) .- p0 .- Δ) / maximum(abs, Δ)
            ef = maximum(abs, p0 .- n0) / maximum(abs, n0 .- sum(n0) / length(n0))
            (eB, ef)
        end
        @test res[2][2] < 1e-11                                 # free part, order 5: x1 exact, x2 series (4e-13)
        @test res[1][2] < 1e-4                                  # order 3: the x2 series truncates on the y structure of f
        @test res[1][1] < 1e-5 && res[2][1] < 1e-5              # kicked part (edge corrections, second order in the kick)
    end
    @testset "step: half-box ions (PointMirrorKinetic) with FullDK electrons on the doubled box" begin
        gh, gd, L, Ly = pm_grids(; N1 = 17, Ny = 6, Nv = 12, vm = 5.0, L = 20.0, Ly = 15.0)
        μ, dt = 1 / 3670, 0.05
        function run(resp; nsteps = 4)
            sh, _ = pm_state(gh, gd, L, Ly; eq = true)
            ions = bslLD.Species(1.0, 1.0, bslLD.PointMirrorKinetic(sh, gh, gd; x_push = :lagrange))
            ni = bslLD._species_density(ions, gd, 0.0)
            xd, yd = collect(gd.xaxes[1]), collect(gd.xaxes[2])
            pert = [1 + 1e-6 * (cos(π * xd[i] / L) * cos(2π * yd[j] / Ly) + 0.5 * sin(π * xd[i] / L) * sin(2π * yd[j] / Ly))
                    for i in eachindex(xd), j in eachindex(yd)]                       # point-symmetric
            el = bslLD.Species(bslLD.FullDK(gd, ni .* pert; T_e = 1.0, Nv = 8); q = -1.0, m = μ)
            z3() = bslLD.VectorField([bslLD.ScalarField(zeros(length(xd), length(yd))) for _ in 1:3])
            sol = bslLD.FieldSolution(z3(), z3())
            solver = bslLD.ESChargeForm(; variable_coefficients = true, ion_response = resp, ion_moment_order = 5)
            bslLD.es_quasineutral_phi!(sol, (ions, el), gd, solver)
            for n in 1:nsteps
                bslLD.step_es_charge_form!((ions, el), sol, gd, solver, dt; phase = (n - 1) * dt, damping_rate = 0.5,
                                           corrections = 8)
            end
            φ = copy(sol.phi.data)
            jf = [mod(-(j - 1), length(yd)) + 1 for j in eachindex(yd)]
            ix = [mod(-(i - 1), length(xd)) + 1 for i in eachindex(xd)]
            asym = maximum(abs, φ .- φ[ix, jf]) / maximum(abs, φ .- sum(φ; dims = 2) ./ length(yd))
            (φ, asym, bslLD._species_density(ions, gd, 0.0))
        end
        φp, ap, np = run(:push)
        φm, am, nm = run(:moments)
        @test ap < 1e-6 && am < 1e-6                         # φ stays point-symmetric (electrons kept so by the dynamics)
        @test pm_rel(φm, φp) < 1e-6                          # predictor against the trial push (2e-8 after one step)
        @test all(isfinite, np) && pm_rel(nm, np) < 1e-8
    end
end
