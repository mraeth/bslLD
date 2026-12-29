include("fixtures.jl")
# Electrostatic charge form with an x1 profile (step_es_charge_form!) and the full-f DK species (FullDK).
using LinearAlgebra: Diagonal, eigvals, norm, nullspace, pinv, qr

function es_setup(;
    Nx = 16,
    Ny = 4,
    Nv = 8,
    ε = 1e-8,
    Lx = 100.0,
    Ly = 100.0,
    a = 0.05Lx / 2π,
    μ = 1 / 3670,
)
    vm = 5.0
    grid = bslLD.Grid(
        [0.0, 0.0, -vm, -vm, -vm],
        [Lx, Ly, vm, vm, vm],
        [Nx, Ny, Nv, Nv, Nv],
        2,
        1.0,
        3,
    )
    x, y, v = collect(grid.xaxes[1]), collect(grid.xaxes[2]), collect(grid.vaxes[1])
    M = exp.(-v .^ 2 ./ 2)
    M ./= sum(M) * grid.delta[3]
    N(X) = exp(a * sin(2π * X / Lx))
    f = [
        N(x[i] + v[b]) * M[a_] * M[b] * M[c] for i in eachindex(x),
        j in eachindex(y),
        a_ in eachindex(v),
        b in eachindex(v),
        c in eachindex(v)
    ]
    sf = bslLD.ScalarField(f)
    ions =
        bslLD.Species(1.0, 1.0, bslLD.DistributionGridImpl{2,3,bslLD.Cart,typeof(sf)}(sf))
    ni = bslLD.compute_density(ions.dist, grid).data
    el = bslLD.Species(
        bslLD.FullDK(grid, ni .* (1 .+ ε .* cos.(2π .* y' ./ Ly)); T_e = 1.0, Nv = 8);
        q = -1.0,
        m = μ,
    )
    z3() = bslLD.VectorField([bslLD.ScalarField(zeros(Nx, Ny)) for _ = 1:3])
    return (ions, el), grid, bslLD.FieldSolution(z3(), z3())
end

# ∇⊥·(n ∇⊥) at one k2 as an x1 matrix.
es_perp_matrix(D, n, k2) = D * Diagonal(n) * D - k2^2 * Diagonal(n)
# φ ↦ n'(x1) φ without aliasing, as the padded push: the convolution of the modes |k| < N/2.
function es_padded_product(D, n)
    N = length(n)
    m = [i < N ÷ 2 ? i : i - N for i = 0:(N-1)]
    F = [cis(-2π * k * j / N) for k in m, j = 0:(N-1)]
    n̂ = Dict(zip(m, F * (D * n) ./ N))
    kept(k) = abs(k) < N ÷ 2
    return F' *
           [kept(a) && kept(b) && kept(a - b) ? n̂[a-b] : 0.0im for a in m, b in m] *
           F ./ N
end

# Electrons alone (2D, k_z = 0) with the density n0(x) (1 + pert(x, y)) on the fixed background n0: (n0, electrons, grid).
function es_electrons(pert; Nx = 16, Ny = 8, L = 100.0, kw...)
    grid = bslLD.Grid([0.0, 0.0, -1.0], [L, L, 1.0], [Nx, Ny, 2], 2, 1.0, 3)
    x, y = collect.(grid.xaxes)
    n0 = [exp(0.05L / 2π * sin(2π * a / L)) for a in x, _ in y]
    model = bslLD.FullDK(grid, n0 .* (1 .+ pert.(x, y')); T_e = 1.0, Nv = 4, kw...)
    return n0, bslLD.Species(model; q = -1.0, m = 1 / 3670), grid
end

@testset "ES charge form with a profile" begin
    @testset "electrons on a fixed background: θ = 1/2 step map is neutral" begin
        # Step map on φ̂(x, k_y,min) from unit density perturbations; with the x-Nyquist mode projected out by
        # a Galerkin restriction its eigenvalues are g = (1 − iωΔt/2)/(1 + iωΔt/2), |g| = 1 (was up to 1.46).
        Nx, L, dt = 16, 100.0, 0.5
        n0, _, grid = es_electrons((x, y) -> 0.0; Ny = 4)
        solver = bslLD.ESChargeForm(; background = n0, rtol = 1e-13)
        g = bslLD._es_geometry(grid)
        cols = map(1:Nx) do i
            xi = grid.xaxes[1][i]
            _, el, _ = es_electrons(
                (x, y) -> 1e-6 * (x == xi) * cos(2π * y / L) / n0[i, 1];
                Ny = 4,
            )
            sol = bslLD.init_fields((el,), grid, solver)
            φ0 = bslLD._es_fft(sol.phi.data, g)[:, 2]
            simTime = bslLD.SimulationTime(dt, dt)
            bslLD.step_es_charge_form!((el,), sol, grid, solver, simTime; corrections = 4)
            (φ0, bslLD._es_fft(sol.phi.data, g)[:, 2])
        end
        L0, L1 = reduce(hcat, first.(cols)), reduce(hcat, last.(cols))
        ev = eigvals(L1 * pinv(L0; rtol = 1e-8))
        @test maximum(abs, ev) <= 1 + 1e-8
        # the frequencies: P ∂t φ̂ = −G φ̂ with G the E×B response, on the complement of the zigzag
        P = es_perp_matrix(g.D, n0[:, 1], 2π / L) ./ 3670
        G = -im * (2π / L) * es_padded_product(g.D, n0[:, 1])
        Z = nullspace([(-1.0)^i for _ = 1:1, i = 1:Nx])
        ω = eigvals(Z' * G * Z, Z' * P * Z) ./ im
        pred = (1 .- im .* ω .* dt ./ 2) ./ (1 .+ im .* ω .* dt ./ 2)
        @test maximum(w -> minimum(abs, ev .- w), pred) < 1e-8
        @test count(>(1e-3), abs.(ev)) == Nx - 1          # one zero: the projected x-Nyquist mode
    end

    @testset "init_fields = quasineutral φ on zero fields, B = b0 b̂" begin
        sp, grid, sol = es_setup()
        solver = bslLD.ESChargeForm(; precondition_every = 1)
        bslLD.es_quasineutral_phi!(sol, sp, grid, solver)
        s = bslLD.init_fields(sp, grid, solver)
        @test maximum(abs, s.phi.data) > 0
        @test s.phi.data == sol.phi.data && all(s.E[d].data == sol.E[d].data for d = 1:3)
        @test all(==(grid.b0), s.B[3].data) && all(iszero, s.B[1].data)
        em = bslLD.init_fields(sp, grid, bslLD.EMSolverDKNoPol(1.0, 1 / 3670); E = sol.E)
        @test em.E === sol.E && all(==(grid.b0), em.B[3].data)
    end

    @testset "merge_free: same run, f at t^{n+1} after an unmerged and after the last step" begin
        function run(merge; dts = (0.05, 0.05), nmax = 4)
            sp, grid, _ = es_setup()
            solver = bslLD.ESChargeForm(; rtol = 1e-12, precondition_every = 1)
            sol = bslLD.init_fields(sp, grid, solver)
            simTime = bslLD.SimulationTime(dts[1], 0.2)
            fs, pending = [], Bool[]
            while bslLD.continue_advection(simTime) && simTime.step < nmax
                simTime.dt = dts[min(simTime.step + 1, 2)]
                bslLD.step_es_charge_form!(
                    sp,
                    sol,
                    grid,
                    solver,
                    simTime;
                    damping_rate = 1.0,
                    merge_free = merge(simTime.step + 1),
                )
                bslLD.advance!(simTime, grid)
                push!(fs, Array(sp[1].data))
                push!(pending, haskey(solver.cache, :ahead))
            end
            return fs, pending, Array(sol.phi.data)
        end
        rd(a, b) = maximum(abs, a .- b) / maximum(abs, b)
        f0, p0, φ0 = run(_ -> false)
        f1, p1, φ1 = run(!=(2))                                    # step 2 is an output step, step 4 the last
        @test p0 == falses(4) && p1 == [true, false, true, false]
        @test rd(f1[2], f0[2]) < 1e-12 && rd(f1[4], f0[4]) < 1e-12
        @test rd(f1[1], f0[1]) > 1e-6                              # merged: f is ahead
        @test rd(φ1, φ0) < 5e-6      # round-off of the density (1e-14) times 1/(c_p k²) ≈ 1.5e5
        # dt changes after a merged step: the advance is undone
        g0, _, _ = run(_ -> false; dts = (0.05, 0.03), nmax = 2)
        g1, q1, _ = run(==(1); dts = (0.05, 0.03), nmax = 2)
        @test q1 == [true, false] && rd(g1[2], g0[2]) < 1e-10
    end

    @testset "merge_free: only species streamed by Fourier; init_fields resets a solver" begin
        function run(method, merge; solver = bslLD.ESChargeForm(; rtol = 1e-10), nmax = 2)
            sp, grid, _ = es_setup()
            ions = bslLD.Species(bslLD.Kinetic(sp[1].dist; method); q = 1.0, m = 1.0)
            species = (ions, sp[2])
            sol, t =
                bslLD.init_fields(species, grid, solver), bslLD.SimulationTime(0.05, 0.1)
            for _ = 1:nmax
                bslLD.step_es_charge_form!(
                    species,
                    sol,
                    grid,
                    solver,
                    t;
                    merge_free = merge,
                )
                bslLD.advance!(t, grid)
            end
            return copy(ions.data)
        end
        for method in (bslLD.Lagrange(4), bslLD.Fourier(; chunks = 2))
            @test run(method, true) ≈ run(method, false) rtol = 1e-10
        end
        solver = bslLD.ESChargeForm(; rtol = 1e-10)
        run(bslLD.Fourier(), true; solver, nmax = 1)                # stopped with f ahead
        @test haskey(solver.cache, :ahead)
        @test run(bslLD.Fourier(), true; solver) ≈ run(bslLD.Fourier(), true) rtol = 1e-10
    end

    @testset "GMRES that does not converge warns" begin
        sp, grid, sol = es_setup()
        g = bslLD._es_geometry(grid)
        b = [sin(i + 2.3j) for i in axes(sol.phi.data, 1), j in axes(sol.phi.data, 2)]
        W = bslLD._es_inverses(
            bslLD._es_operators(sp, grid, bslLD.ESChargeForm(), g, 0).P,
            g,
        )
        M(φ) = bslLD._es_perp(1 .+ 0.9 .* b, φ, g)
        @test_logs (:warn, r"not converged") bslLD._es_krylov(
            M,
            b,
            W,
            g;
            rtol = 1e-12,
            maxiter = 2,
        )
    end

    @testset "electron operator A = the linear response of the trial push, k∥ v_t Δt/2 = 0.6" begin
        dt, L = 1.0, (100.0, 100.0, 300.0)
        grid = bslLD.Grid([0.0, 0.0, 0.0, -1.0], [L..., 1.0], [16, 8, 4, 2], 3, 1.0, 3)
        x, y, z = [2π .* a ./ l for (a, l) in zip(grid.xaxes, L)]
        n = [exp(0.8sin(a)) for a in x, _ in y, _ in z]
        el =
            bslLD.Species(bslLD.FullDK(grid, n; T_e = 1.0, Nv = 32); q = -1.0, m = 1 / 3670)
        φ = [1e-7 * sin(a + 0.3) * cos(b + c) for a in x, b in y, c in z]
        g, saved = bslLD._es_geometry(grid), (bslLD.save_state(el),)
        ρ(φ) = bslLD._es_trial_rho(
            (el,),
            (nothing,),
            saved,
            φ,
            bslLD.es_field(φ, grid, g),
            grid,
            bslLD.SimulationTime(dt, dt),
        )
        A, _ = bslLD._es_full_operators((el,), grid, bslLD.ESChargeForm(), g, dt)
        Δ = (ρ(φ) .- ρ(-φ)) ./ 2
        @test maximum(abs, A(φ, (nothing,)) .- Δ) < 1e-5 * maximum(abs, Δ)
    end

    @testset "the stage equation holds at finite amplitude" begin
        # Electrons on a fixed background, n_e = n0 (1 + a cos(k_y y + 0.3) sin(2 k_x x)), a = 3e-3 (E×B CFL ≈ 0.25 of the
        # RK4 push). With the operator of the predictor density n(x, y) the corrections converge to the stage equation
        # ρ(φ^m) + P*(φ^m − (1−θ)φ^n)/θ = 0; with an operator that does not match the push they stall. Δt ≈ 70 × the fast-wave
        # limit.
        dt, κ = 0.05, 1.0
        θ = 0.5 + κ * dt
        n0, el, grid =
            es_electrons((x, y) -> 3e-3 * cos(2π * y / 100 + 0.3) * sin(4π * x / 100))
        solver = bslLD.ESChargeForm(; background = n0, rtol = 1e-10)
        sol = bslLD.init_fields((el,), grid, solver)
        φn, nstar = copy(sol.phi.data), bslLD._species_density(el, grid)
        φm = bslLD.step_es_charge_form!(
            (el,),
            sol,
            grid,
            solver,
            bslLD.SimulationTime(dt, dt);
            damping_rate = κ,
            corrections = 8,
        )
        g = bslLD._es_geometry(grid)
        Pφ = el.m .* bslLD._es_perp(nstar, (φm .- (1 - θ) .* φn) ./ θ, g)
        ρ = bslLD._charge_density(el, grid) .+ n0
        @test maximum(abs, bslLD._es_project(ρ .+ Pφ, g)) / maximum(abs, Pφ) < 1e-8
    end

    @testset "quasineutrality solve with a reused (stale) preconditioner: same φ" begin
        # precondition_every > 1 reuses the n̄ polarisation inverses of es_quasineutral_phi! between calls; GMRES still
        # meets rtol, so φ of a different state (another n̄) equals the freshly preconditioned solve to that tolerance.
        state(a, ph) =
            es_electrons((x, y) -> a * cos(2π * y / 100 + ph) * sin(4π * x / 100))
        n0, el1, grid = state(1e-4, 0.3)
        _, el2, _ = state(0.3, 1.1)                       # another state: n̄(x1) changed by 30 %
        reused = bslLD.ESChargeForm(; background = n0, rtol = 1e-10, precondition_every = 3)
        fresh = bslLD.ESChargeForm(; background = n0, rtol = 1e-10)
        s1 = bslLD.init_fields((el1,), grid, reused)      # builds the cache from this n̄
        @test reused.cache[:quasineutrality].age == 1
        it = Int[]
        bslLD.es_quasineutral_phi!(s1, (el2,), grid, reused; iters = it)
        @test reused.cache[:quasineutrality].age == 2 && it[1] > 0
        s2 = bslLD.init_fields((el2,), grid, fresh)
        @test maximum(abs, s1.phi.data .- s2.phi.data) / maximum(abs, s2.phi.data) < 1e-8
    end

    @testset "FullDK v∥ filter: no recurrence, density and early times unchanged" begin
        vm = 4.0
        grid = bslLD.Grid(
            [0.0, 0.0, 0.0, -vm, -vm, -vm],
            [4.0, 4.0, 2π, vm, vm, vm],
            [4, 4, 8, 4, 4, 4],
            3,
            1.0,
            3,
        )
        z = collect(grid.xaxes[3])
        n = [1 + 0.1 * cos(z[k]) for i = 1:4, j = 1:4, k = 1:8]
        mk(vf) = bslLD.Species(
            bslLD.FullDK(grid, n; T_e = 1.0, Nv = 31, vmax = 6, vfilter = vf);
            q = -1.0,
            m = 1.0,
        )
        a, b = mk(nothing), mk((36, 36))
        dv = getfield(a, :model).grid.delta[4]
        TR = 2π / dv                                     # recurrence time at k_z = 1
        amp(sp) =
            (d = bslLD.moments_at(sp, grid, 0.0)[1]; maximum(abs, d .- sum(d) / length(d)))
        N0, A0 = sum(bslLD.moments_at(a, grid, 0.0)[1]), amp(a)
        dt = 0.2
        half!(sp) = (
            bslLD.advectX!(sp, grid, step_part(grid, dt, 1 / 2, 1));
            bslLD.apply_filters!(sp, dt)
        )
        steps(t) = round(Int, t / (dt / 2))
        for _ = 1:steps(3.0)
            half!(a)
            half!(b)
        end
        # early (filament at |k_v| ≈ 0.4 k_v,max): the density as without the filter (f itself differs at 2e-6: the tail
        # of its broad v∥ spectrum on this coarse grid reaches the filter's roll-off)
        dn =
            maximum(
                abs,
                bslLD.moments_at(a, grid, 0.0)[1] .- bslLD.moments_at(b, grid, 0.0)[1],
            ) / A0
        @test dn < 1e-5                                   # 7.6e-7
        for _ = (steps(3.0)+1):steps(TR)
            half!(a)
            half!(b)
        end
        @test amp(a) > 0.5A0                              # the unfiltered density recurs
        @test amp(b) < 1e-3A0                             # the filtered one does not
        @test sum(bslLD.moments_at(b, grid, 0.0)[1]) ≈ N0 rtol = 1e-12
    end

    @testset "FullDK k_y filter: exact damping per k_y, y average kept" begin
        vm = 4.0
        grid = bslLD.Grid(
            [0.0, 0.0, 0.0, -vm, -vm, -vm],
            [4.0, 2π, 2π, vm, vm, vm],
            [4, 8, 4, 4, 4, 4],
            3,
            1.0,
            3,
        )
        y = collect(grid.xaxes[2])
        n = [1 + 0.1 * cos(y[j]) + 0.05 * sin(3y[j]) for i = 1:4, j = 1:8, k = 1:4]   # k_y = 1, 3 (L_y = 2π)
        mk(kf) = bslLD.Species(
            bslLD.FullDK(grid, n; T_e = 1.0, Nv = 15, kyfilter = kf);
            q = -1.0,
            m = 1.0,
        )
        ν, kc, nn, dt = 1.0, 2.0, 2, 0.1
        a, b = mk(nothing), mk((ν, kc, nn))
        half!(sp) = (
            bslLD.advectX!(sp, grid, step_part(grid, dt, 1 / 2, 1));
            bslLD.apply_filters!(sp, dt)
        )
        half!(a)
        half!(b)
        da, db = bslLD.moments_at(a, grid, 0.0)[1], bslLD.moments_at(b, grid, 0.0)[1]
        mode(d, m) = sum(d[1, :, 1] .* cis.(-m .* y)) / length(y)
        @test mode(db, 0) ≈ mode(da, 0) rtol = 1e-13                                 # y average exact
        for m in (1, 3)
            @test abs(mode(db, m) / mode(da, m) - exp(-ν * dt * (m / kc)^(2nn))) < 1e-12
        end
        bslLD.advectX!(b, grid, step_part(grid, dt, 0, 1 / 2))          # the streaming alone does not filter
        @test bslLD.moments_at(b, grid, 0.0)[1] ≈ db rtol = 1e-13
        @test_throws ArgumentError bslLD.FullDK(
            grid,
            n;
            T_e = 1.0,
            kyfilter = (1.0, 0.0, 2),
        )
    end

    @testset "the ES step filters, in the trial push and at its end" begin
        n0, el, grid =
            es_electrons((x, y) -> 1e-3 * cos(2π * y / 100); kyfilter = (1e3, 2π / 100, 1))
        solver = bslLD.ESChargeForm(; background = n0)
        sol, simTime =
            bslLD.init_fields((el,), grid, solver), bslLD.SimulationTime(0.05, 0.05)
        ky1(ρ) = maximum(
            abs,
            sum(ρ .* cis.(-2π .* grid.xaxes[2]' ./ 100); dims = 2) ./ size(ρ, 2),
        )
        @test ky1(bslLD.moments_at(el, grid, 0.0)[1]) > 1e-4
        saved = (bslLD.save_state(el),)
        ρ = bslLD._es_trial_rho(
            (el,),
            (nothing,),
            saved,
            sol.phi.data,
            sol.E,
            grid,
            simTime,
        )
        @test ky1(ρ) < 1e-12
        bslLD.step_es_charge_form!((el,), sol, grid, solver, simTime)
        @test ky1(bslLD.moments_at(el, grid, 0.0)[1]) < 1e-12
    end

    @testset "FullDK rejects a direction and keywords" begin
        _, el, grid = es_electrons((x, y) -> 0.0)
        t = step_part(grid, 0.1, 0, 1)
        E = bslLD.zero_vectorfield3(grid)
        @test_throws ArgumentError bslLD.advectX!(el, grid, t; method = bslLD.Fourier())
        @test_throws ArgumentError bslLD.advectX!(el, grid, t, 1)
        @test_throws ArgumentError bslLD.advectV!(el, grid, t, E; vdirs = (3,))
        @test_throws ArgumentError bslLD.advectV!(el, grid, t, E, 1)
    end

    @testset "C step at k_z ≠ 0: half kick, E×B, half kick is second order" begin
        # Frozen φ(x, y, z): the parallel kick and the E×B push do not commute (commutator = E×B advection of
        # E∥). Local error of one C step against 64 sub-steps: Δt³ for _push_stage!, Δt² for kick-then-push.
        L, μ, a = 100.0, 1 / 3670, 0.05
        grid = bslLD.Grid([0.0, 0.0, 0.0, -1.0], [L, L, L, 1.0], [8, 8, 4, 2], 3, 1.0, 3)
        x, y, z = collect.(grid.xaxes)
        φa = [
            a * sin(2π * x[i] / L + 0.3) * cos(2π * (y[j] / L + z[l] / L)) for
            i = 1:8, j = 1:8, l = 1:4
        ]
        φ = bslLD.ScalarField(φa)
        Ef = bslLD.es_field(φa, grid, bslLD._es_geometry(grid))
        E = bslLD.VectorField([bslLD.ScalarField(Ef[d].data) for d = 1:3])
        n0 = [exp(0.05L / 2π * sin(2π * x[i] / L)) for i = 1:8, j = 1:8, l = 1:4]
        fresh() = bslLD.Species(bslLD.FullDK(grid, n0; T_e = 1.0, Nv = 16); q = -1.0, m = μ)
        F(sp) = getfield(sp, :model).dist.data
        lie!(sp, dt) = (
            bslLD.advectV!(sp, grid, step_part(grid, dt, 0, 1), E);
            bslLD.advectExB!(sp, grid, step_part(grid, dt, 0, 1), φ)
        )
        sym!(sp, dt) = bslLD._push_stage!(sp, E, φ, grid, bslLD.SimulationTime(dt, dt))
        err = map((0.2, 0.1)) do dt
            r = fresh()
            foreach(_ -> sym!(r, dt / 64), 1:64)
            l = fresh()
            lie!(l, dt)
            s = fresh()
            sym!(s, dt)
            (norm(F(l) .- F(r)), norm(F(s) .- F(r)))
        end
        @test 3.6 < err[1][1] / err[2][1] < 4.4      # Δt²
        @test 7.0 < err[1][2] / err[2][2] < 9.0      # Δt³
    end

    @testset "FullDK with T_e(x)" begin
        L, N1, Ny = 100.0, 16, 4
        grid = bslLD.Grid([0.0, 0.0, -1.0], [L, 100.0, 1.0], [N1, Ny, 2], 2, 1.0, 3)
        x, y = collect(grid.xaxes[1]), collect(grid.xaxes[2])
        N, Ny = length(x), length(y)
        n = [1 + 0.1 * cos(π * x[i] / L) for i = 1:N, j = 1:Ny]
        a = bslLD.FullDK(grid, n; T_e = 1.0, Nv = 32)
        b = bslLD.FullDK(grid, n; T_e = fill(1.0, N), Nv = 32)
        @test a.dist.data == b.dist.data
        Te(x) = 1 + 0.5 * cos(π * x / L)
        md = bslLD.FullDK(grid, n; T_e = Te, Nv = 64, vmax = 8)
        v = collect(md.grid.vaxes[1])
        dv = md.grid.delta[3]
        F = md.dist.data
        dens = dropdims(sum(F; dims = 3); dims = 3) .* dv
        v2 = dropdims(sum(F .* reshape(v .^ 2, 1, 1, :); dims = 3); dims = 3) .* dv ./ dens
        @test maximum(abs, dens .- n) < 1e-13
        @test maximum(abs, v2 .- Te.(x)) < 1e-8
        el = bslLD.Species(md; q = -1.0, m = 1 / 3670)
        G = bslLD._streaming_factor(el, 0.06, 0.25)
        Gs(T) = (
            w = exp.(-v .^ 2 ./ (2T));
            real(sum(w .* cis.(-0.06 * sqrt(3670) .* v .* 0.125)) / sum(w))
        )
        @test maximum(abs, G .- Gs.(Te.(x))) < 1e-14
        @test G[1] < G[end] < 1                          # hotter wall streams farther
    end

    @testset "Anderson acceleration of a slow linear fixed-point map" begin
        # G(x) = Bx + c with three slow modes (0.95, 0.9, −0.9) over fast ones (|λ| ≤ 0.1), as the wall modes of the
        # corrections: plain iteration stalls at the slow modes, Anderson(3) removes them.
        n = 40
        Q = Matrix(qr([sin(1.3i + 0.7j^1.5) for i = 1:n, j = 1:n]).Q)
        Bm = Q * Diagonal(vcat([0.95, 0.9, -0.9], range(-0.1, 0.1, length = n - 3))) * Q'
        c = cos.(0.37 .* (1:n))
        xs = (Diagonal(ones(n)) - Bm) \ c
        x, y, Gs, Rs = zeros(n), zeros(n), Vector{Float64}[], Vector{Float64}[]
        for _ = 1:25
            x = bslLD._anderson!(Gs, Rs, x, Bm * x .+ c, 1)
            y = Bm * y .+ c
        end
        @test norm(y .- xs) > 1e-2 * norm(xs)               # plain: 0.11
        @test norm(x .- xs) < 1e-6 * norm(xs)               # 8.5e-9
        # two equal residuals in a row (the converged state): the plain iterate, no singular solve
        Gs, Rs = Vector{Float64}[], Vector{Float64}[]
        @test all(_ -> bslLD._anderson!(Gs, Rs, xs, copy(xs), 1) == xs, 1:3)
    end
end
