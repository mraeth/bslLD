using Test
using bslLD

# a model with a field named like one of the species' own fields
struct ShadowModel <: bslLD.AbstractModel
    q::Float64
end

@testset "Species and the model interface (kinetic)" begin
    bslLD.set_execution_space!(exec = bslLD.backend())
    Nx, Nv, vm, L = 8, 32, 7.0, 2pi
    # b0 = 0: no gyration, so the pushes have closed forms (streaming x → x − v dt, kick v → v + q E dt / √m·…)
    grid = bslLD.Grid([0.0, -vm, -vm], [L, vm, vm], [Nx, Nv, Nv], 1, 0.0, 3)
    xa, vxa, vya = collect(grid.xaxes[1]), collect(grid.vaxes[1]), collect(grid.vaxes[2])
    gauss(v) = exp(-v^2 / 2)
    make(; m = 4.0, q = -2.0, u = 0.0) = bslLD.Distribution(
        grid,
        0.0;
        m,
        q,
        initFuncx = x -> 1 + 0.1 * cos(x),
        initFuncv = v -> gauss(v - u) / sqrt(2pi),
        initFuncv1 = v -> gauss(v) / sqrt(2pi),
    )

    @testset "construction and forwarding" begin
        sp = make()
        @test sp isa bslLD.KineticSpecies && sp isa bslLD.DistSpecies
        @test (sp.m, sp.q) == (4.0, -2.0)
        @test sp.dist === getfield(sp, :model).dist                  # fields of the model through the species
        @test sp.data === sp.dist.data && :data in propertynames(sp)
        sp2 = bslLD.Species(bslLD.Kinetic(sp.dist); q = -2, m = 4)
        @test sp2.m == 4.0 && sp2.dist === sp.dist
        @test_throws UndefKeywordError bslLD.Species(bslLD.Kinetic(sp.dist))   # no silent unit ion
        @test bslLD.Species(4, -2, sp.dist).dist === sp.dist         # wrapping a distribution keeps working
        @test_throws ArgumentError bslLD.Species(0.0, 1.0, sp.dist)
        @test_throws ArgumentError bslLD.Species(-1, 1, sp.dist)
        @test bslLD.thermal_velocity(sp) == 1 / sqrt(4.0)
        # a model with a field named like one of the species' own fields would be shadowed: refused at construction
        @test_throws ArgumentError bslLD.Species(1.0, 1.0, ShadowModel(2.0))
        @test bslLD.response_class(sp) isa bslLD.Magnetised && !bslLD.is_drift(sp)
    end

    @testset "backend_copy and save_state/restore_state!" begin
        sp = make()
        cp = bslLD.backend_copy(sp)
        @test typeof(cp) == typeof(sp) && (cp.m, cp.q) == (sp.m, sp.q)
        @test cp.dist.data == sp.dist.data && cp.dist.data !== sp.dist.data
        saved = bslLD.save_state(sp)
        sp.dist.data .*= 2
        @test sp.dist.data != cp.dist.data
        bslLD.restore_state!(sp, saved)
        @test sp.dist.data == cp.dist.data
    end

    @testset "pushes against closed forms (b0 = 0)" begin
        dt = 0.3
        for (m, q) in ((1.0, 1.0), (4.0, -2.0))
            vth = 1 / sqrt(m)
            # Free half step: the single Fourier mode of x streams by v_phys dt/2 = v vth dt/2, exactly.
            for half in (bslLD.FirstHalf(), bslLD.SecondHalf())
                sp = make(; m, q)
                f0 = copy(sp.dist.data)
                bslLD.push_free!(sp, grid, dt, half; phase = 0.0)
                ref = [
                    (1 + 0.1 * cos(x - vx * vth * dt / 2)) * gauss(vx) * gauss(vy) / 2pi for x in xa, vx in vxa, vy in vya
                ]
                @test maximum(abs, sp.dist.data .- ref) < 1e-8
                @test maximum(abs, sp.dist.data .- f0) > 1e-4        # and the step does something
            end
            # Kick: a uniform E shifts the grid velocity by q E dt/√m, the Gaussian moves rigidly.
            E0 = 0.4
            E = bslLD.VectorField([
                bslLD.ScalarField(fill(E0, Nx)),
                bslLD.ScalarField(zeros(Nx)),
                bslLD.ScalarField(zeros(Nx)),
            ])
            sp = make(; m, q)
            bslLD.push_field!(sp, E, grid, dt; phase = 0.0)
            a = q * E0 * dt / sqrt(m)
            ref = [
                (1 + 0.1 * cos(x)) * gauss(vx - a) * gauss(vy) / 2pi for
                x in xa, vx in vxa, vy in vya
            ]
            @test maximum(abs, sp.dist.data .- ref) < 1e-8
        end
    end

    @testset "pushes with gyration (b0 = 1): phase convention and rotation sense" begin
        # B along z (Bdir = 3), m = q = 1, so Ω = 1. In the rotating frame the lab velocity is
        # v_lab = Rz(-ψ) v_rot, ψ = gyro-phase at the sub-step: v_x = v1 cos ψ + v2 sin ψ, v_y = -v1 sin ψ + v2 cos ψ.
        gb = bslLD.Grid([0.0, -vm, -vm], [L, vm, vm], [Nx, Nv, Nv], 1, 1.0, 3)
        mkb() = bslLD.Distribution(
            gb,
            0.0;
            m = 1.0,
            q = 1.0,
            initFuncx = x -> 1 + 0.1 * cos(x),
            initFuncv = v -> gauss(v) / sqrt(2pi),
            initFuncv1 = v -> gauss(v) / sqrt(2pi),
        )
        dt, φ0 = 0.4, 0.7
        Ω = bslLD.gyro_frequency(mkb(), gb)
        @test Ω ≈ 1
        xb, v1a, v2a = collect(gb.xaxes[1]), collect(gb.vaxes[1]), collect(gb.vaxes[2])
        # Free half steps: x → x − (dt/2)(v1 cos ψ + v2 sin ψ) at ψ = φ0 + ¼Ω dt (first), φ0 + ¾Ω dt (second).
        for (half, frac) in ((bslLD.FirstHalf(), 0.25), (bslLD.SecondHalf(), 0.75))
            sp = mkb()
            bslLD.push_free!(sp, gb, dt, half; phase = φ0)
            ψ = φ0 + frac * Ω * dt
            ref = [
                (1 + 0.1 * cos(x - dt / 2 * (v1 * cos(ψ) + v2 * sin(ψ)))) *
                gauss(v1) *
                gauss(v2) / 2pi for x in xb, v1 in v1a, v2 in v2a
            ]
            @test maximum(abs, sp.dist.data .- ref) < 1e-8
        end
        # Kick by E = (E0, 0, 0): the velocity shift q E dt rotates with ψ = φ0 + ½Ω dt:
        # (Δv1, Δv2) = q E0 dt (cos ψ, sin ψ).
        E0 = 0.4
        E = bslLD.VectorField([
            bslLD.ScalarField(fill(E0, Nx)),
            bslLD.ScalarField(zeros(Nx)),
            bslLD.ScalarField(zeros(Nx)),
        ])
        sp = mkb()
        bslLD.push_field!(sp, E, gb, dt; phase = φ0)
        ψ = φ0 + 0.5 * Ω * dt
        a1, a2 = E0 * dt * cos(ψ), E0 * dt * sin(ψ)
        ref = [
            (1 + 0.1 * cos(x)) * gauss(v1 - a1) * gauss(v2 - a2) / 2pi for
            x in xb, v1 in v1a, v2 in v2a
        ]
        @test maximum(abs, sp.dist.data .- ref) < 1e-8
        # moments_at at a gyro-phase: the current of a drift u along v1 is rotated to
        # (J cos φ, -J sin φ) in the lab frame.
        spu = bslLD.Distribution(
            gb,
            0.0;
            m = 1.0,
            q = 1.0,
            initFuncx = x -> 1 + 0.1 * cos(x),
            initFuncv = v -> gauss(v - 0.8) / sqrt(2pi),
            initFuncv1 = v -> gauss(v) / sqrt(2pi),
        )
        _, J0 = bslLD.moments_at(spu, gb, 0.0)
        _, Jφ = bslLD.moments_at(spu, gb, 1.3)
        @test Jφ[1] ≈ J0[1] .* cos(1.3) atol = 1e-8
        @test Jφ[2] ≈ -J0[1] .* sin(1.3) atol = 1e-8
    end

    @testset "X–V–X step with uniform E (b0 = 0) is exact" begin
        # Constant force a (physical, q E/m): the Strang step X(½) V(1) X(½) moves x by (v_before + v_after)/2 dt = v_after dt − a dt²/2,
        # which is the exact flow, so one step equals the analytic map (no splitting error, no phase involved).
        dt, E0 = 0.3, 0.4
        for (m, q) in ((1.0, 1.0), (4.0, -2.0))
            vth = 1 / sqrt(m)
            sp = make(; m, q)
            E = bslLD.VectorField([
                bslLD.ScalarField(fill(E0, Nx)),
                bslLD.ScalarField(zeros(Nx)),
                bslLD.ScalarField(zeros(Nx)),
            ])
            bslLD.push_free!(sp, grid, dt, bslLD.FirstHalf(); phase = 0.0)
            bslLD.push_field!(sp, E, grid, dt; phase = 0.0)
            bslLD.push_free!(sp, grid, dt, bslLD.SecondHalf(); phase = 0.0)
            ag = q * E0 * dt / sqrt(m)                  # velocity shift in grid units
            a_phys = q * E0 / m
            ref = [
                (1 + 0.1 * cos(x - (vx * vth * dt - a_phys * dt^2 / 2))) *
                gauss(vx - ag) *
                gauss(vy) / 2pi for x in xa, vx in vxa, vy in vya
            ]
            @test maximum(abs, sp.dist.data .- ref) < 1e-8
        end
    end

    @testset "Kinetic(grid): f = 0, filled through the species" begin
        ref = make()
        sp =
            bslLD.Species(bslLD.Kinetic(grid; method = bslLD.Lagrange(4)); q = 1.0, m = 1.0)
        @test typeof(sp.dist) == typeof(ref.dist) && size(sp.data) == size(ref.data)
        @test all(iszero, sp.data) && sp.method == bslLD.Lagrange(4)
        sp.data .= ref.data
        @test bslLD.compute_density(sp, grid).data == bslLD.compute_density(ref, grid).data
        polar = bslLD.Kinetic(
            bslLD.Grid([0.0, 0.0, 0.0], [L, 4.0, 2pi], [Nx, 4, 8], 1; type = bslLD.Polar),
        )
        @test polar.dist isa bslLD.DistributionGridImpl{1,2,bslLD.Polar}
    end

    @testset "Kinetic(dist; method) reaches the pushes" begin
        # Chunked Fourier sweeps (the v sweep has a second v axis to chunk along) equal the unchunked ones to round-off;
        # a Lagrange stencil gives a different result, so the method is the one used.
        dt, E0 = 0.3, 0.4
        E = bslLD.VectorField([
            bslLD.ScalarField(fill(E0, Nx)),
            bslLD.ScalarField(zeros(Nx)),
            bslLD.ScalarField(zeros(Nx)),
        ])
        f0 = make().dist
        step(method) = begin
            sp = bslLD.Species(bslLD.Kinetic(bslLD.backend_copy(f0); method); q = -2.0, m = 4.0)
            bslLD.push_free!(sp, grid, dt, bslLD.FirstHalf(); phase = 0.0)
            bslLD.push_field!(sp, E, grid, dt; phase = 0.0)
            Array(sp.dist.data)
        end
        ref = step(bslLD.Fourier())
        @test bslLD.Kinetic(f0).method == bslLD.Fourier()
        @test maximum(abs, step(bslLD.Fourier(; chunks = 4)) .- ref) < 1e-13
        @test maximum(abs, step(bslLD.Lagrange(4)) .- ref) > 1e-6
    end

    @testset "the method of Kinetic reaches the pushes" begin
        # Kinetic(dist; method): chunked Fourier sweeps give the same step to round-off, Lagrange(4) a different one;
        # backend_copy keeps the method.
        dt, E0 = 0.3, 0.4
        E = bslLD.VectorField([
            bslLD.ScalarField(fill(E0, Nx)),
            bslLD.ScalarField(zeros(Nx)),
            bslLD.ScalarField(zeros(Nx)),
        ])
        step(method) = begin
            sp = bslLD.Species(
                4.0,
                -2.0,
                bslLD.Kinetic(bslLD.backend_copy(make()).dist; method),
            )
            bslLD.push_free!(sp, grid, dt, bslLD.FirstHalf(); phase = 0.0)
            bslLD.push_field!(sp, E, grid, dt; phase = 0.0)
            bslLD.push_free!(sp, grid, dt, bslLD.SecondHalf(); phase = 0.0)
            sp
        end
        ref, chunked, lag = step(bslLD.Fourier()),
        step(bslLD.Fourier(; chunks = 4)),
        step(bslLD.Lagrange(4))
        @test maximum(abs, chunked.dist.data .- ref.dist.data) < 1e-13
        @test maximum(abs, lag.dist.data .- ref.dist.data) > 1e-6
        @test bslLD.backend_copy(chunked).method == bslLD.Fourier(; chunks = 4)
        @test bslLD.Kinetic(ref.dist).method == bslLD.Fourier()
    end

    @testset "gyro-orbit limit (E = 0, b0 = 1), m = $m, q = $q: second order in dt" for (
        m,
        q,
    ) in (
        (1.0, 1.0),
        (2.0, 1.0),
        (2.0, -1.0),
        (1.0, 2.0),
    )

        # With E = 0 the V step is the identity and the steps only advance the gyro-phase. The x displacement over T is
        # −∫ v_x dt with v_x = (v1 cos ψ + v2 sin ψ)/√m, ψ = ψ0 + Ω t, Ω = q b0/m, ψ0 = (q/m) φ0; the scheme evaluates it with the midpoint rule at ¼ and ¾ of each
        # step, so the error is O(dt²) over a fixed T (ratio 4 when dt is halved) and the displacement reaches the exact orbit.
        gb = bslLD.Grid([0.0, -vm, -vm], [L, vm, vm], [Nx, Nv, Nv], 1, 1.0, 3)
        v1a, v2a, xb = collect(gb.vaxes[1]), collect(gb.vaxes[2]), collect(gb.xaxes[1])
        mkg() = bslLD.Distribution(
            gb,
            0.0;
            m,
            q,
            initFuncx = x -> 1 + 0.1 * cos(x),
            initFuncv = v -> gauss(v) / sqrt(2pi),
            initFuncv1 = v -> gauss(v) / sqrt(2pi),
        )
        Ω = q / m
        @test bslLD.gyro_frequency(mkg(), gb) ≈ abs(Ω)
        φ0, T = 0.7, 2.4                    # reference phase, one for all species
        ψ0 = Ω * φ0
        E0f = bslLD.VectorField([bslLD.ScalarField(zeros(Nx)) for _ = 1:3])
        # exact displacement: ∫ v_x dt = [v1 (sin(ψ0+ΩT) − sin ψ0) + v2 (cos ψ0 − cos(ψ0+ΩT))]/(Ω √m)
        shift(v1, v2) =
            (v1 * (sin(ψ0 + Ω * T) - sin(ψ0)) + v2 * (cos(ψ0) - cos(ψ0 + Ω * T))) /
            (Ω * sqrt(m))
        ref = [
            (1 + 0.1 * cos(x - shift(v1, v2))) * gauss(v1) * gauss(v2) / 2pi for
            x in xb, v1 in v1a, v2 in v2a
        ]
        errs = Float64[]
        for N in (4, 8, 16)
            dt = T / N
            sp = mkg()
            for n = 1:N
                ph = φ0 + (n - 1) * dt
                bslLD.push_free!(sp, gb, dt, bslLD.FirstHalf(); phase = ph)
                bslLD.push_field!(sp, E0f, gb, dt; phase = ph)
                bslLD.push_free!(sp, gb, dt, bslLD.SecondHalf(); phase = ph)
            end
            push!(errs, maximum(abs, sp.dist.data .- ref))
        end
        @test errs[3] < 1e-3
        @test errs[1] / errs[2] > 3.5 && errs[2] / errs[3] > 3.5
        @test errs[1] / errs[2] < 4.5 && errs[2] / errs[3] < 4.5
    end

    @testset "moments_at of a drifting Maxwellian" begin
        u = 0.8
        for (m, q) in ((1.0, 1.0), (4.0, -2.0))
            sp = make(; m, q, u)
            ρ, J = bslLD.moments_at(sp, grid, 0.0)
            @test typeof(ρ) == typeof(J[1]) == typeof(J[3]) # all arrays where the distribution is
            n = [1 + 0.1 * cos(x) for x in xa]
            @test ρ ≈ q .* n atol = 1e-8                              # charge density q n
            @test J[1] ≈ q * bslLD.thermal_velocity(sp) * u .* n atol = 1e-8   # J = q n u v_th (u in units of 1/√m)
            @test maximum(abs, J[2]) < 1e-8 && all(iszero, J[3])      # no drift along y, no third velocity axis
            # a gyro-phase rotates the current in the plane of the velocity axes and keeps its length
            _, Jφ = bslLD.moments_at(sp, grid, 1.3)
            @test hypot.(Jφ[1], Jφ[2]) ≈ hypot.(J[1], J[2]) atol = 1e-8
            @test all(iszero, Jφ[3])
        end
        dt = 0.3
        gb = bslLD.Grid([0.0, -vm, -vm], [L, vm, vm], [Nx, Nv, Nv], 1, 2.0, 3)
        sp = make()
        @test bslLD.phase_advance(sp, gb, dt) == 2.0 * dt      # b0 dt, whatever m and q
        @test_throws MethodError bslLD.phase_advance(nothing, grid, dt)   # only species have a phase
        t = bslLD.SimulationTime(dt, 30.0)
        foreach(_ -> bslLD.advance!(t, gb), 1:100)
        @test t.phase ≈ 2.0 * 100dt                                       # not wrapped to 2π
    end
end
