using Test
using bslLD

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

    @testset "moments_at of a drifting Maxwellian" begin
        u = 0.8
        for (m, q) in ((1.0, 1.0), (4.0, -2.0))
            sp = make(; m, q, u)
            ρ, J = bslLD.moments_at(sp, grid, 0.0)
            n = [1 + 0.1 * cos(x) for x in xa]
            @test ρ ≈ q .* n atol = 1e-8                              # charge density q n
            @test J[1] ≈ q * bslLD.thermal_velocity(sp) * u .* n atol = 1e-8   # J = q n u v_th (u in units of 1/√m)
            @test maximum(abs, J[2]) < 1e-8 && all(iszero, J[3])      # no drift along y, no third velocity axis
            # a gyro-phase rotates the current in the plane of the velocity axes and keeps its length
            _, Jφ = bslLD.moments_at(sp, grid, 1.3)
            @test hypot.(Jφ[1], Jφ[2]) ≈ hypot.(J[1], J[2]) atol = 1e-8
            @test all(iszero, Jφ[3])
        end
        dt, phase = 0.3, 0.7
        sp = make()
        @test bslLD.phase_advance(sp, grid, dt) ≈ bslLD.gyro_frequency(sp, grid) * dt
        @test bslLD.phase_advance(nothing, grid, dt) == 0           # species that do not gyrate
    end
end
