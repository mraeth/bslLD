using Test
using bslLD

@testset "Species and the model interface (kinetic)" begin
    bslLD.set_execution_space!(exec = bslLD.backend())
    Nx, Nv, vm, L = 8, 16, 5.0, 2pi
    grid = bslLD.Grid([0.0, -vm, -vm], [L, vm, vm], [Nx, Nv, Nv], 1, 1.0, 3)
    x = collect(grid.xaxes[1])
    make(; m = 4.0, q = -2.0) = bslLD.Distribution(grid, 0.0; m, q, initFuncx = x -> 1 + 0.1 * cos(x))

    @testset "construction and forwarding" begin
        sp = make()
        @test sp isa bslLD.KineticSpecies && sp isa bslLD.DistSpecies
        @test (sp.m, sp.q) == (4.0, -2.0)
        @test sp.dist === getfield(sp, :model).dist                  # fields of the model through the species
        @test sp.data === sp.dist.data
        sp2 = bslLD.Species(bslLD.Kinetic(sp.dist); q = -2, m = 4)
        @test sp2.m == 4.0 && sp2.dist === sp.dist
        @test bslLD.Species(4, -2, sp.dist).dist === sp.dist         # wrapping a distribution keeps working
        @test_throws ArgumentError bslLD.Species(0.0, 1.0, sp.dist)
        @test bslLD.thermal_velocity(sp) == 1 / sqrt(4.0)
        @test bslLD.response_class(sp) isa bslLD.Magnetised && !bslLD.is_drift(sp)
    end

    @testset "backend_copy and save/restore" begin
        sp = make()
        cp = bslLD.backend_copy(sp)
        @test typeof(cp) == typeof(sp) && (cp.m, cp.q) == (sp.m, sp.q)
        @test cp.dist.data == sp.dist.data && cp.dist.data !== sp.dist.data
        saved = bslLD._save(sp)
        sp.dist.data .*= 2
        @test sp.dist.data != cp.dist.data
        bslLD._restore!(sp, saved)
        @test sp.dist.data == cp.dist.data
    end

    @testset "push_free!, push_field!, moments_at agree with the advectors and moments" begin
        dt, phase = 0.3, 0.7
        E = bslLD.VectorField([bslLD.ScalarField(0.1 .* cos.(x .+ d)) for d = 1:3])
        for (half, at) in ((bslLD.FirstHalf(), 0.25), (bslLD.SecondHalf(), 0.75))
            a, b = make(), make()
            bslLD.push_free!(a, grid, dt, half; phase)
            t = bslLD.SimulationTime(dt, dt)
            t.phase = phase + at * bslLD.gyro_frequency(b, grid) * dt
            t.fraction_dt = 0.5
            bslLD.advectX!(b, grid, t)
            @test a.dist.data == b.dist.data
        end
        a, b = make(), make()
        bslLD.push_field!(a, E, grid, dt; phase)
        t = bslLD.SimulationTime(dt, dt)
        t.phase = phase + 0.5 * bslLD.gyro_frequency(b, grid) * dt
        t.fraction_dt = 1.0
        bslLD.advectV!(b, grid, t, E)
        @test a.dist.data == b.dist.data

        sp = make()
        ρ, J = bslLD.moments_at(sp, grid, phase)
        @test ρ ≈ sp.q .* bslLD.compute_density(sp.dist, grid).data
        Jref = bslLD.compute_current(sp, grid, phase)
        for d = 1:2
            @test J[d] ≈ sp.q * bslLD.thermal_velocity(sp) .* Jref[d].data
        end
        @test all(iszero, J[3])                                      # no third velocity axis
        @test bslLD._stage_phase(sp, grid, dt, phase) ≈ phase + 0.5 * bslLD.gyro_frequency(sp, grid) * dt
        @test bslLD._end_phase(sp, grid, dt, phase) ≈ phase + bslLD.gyro_frequency(sp, grid) * dt
    end
end
