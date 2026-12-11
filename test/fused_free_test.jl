# Fused free streaming (advectorFused.jl) against the per-axis Fourier sweeps (advectX!), and the merged X(dt/2) of
# step_es_charge_form!(…; merge_free) against the plain step.
using Random: MersenneTwister

# A 3x3v kinetic species with random f on a small grid (even and odd x lengths) and the rotating-frame phase of the case.
function fused_setup(; seed = 1, nyquist = true)
    grid = bslLD.Grid([0.0, 0.0, 0.0, -4.0, -4.0, -4.0], [10.0, 7.0, 30.0, 4.0, 4.0, 4.0], [8, 6, 5, 6, 5, 4], 3, 1.0, 3)
    f = 1 .+ 0.1 .* rand(MersenneTwister(seed), length.(grid.xaxes)..., length.(grid.vaxes)...)
    if !nyquist                                    # remove the Nyquist modes of the even x axes (8, 6)
        for d in 1:2
            F = bslLD.FFTW.fft(f, d)
            idx = ntuple(i -> i == d ? (size(f, d) ÷ 2 + 1) : Colon(), 6)
            F[idx...] .= 0
            f = real.(bslLD.FFTW.ifft(F, d))
        end
    end
    sf = bslLD.ScalarField(f)
    return bslLD.Species(1.0, 1.0, bslLD.DistributionGridImpl{3,3,bslLD.Cart,typeof(sf)}(sf)), grid
end
relmax(a, b) = maximum(abs, a .- b) / maximum(abs, b)

@testset "fused free streaming" begin
    dt, ph = 0.3, 0.7
    @testset "one shift = the per-axis sweeps (Nyquist modes included)" begin
        a, grid = fused_setup()
        b, _ = fused_setup()
        for at in (0.25, 0.75)
            t = bslLD._kinetic_time(a, grid, dt, ph, at, 0.5)
            bslLD.advectX!(a, grid, t)
            @test bslLD._fused_advect_x!(b, grid, (t,)) === nothing
            @test relmax(b.dist.data, a.dist.data) < 1e-13
        end
    end
    @testset "merged pair and its intermediate density (Nyquist modes included)" begin
        a, grid = fused_setup()
        b, _ = fused_setup()
        t1 = bslLD._kinetic_time(a, grid, dt, ph, 0.75, 0.5)
        t2 = bslLD._kinetic_time(a, grid, dt, ph + dt, 0.25, 0.5)
        bslLD.advectX!(a, grid, t1)
        n1 = bslLD.compute_density(a.dist, grid).data
        bslLD.advectX!(a, grid, t2)
        n = bslLD._fused_advect_x!(b, grid, (t1, t2); density_after = 1)
        @test relmax(n, n1) < 1e-13
        @test relmax(b.dist.data, a.dist.data) < 1e-13
        # the undo of the second shift returns to the state after the first (exact without Nyquist modes)
        c, _ = fused_setup(nyquist = false)
        bslLD.advectX!(c, grid, t1)
        c1 = copy(c.dist.data)
        bslLD._fused_advect_x!(c, grid, (t2,))
        bslLD._fused_advect_x!(c, grid, (bslLD._kinetic_time(a, grid, dt, ph + dt, 0.25, -0.5),))
        @test relmax(c.dist.data, c1) < 1e-13
    end
    @testset "FREE_STREAMING = :fused in push_free! = the sweeps" begin
        a, grid = fused_setup()
        b, _ = fused_setup()
        bslLD.push_free!(a, grid, dt, bslLD.FirstHalf(); phase = ph)
        try
            bslLD.FREE_STREAMING[] = :fused
            bslLD.push_free!(b, grid, dt, bslLD.FirstHalf(); phase = ph)
        finally
            bslLD.FREE_STREAMING[] = :sweep
        end
        @test relmax(b.dist.data, a.dist.data) < 1e-13
    end
    @testset "merge_free: merged steps = plain steps (ions periodic in x, FullDK electrons)" begin
        dt, κ = 0.05, 0.5
        # f without its Nyquist modes along the even x axes
        nonyq(f) = (F = bslLD.FFTW.fft(f, 1:2); F[size(f, 1) ÷ 2 + 1, :, :, :, :] .= 0;
                    iseven(size(f, 2)) && (F[:, size(f, 2) ÷ 2 + 1, :, :, :] .= 0); real.(bslLD.FFTW.ifft(F, 1:2)))
        run(merge; nsteps = 6, phases = (0:nsteps-1) .* dt, Nx = 16, Ny = 4) = begin
            sp, grid, sol = es_setup(; Nx, Ny, Nv = 8, ε = 1e-3)
            solver = bslLD.ESChargeForm(; merge_free = merge)
            bslLD.es_quasineutral_phi!(sol, sp, grid, solver)
            for ph in phases
                bslLD.step_es_charge_form!(sp, sol, grid, solver, dt; phase = ph, damping_rate = κ, corrections = 3)
            end
            bslLD.es_sync_free!(sp, grid, solver)
            @test isempty(solver.fcache)
            (copy(sol.phi.data), copy(sp[1].dist.data))
        end
        φ0, f0 = run(false)
        φ1, f1 = run(true)
        @test relmax(φ1, φ0) < 1e-10                      # GMRES at rtol 1e-10 over 6 steps
        @test relmax(nonyq(f1), nonyq(f0)) < 1e-12        # the final es_sync_free! changes only the Nyquist modes
        # a step whose phase differs from the assumed one: the advance is undone first. The undo leaves a cos factor on
        # the Nyquist modes, which the pointwise kick couples back into the resolved ones: equal to ~1e-7 here
        ph = [0.0, 0.05, 0.13, 0.18]
        φ0, f0 = run(false; phases = ph)
        φ1, f1 = run(true; phases = ph)
        @test relmax(φ1, φ0) < 1e-6
        @test relmax(nonyq(f1), nonyq(f0)) < 1e-6
    end
end
