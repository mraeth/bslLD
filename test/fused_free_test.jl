include("fixtures.jl")
# Fused free streaming (advectorFused.jl) against the per-axis Fourier sweeps (advectX!), including the merged pair of
# shifts and the density between them.
# A 3x3v kinetic species with full-band f on a small grid (even and odd x lengths) and the rotating-frame phase of the case.
function fused_setup(; m = 1.0, q = 1.0, seed = 1, nyquist = true)
    grid = bslLD.Grid(
        [0.0, 0.0, 0.0, -4.0, -4.0, -4.0],
        [10.0, 7.0, 30.0, 4.0, 4.0, 4.0],
        [8, 6, 5, 6, 5, 4],
        3,
        1.0,
        3,
    )
    dims = (length.(grid.xaxes)..., length.(grid.vaxes)...)
    f = reshape(1 .+ 0.1 .* abs.(sin.(0.61 .* (1:prod(dims)) .^ 1.3 .+ seed)), dims)   # deterministic, full band
    if !nyquist                                    # remove the Nyquist modes of the even x axes (8, 6)
        for d = 1:2
            F = bslLD.FFTW.fft(f, d)
            idx = ntuple(i -> i == d ? (size(f, d) ÷ 2 + 1) : Colon(), 6)
            F[idx...] .= 0
            f = real.(bslLD.FFTW.ifft(F, d))
        end
    end
    sf = bslLD.ScalarField(f)
    return bslLD.Species(m, q, bslLD.DistributionGridImpl{3,3,bslLD.Cart,typeof(sf)}(sf)),
    grid
end
# The reference: one sweep per axis (without a direction `advectX!` is the fused streaming itself).
sweeps!(sp, grid, t) = foreach(d -> bslLD.advectX!(sp, grid, t, d), 1:3)
relmax(a, b) = maximum(abs, a .- b) / maximum(abs, b)

@testset "fused free streaming" begin
    dt, ph = 0.3, 0.7
    @testset "one shift = the per-axis sweeps (Nyquist modes included), m = $m, q = $q" for (
        m,
        q,
    ) in (
        (1.0, 1.0),
        (2.0, 1.0),
    )
        a, grid = fused_setup(; m, q)
        b, _ = fused_setup(; m, q)
        for at in ((0, 1 / 2), (1 / 2, 1))
            t = step_part(grid, dt, at...; phase = ph)
            sweeps!(a, grid, t)
            bslLD.advectX!(b, grid, t)
            @test relmax(b.dist.data, a.dist.data) < 1e-13
        end
    end
    @testset "merged pair and its intermediate density (Nyquist modes included)" begin
        a, grid = fused_setup()
        b, _ = fused_setup()
        t1 = step_part(grid, dt, 1 / 2, 1; phase = ph)
        t2 = step_part(grid, dt, 1, 3 / 2; phase = ph)
        sweeps!(a, grid, t1)
        n1 = bslLD.compute_density(a.dist, grid).data
        sweeps!(a, grid, t2)
        n = bslLD._fused_advect_x!(b, grid, (t1, t2))
        @test relmax(n, n1) < 1e-13
        @test relmax(b.dist.data, a.dist.data) < 1e-13
        # the undo of the second shift returns to the state after the first (exact without Nyquist modes)
        c, _ = fused_setup(nyquist = false)
        sweeps!(c, grid, t1)
        c1 = copy(c.dist.data)
        bslLD._fused_advect_x!(c, grid, (t2,))
        bslLD._fused_advect_x!(c, grid, (step_part(grid, dt, 3 / 2, 1; phase = ph),))
        @test relmax(c.dist.data, c1) < 1e-13
    end
end
