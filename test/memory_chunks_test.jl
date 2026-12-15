# The memory-saving chunked paths equal the unchunked ones to round-off: the Fourier sweeps in chunks (`Fourier(chunks = n)`),
# the velocity moments as one matrix product, and the padded E×B bracket in batches along v (`Padded(batches = n)`); and the
# permuted-copy FFT fallback equals the direct plans. Runs on the active backend (the CPU in the suite; `use_cuda!()` or
# `use_amdgpu!()` before including it on a GPU).
using Test

function _mc_species(grid, seed)
    dims = Tuple(length.((grid.xaxes..., grid.vaxes...)))
    sp = bslLD.Distribution(grid, 0.01)
    r = [sin(0.37i + 0.11seed) for i = 1:prod(dims)]
    sp.dist.data .= bslLD.backend_array(reshape(1 .+ 0.3 .* r, dims))
    return sp
end

@testset "memory chunks" begin
    @testset "Fourier sweeps in chunks = all of f" begin
        for (lo, hi, N, nx) in (
            ([0.0, 0.0, -4.0, -4.0, -4.0], [2π, 3.0, 4.0, 4.0, 4.0], [12, 6, 9, 8, 7], 2),
            (
                [0.0, 0.0, 0.0, -4.0, -4.0, -4.0],
                [2π, 3.0, 5.0, 4.0, 4.0, 4.0],
                [8, 6, 5, 9, 8, 7],
                3,
            ),
        )
            grid = bslLD.Grid(lo, hi, N, nx, 1.0, 3)
            dims = Tuple(length.((grid.xaxes..., grid.vaxes...)))
            t = bslLD.SimulationTime(0.05, 0.05)
            t.phase = 0.7
            x = collect(grid.xaxes[1])
            E = bslLD.VectorField([
                bslLD.ScalarField(
                    bslLD.backend_array(
                        reshape(
                            [
                                0.15i + 0.1sin(x[a]) + 0.01b for
                                a = 1:dims[1], b = 1:prod(dims[2:nx])
                            ],
                            dims[1:nx],
                        ),
                    ),
                ) for i = 1:3
            ])
            res = map((1, 3, 8)) do nc
                sp = _mc_species(grid, 1)
                bslLD.advectV!(sp, grid, t, E; method = bslLD.Fourier(chunks = nc))
                bslLD.advectX!(sp, grid, t; method = bslLD.Fourier(chunks = nc))
                a = Array(sp.dist.data)
                bslLD.release_advection_buffers!(sp.dist)
                a
            end
            @test maximum(abs, res[2] .- res[1]) < 1e-13 * maximum(abs, res[1])
            @test maximum(abs, res[3] .- res[1]) < 1e-13 * maximum(abs, res[1])
            @test maximum(abs, res[1] .- Array(_mc_species(grid, 1).dist.data)) > 1e-3    # the sweeps did something
        end
    end

    @testset "ion moment pass in blocks of x points = all at once" begin
        grid = bslLD.Grid(
            [0.0, 0.0, -4.0, -4.0, -4.0],
            [20.0, 20.0, 4.0, 4.0, 4.0],
            [10, 6, 9, 8, 7],
            2,
            1.0,
            3,
        )
        dims = Tuple(length.((grid.xaxes..., grid.vaxes...)))
        sf = bslLD.ScalarField(
            bslLD.backend_array(reshape([1 + 0.3sin(0.37i) for i = 1:prod(dims)], dims)),
        )
        sp = bslLD.Species(
            1.0,
            1.0,
            bslLD.DistributionGridImpl{2,3,bslLD.Cart,typeof(sf)}(sf),
        )
        mons = bslLD._ep_monomials(3)
        ref = Array(bslLD._ep_moments_packed(sp, grid, 0.3, mons; chunks = 1))
        for nc in (3, 8, 100)
            out = Array(bslLD._ep_moments_packed(sp, grid, 0.3, mons; chunks = nc))
            @test maximum(abs, out .- ref) < 1e-13 * maximum(abs, ref)
        end
    end

    @testset "permuted-copy FFT fallback = direct plans" begin
        buf0 = bslLD.backend_array(
            reshape(ComplexF64[sin(0.7i) + 1im * cos(0.3i^1.2) for i = 1:120], 5, 4, 6),
        )
        for d = 1:3
            pf, pb = bslLD._permuted_plans(buf0, d, Ref{Any}(nothing))
            df, db = bslLD.FFTW.plan_fft!(similar(buf0), d),
            bslLD.FFTW.plan_bfft!(similar(buf0), d)
            for (p, q) in ((pf, df), (pb, db))
                a, b = copy(buf0), copy(buf0)
                p * a
                q * b
                @test maximum(abs, Array(a) .- Array(b)) < 1e-13 * maximum(abs, Array(b))
            end
        end
    end

    @testset "velocity moments without f-sized temporaries" begin
        grid = bslLD.Grid(
            [0.0, 0.0, 0.0, -4.0, -4.0, -4.0],
            [2π, 3.0, 5.0, 4.0, 4.0, 4.0],
            [8, 6, 5, 9, 8, 7],
            3,
            1.0,
            3,
        )
        sp = _mc_species(grid, 2)
        f = Array(sp.dist.data)
        dv = prod(grid.delta[4:6])
        v = [
            reshape(
                collect(grid.vaxes[a]),
                ntuple(k -> k == 3 + a ? length(grid.vaxes[a]) : 1, 6),
            ) for a = 1:3
        ]
        J = bslLD.compute_current(sp.dist, grid)
        for a = 1:3
            ref = dropdims(sum(f .* v[a]; dims = (4, 5, 6)); dims = (4, 5, 6)) .* dv
            scale = maximum(sum(abs.(f .* v[a]); dims = (4, 5, 6))) * dv     # J_a nearly cancels: round-off of the terms
            @test maximum(abs, Array(J[a].data) .- ref) < 1e-14 * scale
        end
        Pi = bslLD.compute_momentum_tensor(sp.dist, grid)
        for a = 1:3, b = 1:3
            ref = dropdims(sum(f .* v[a] .* v[b]; dims = (4, 5, 6)); dims = (4, 5, 6)) .* dv
            scale = maximum(sum(abs.(f .* v[a] .* v[b]); dims = (4, 5, 6))) * dv
            @test maximum(abs, Array(Pi[a, b].data) .- ref) < 1e-14 * scale
        end
    end

    @testset "padded E×B bracket in v batches = all of f (the last batch overlaps)" begin
        grid = bslLD.Grid(
            [0.0, 0.0, 0.0, -4.0],
            [2π, 3.0, 5.0, 4.0],
            [12, 10, 4, 10],
            3,
            1.0,
            3,
        )
        x, y = collect(grid.xaxes[1]), collect(grid.xaxes[2])
        φ = bslLD.ScalarField(
            bslLD.backend_array([
                0.1sin(x[i] + 0.3z) * cos(2π * y[j] / 3) + 0.05cos(2x[i]) for
                i in eachindex(x), j in eachindex(y), z = 1:4
            ]),
        )
        res = map((1, 4, 11)) do nb
            sp = _mc_species(grid, 3)
            bslLD.exb_rk4!(sp.dist, φ, grid, 0.3; dealias = bslLD.Padded(batches = nb))
            a = Array(sp.dist.data)
            bslLD.release_advection_buffers!(sp.dist)
            a
        end
        @test maximum(abs, res[2] .- res[1]) < 1e-13 * maximum(abs, res[1])
        @test maximum(abs, res[3] .- res[1]) < 1e-13 * maximum(abs, res[1])
        @test maximum(abs, res[1] .- Array(_mc_species(grid, 3).dist.data)) > 1e-4
    end
end
