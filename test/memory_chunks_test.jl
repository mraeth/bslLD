# The memory-saving chunked paths (plans/ion-grid-hybrid.md M1–M4 of the implicit_electrons project) equal the unchunked
# ones to round-off: the Fourier sweeps in chunks (FOURIER_SWEEP_CHUNKS), the velocity moments as one matrix product, the
# padded E×B bracket in batches along v (PADDED_BRACKET_BATCHES) and the predictor moment pass in x chunks
# (MOMENT_PASS_CHUNKS). Runs on the active backend (the CPU in the suite; `use_cuda!()`/`use_amdgpu!()` before including it
# on a GPU).
using Test

function _mc_species(grid, seed)
    dims = Tuple(length.((grid.xaxes..., grid.vaxes...)))
    sp = bslLD.Distribution(grid, 0.01)
    r = [sin(0.37i + 0.11seed) for i in 1:prod(dims)]
    sp.dist.data .= bslLD.backend_array(reshape(1 .+ 0.3 .* r, dims))
    return sp
end

@testset "memory chunks (M1–M4)" begin
    @testset "M1 Fourier sweeps in chunks = all of f" begin
        for (lo, hi, N, nx) in (([0.0, 0.0, -4.0, -4.0, -4.0], [2π, 3.0, 4.0, 4.0, 4.0], [12, 6, 9, 8, 7], 2),
                                ([0.0, 0.0, 0.0, -4.0, -4.0, -4.0], [2π, 3.0, 5.0, 4.0, 4.0, 4.0], [8, 6, 5, 9, 8, 7], 3))
            grid = bslLD.Grid(lo, hi, N, nx, 1.0, 3)
            dims = Tuple(length.((grid.xaxes..., grid.vaxes...)))
            t = bslLD.SimulationTime(0.05, 0.05)
            t.phase = 0.7
            x = collect(grid.xaxes[1])
            E = bslLD.VectorField([bslLD.ScalarField(bslLD.backend_array(
                     reshape([0.15i + 0.1sin(x[a]) + 0.01b for a in 1:dims[1], b in 1:prod(dims[2:nx])], dims[1:nx])))
                     for i in 1:3])
            res = map((1, 3, 8)) do nc
                bslLD.FOURIER_SWEEP_CHUNKS[] = nc
                sp = _mc_species(grid, 1)
                bslLD.advectV!(sp, grid, t, E)
                bslLD.advectX!(sp, grid, t)
                a = Array(sp.dist.data)
                bslLD.release_advection_buffers!(sp.dist)
                a
            end
            bslLD.FOURIER_SWEEP_CHUNKS[] = 8
            @test maximum(abs, res[2] .- res[1]) < 1e-13 * maximum(abs, res[1])
            @test maximum(abs, res[3] .- res[1]) < 1e-13 * maximum(abs, res[1])
            @test maximum(abs, res[1] .- Array(_mc_species(grid, 1).dist.data)) > 1e-3    # the sweeps did something
        end
    end

    @testset "M2 velocity moments without f-sized temporaries" begin
        grid = bslLD.Grid([0.0, 0.0, 0.0, -4.0, -4.0, -4.0], [2π, 3.0, 5.0, 4.0, 4.0, 4.0], [8, 6, 5, 9, 8, 7], 3, 1.0, 3)
        sp = _mc_species(grid, 2)
        f = Array(sp.dist.data)
        dv = prod(grid.delta[4:6])
        v = [reshape(collect(grid.vaxes[a]), ntuple(k -> k == 3 + a ? length(grid.vaxes[a]) : 1, 6)) for a in 1:3]
        J = bslLD.compute_current(sp.dist, grid)
        for a in 1:3
            ref = dropdims(sum(f .* v[a]; dims = (4, 5, 6)); dims = (4, 5, 6)) .* dv
            scale = maximum(sum(abs.(f .* v[a]); dims = (4, 5, 6))) * dv     # J_a nearly cancels: round-off of the terms
            @test maximum(abs, Array(J[a].data) .- ref) < 1e-14 * scale
        end
        Pi = bslLD.compute_momentum_tensor(sp.dist, grid)
        for a in 1:3, b in 1:3
            ref = dropdims(sum(f .* v[a] .* v[b]; dims = (4, 5, 6)); dims = (4, 5, 6)) .* dv
            scale = maximum(sum(abs.(f .* v[a] .* v[b]); dims = (4, 5, 6))) * dv
            @test maximum(abs, Array(Pi[a, b].data) .- ref) < 1e-14 * scale
        end
    end

    @testset "M3 padded E×B bracket in v batches = all of f" begin
        grid = bslLD.Grid([0.0, 0.0, 0.0, -4.0], [2π, 3.0, 5.0, 4.0], [12, 10, 4, 11], 3, 1.0, 3)
        x, y = collect(grid.xaxes[1]), collect(grid.xaxes[2])
        φ = bslLD.ScalarField(bslLD.backend_array([0.1sin(x[i] + 0.3z) * cos(2π * y[j] / 3) + 0.05cos(2x[i])
                                                  for i in eachindex(x), j in eachindex(y), z in 1:4]))
        res = map((1, 4, 11)) do nb
            bslLD.PADDED_BRACKET_BATCHES[] = nb
            sp = _mc_species(grid, 3)
            bslLD.exb_rk4!(sp.dist, φ, grid, 0.3; dealias = :pad)
            a = Array(sp.dist.data)
            bslLD.release_pad_buffers!(sp.dist.data)
            a
        end
        bslLD.PADDED_BRACKET_BATCHES[] = 8
        @test maximum(abs, res[2] .- res[1]) < 1e-13 * maximum(abs, res[1])
        @test maximum(abs, res[3] .- res[1]) < 1e-13 * maximum(abs, res[1])
        @test maximum(abs, res[1] .- Array(_mc_species(grid, 3).dist.data)) > 1e-4
    end

    @testset "M4 predictor moment pass in x chunks = all x" begin
        grid = bslLD.Grid([0.0, 0.0, 0.0, -4.0, -4.0, -4.0], [2π, 3.0, 5.0, 4.0, 4.0, 4.0], [7, 6, 5, 9, 8, 7], 3, 1.0, 3)
        sp = _mc_species(grid, 4)
        mons = [(p, q, r) for p in 0:2 for q in 0:2 for r in 0:3 if p + q + r <= 3]
        res = map((1, 4, 7, 1000)) do nc
            bslLD.MOMENT_PASS_CHUNKS[] = nc
            Array(bslLD._ep_moments_packed(sp, grid, 0.4, mons))
        end
        bslLD.MOMENT_PASS_CHUNKS[] = 8
        for k in 2:4
            @test res[k] == res[1]                              # pointwise in x: the same operations
        end
    end
end
