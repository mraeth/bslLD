# The chunked paths equal the unchunked ones to round-off and hold the smaller buffers: the Fourier sweeps
# (`Fourier(chunks = n)`), the padded E×B bracket (`Padded(chunks = n)`) and the velocity moments as one matrix product; and
# the permuted-copy FFT fallback equals the direct plans. Runs on the active backend (the CPU in the suite; `use_cuda!()` or
# `use_amdgpu!()` before including it on a GPU).
using Test
include("fixtures.jl")

@testset "memory chunks" begin
    function sweep!(sp, grid, nx, nv = nx)
        t = kinetic_time()
        bslLD.advectV!(sp, grid, t, kinetic_E(grid); method = bslLD.Fourier(chunks = nv))
        bslLD.advectX!(sp, grid, t; method = bslLD.Fourier(chunks = nx))
    end

    @testset "Fourier sweeps in chunks = all of f" begin
        for grid in kinetic_grids()
            res = map((1, 3, 8)) do nc
                sp = kinetic_species(grid)
                sweep!(sp, grid, nc)
                buf = bslLD._get_plan(sp.dist, grid).buffers[(:sweepbuf, nc)]
                @test length(buf) <= length(sp.dist.data) * (nc == 8 ? 1 / 4 : 1)
                a = Array(sp.dist.data)
                bslLD.release_advection_buffers!(sp.dist)
                a
            end
            @test maximum(abs, res[2] .- res[1]) < 1e-13 * maximum(abs, res[1])
            @test maximum(abs, res[3] .- res[1]) < 1e-13 * maximum(abs, res[1])
            @test maximum(abs, res[1] .- Array(kinetic_species(grid).dist.data)) > 1e-3    # the sweeps did something
        end
        # the chunk axis is the longest other axis of the same kind
        @test bslLD._sweep_chunking((450, 56, 4, 24, 24, 16), 3, 1, 8) == (2, 7)
        @test bslLD._sweep_chunking((450, 56, 4, 24, 24, 16), 3, 4, 8) == (5, 3)
        @test bslLD._sweep_chunking((450, 1, 1, 24), 3, 1, 8) == (4, 24)
    end

    @testset "buffers: kept when x and v use different chunk counts, freed on release" begin
        grid = first(kinetic_grids())
        sp = kinetic_species(grid)
        sweep!(sp, grid, 8, 1)
        bslLD.exb_rk4!(sp.dist, kinetic_φ(grid), grid, 0.1; dealias = bslLD.Collocation())
        buffers = bslLD._get_plan(sp.dist, grid).buffers
        @test haskey(buffers, :exb)
        held = copy(buffers)
        sweep!(sp, grid, 8, 1)
        @test keys(buffers) == keys(held) && all(buffers[k] === held[k] for k in keys(held))
        bslLD.release_advection_buffers!(sp.dist)
        @test !haskey(bslLD._plan_cache, sp.dist.data)
    end

    @testset "ion moment pass in blocks of x points = the plain sums" begin
        grid = first(kinetic_grids())
        sp = kinetic_species(grid)
        mons, phase = bslLD._ep_monomials(3), 0.3
        f, w = Array(sp.dist.data), collect.(grid.vaxes)
        nx = length(f) ÷ prod(length.(w))
        @test nx > bslLD._EP_CHUNKS                         # several blocks
        Ru = bslLD.R(grid.Bdir, -bslLD.gyro_angle(sp, phase))
        u = [Ru * [a, b, c] for a in w[1], b in w[2], c in w[3]]
        f2 = reshape(f, nx, :)
        ref = reduce(hcat, [f2 * vec(map(q -> prod(q .^ α), u)) for α in mons])
        ref .*= prod(grid.delta[(end-2):end])
        out = Array(bslLD._ep_moments(sp, grid, phase, mons))
        @test maximum(abs, out .- ref) < 1e-12 * maximum(abs, ref)
    end

    @testset "permuted-copy FFT fallback = direct plans (one buffer shared by all axes)" begin
        buf0 = bslLD.backend_array(
            reshape(ComplexF64[sin(0.7i) + 1im * cos(0.3i^1.2) for i = 1:120], 5, 4, 6),
        )
        shared = Ref{Any}(nothing)
        permuted = [bslLD._permuted_plans(buf0, d, shared) for d = 1:3]
        for d = 1:3
            direct = (
                bslLD.FFTW.plan_fft!(similar(buf0), d),
                bslLD.FFTW.plan_bfft!(similar(buf0), d),
            )
            for (p, q) in zip(permuted[d], direct)
                a, b = copy(buf0), copy(buf0)
                p * a
                q * b
                @test maximum(abs, Array(a) .- Array(b)) < 1e-13 * maximum(abs, Array(b))
            end
        end
    end

    @testset "velocity moments = broadcast sums, without f-sized temporaries" begin
        grid = last(kinetic_grids())
        sp = kinetic_species(grid; seed = 2)
        f = Array(sp.dist.data)
        dv = prod(grid.delta[4:6])
        v = [
            reshape(collect(grid.vaxes[a]), ntuple(k -> k == 3 + a ? Colon() : 1, 6))
            for a = 1:3
        ]
        moment(w) = dropdims(sum(f .* w; dims = (4, 5, 6)); dims = (4, 5, 6)) .* dv
        scale(w) = maximum(moment(abs.(w)))                 # J nearly cancels: round-off of the terms
        J, Π = [moment(v[a]) for a = 1:3], [moment(v[a] .* v[b]) for a = 1:3, b = 1:3]
        sJ, sΠ = maximum(scale, v), maximum(scale(v[a] .* v[b]) for a = 1:3, b = 1:3)
        # phase = nothing: unrotated; otherwise Rot J and Rot Π Rotᵀ
        for phase in (nothing, 0.7)
            args = phase === nothing ? (sp.dist, grid) : (sp, grid, phase)
            Rot =
                phase === nothing ? [a == b ? 1.0 : 0.0 for a = 1:3, b = 1:3] :
                bslLD.R(3, -bslLD.gyro_angle(sp, phase))
            Jc, Πc = bslLD.compute_current(args...), bslLD.compute_momentum_tensor(args...)
            for a = 1:3
                ref = sum(Rot[a, c] .* J[c] for c = 1:3)
                @test maximum(abs, Array(Jc[a].data) .- ref) < 1e-14 * sJ
            end
            for a = 1:3, b = 1:3
                ref = sum(Rot[a, c] * Rot[b, d] .* Π[c, d] for c = 1:3, d = 1:3)
                @test maximum(abs, Array(Πc[a, b].data) .- ref) < 1e-14 * sΠ
            end
        end
        @test @allocated(bslLD.compute_current(sp.dist, grid)) < sizeof(f) / 4
        @test @allocated(bslLD.compute_momentum_tensor(sp.dist, grid)) < sizeof(f) / 4
    end

    @testset "padded E×B bracket in v chunks = all of f (the last chunk overlaps)" begin
        grid = kinetic_grid([12, 10, 4, 10], 3)
        res = map((1, 4, 11)) do nc
            sp = kinetic_species(grid; seed = 3)
            bslLD.exb_rk4!(
                sp.dist,
                kinetic_φ(grid),
                grid,
                0.3;
                dealias = bslLD.Padded(chunks = nc),
            )
            a = Array(sp.dist.data)
            bslLD.release_advection_buffers!(sp.dist)
            a
        end
        @test maximum(abs, res[2] .- res[1]) < 1e-13 * maximum(abs, res[1])
        @test maximum(abs, res[3] .- res[1]) < 1e-13 * maximum(abs, res[1])
        @test maximum(abs, res[1] .- Array(kinetic_species(grid; seed = 3).dist.data)) >
              1e-4
        @test_throws ArgumentError bslLD.Padded(0)
        @test_throws ArgumentError bslLD.Fourier(0)
    end
end
