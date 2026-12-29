# The tiled Lagrange sweeps and the general (one thread per point) sweep must agree bit for bit,
# and the general sweep with walls must match a plain-loop reference (to rounding: FMA on GPU).
using Test
import bslLD

@testset "Lagrange sweep kernels are bit-identical" begin
    # rough, non-smooth input: a bad stencil index would show up immediately
    function rough!(f, seed)
        for (k, i) in enumerate(eachindex(f.data))
            f.data[i] = 1 + 0.5 * sin(1.7 * k + seed) + 0.25 * cos(0.37 * k * seed)
        end
        return f
    end

    function run_sweeps(tiled, grid, nv, W, bc; vsweep = true, xdirs = 1:length(grid.xaxes))
        simTime = bslLD.SimulationTime(0.21, 0.21)
        method = bslLD.Lagrange(W)
        sp = rough!(bslLD.Distribution(grid, 0.0; method), 1.0)
        plan = bslLD._get_plan(sp.dist, grid)
        ctxs = [bslLD._x_context(sp, grid, simTime, d, plan) for d in xdirs]
        bcs = Iterators.repeated(bc)
        @test all(c -> bslLD._tiled(c, Val(W), bc, Float64), ctxs)   # the tiled path is exercised
        bslLD._advect!(sp.dist, plan, method, bcs, ctxs, xdirs; tiled)
        if vsweep
            n = size(sp.data)[xdirs]
            e = bslLD.VectorField([
                0.3 .+ 0.1 .* sin.(1:prod(n)) |> x -> reshape(x, n) for _ = 1:nv
            ])
            vctxs = [bslLD._v_context(sp, grid, simTime, e, d, plan) for d = 1:nv]
            bslLD._advect!(
                sp.dist,
                plan,
                method,
                bcs,
                vctxs,
                length(xdirs) .+ (1:nv);
                tiled,
            )
        end
        return copy(sp.data)
    end

    @testset "periodic, $(nx)D$(nv)V, W=$W" for (nx, nv) in ((1, 1), (1, 2), (2, 2)),
        W in (4, 8)

        eta_min = vcat(fill(0.0, nx), fill(-2.0, nv))
        eta_max = vcat(fill(2pi, nx), fill(2.0, nv))
        counts = vcat(fill(12, nx), fill(10, nv))
        grid = bslLD.Grid(eta_min, eta_max, counts, nx)
        bc = bslLD.Periodic()
        @test run_sweeps(true, grid, nv, W, bc) == run_sweeps(false, grid, nv, W, bc)
    end

    @testset "point-mirror walls, W=$W" for W in (4, 8)
        grid = bslLD.Grid(
            [0.0, 0.0, -1.5, -1.5],
            [2pi, 2pi, 1.5, 1.5],
            [16, 6, 6, 6],
            2,
            1.0,
            3;
            boundary = (bslLD.PointMirror(), bslLD.Periodic()),
        )
        bc = bslLD.PointMirror()
        run(tiled) = run_sweeps(tiled, grid, 2, W, bc; vsweep = false, xdirs = 1:1)
        @test run(true) == run(false)
    end

    # The sweep with walls in plain loops: the wall nodes averaged with their images, node fold about 1 and n, reflected
    # nodes taken from the partner line at (−x2, −v⊥); same weights and summation order as the kernels. Both velocity axes
    # are perpendicular to b̂.
    function mirror_reference(src, ctx, W)
        sx, sv = ctx.sizes_x, ctx.sizes_v
        n = sx[1]
        image(i, j, v) = src[i, mod(1-j, sx[2])+1, (sv .+ 1 .- v)...]
        node(i, j, v) =
            i < 1 ? image(2 - i, j, v) :
            i > n ? image(2n - i, j, v) :
            i in (1, n) ? (src[i, j, v...] + image(i, j, v)) / 2 : src[i, j, v...]
        out = similar(src)
        for I in CartesianIndices(src)
            i, j, v = I[1], I[2], (I[3], I[4])
            cells, alpha = bslLD.shift_split(bslLD._shift_cells(ctx, (i, j), v))
            w = bslLD.lagrange_weights(Val(W), alpha, eltype(src))
            out[I] = sum(w[m] * node(i - cells - W ÷ 2 - 1 + m, j, v) for m = 1:W)
        end
        return out
    end

    @testset "general sweep with walls against a plain-loop reference, W=$W" for W in (4, 8)
        # 2D2V, shifts up to ~5 cells so that stencils reach deep into the reflected halo
        grid = bslLD.Grid(
            [0.0, 0.0, -1.5, -1.5],
            [2pi, 2pi, 1.5, 1.5],
            [14, 12, 6, 6],
            2,
            1.0,
            3;
            boundary = (bslLD.PointMirror(), bslLD.Periodic()),
        )
        sp = rough!(bslLD.Distribution(grid, 0.0; method = bslLD.Lagrange(W)), 2.0)
        plan = bslLD._get_plan(sp.dist, grid)
        ctx = bslLD._x_context(sp, grid, bslLD.SimulationTime(1.2, 1.2), 1, plan)
        @test bslLD._mirror_shift_bound(ctx) > 3
        # host reference; on GPU backends FMA contraction changes the last bit, so compare with
        # a tolerance (a wrong halo node would give O(1) differences, the sweep changes f by ~1)
        ref = mirror_reference(Array(sp.data), bslLD.Adapt.adapt(Array, ctx), W)   # host copies
        src = copy(sp.data)
        dst = similar(src)
        bslLD._lagrange_sweep!(dst, src, ctx, Val(W), bslLD.PointMirror(), plan, false)
        @test isapprox(Array(dst), ref; rtol = 1e-13)
    end

    @testset "tiles respect the 48 KiB shared-memory limit" begin
        # 32 lines of (n + W) Float64 values plus one Int cell shift each
        @test bslLD._tile_fits(Float64, 183, 8)
        @test !bslLD._tile_fits(Float64, 184, 8)
        @test bslLD._tile_fits(Float32, 360, 8)
    end
end
