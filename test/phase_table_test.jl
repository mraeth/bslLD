# The table-based phase multiply of the Fourier sweeps (`_phase_table`, `_apply_phase!`) equals the phase factor written
# out per element, for every x and v axis, with a rotation (phase ≠ 0) and an electric field that varies in x.
using Test
include("fixtures.jl")

# exp(−i Δt k·shift) at the node (ix, iv), from the entries of the sweep context.
function reference_phase(ctx::bslLD.XShiftContext, ix, iv)
    shift = ctx.vth * sum(Array(ctx.vaxes[d])[iv[d]] * ctx.rot[d] for d in eachindex(iv))
    return cis(-ctx.dt * Array(ctx.k)[ix[ctx.dir]] * shift)
end
function reference_phase(ctx::bslLD.VShiftContext, ix, iv)
    shift =
        ctx.electric_scale *
        sum(Array(ctx.e_components[d])[ix...] * ctx.rot[d] for d in eachindex(iv))
    return cis(-ctx.dt * Array(ctx.k)[iv[ctx.dir]] * shift)
end

@testset "Fourier sweep: phase table = per-element phase" begin
    for grid in kinetic_grids()
        nx = length(grid.xaxes)
        sp, t, E = kinetic_species(grid), kinetic_time(), kinetic_E(grid)
        plan = bslLD._get_plan(sp.dist, grid)
        dims = size(sp.dist.data)
        nodes = rand(CartesianIndices(dims), 2000)
        for ctx in (
            (bslLD._x_context(sp, grid, t, d, plan) for d = 1:nx)...,
            (bslLD._v_context(sp, grid, t, E, d, plan) for d = 1:3)...,
        )
            buf = bslLD.backend_array(ones(ComplexF64, dims))
            a = Array(bslLD._apply_phase!(buf, bslLD._phase_table(ctx), ctx))
            err(I) = abs(a[I] - reference_phase(ctx, Tuple(I)[1:nx], Tuple(I)[(nx+1):end]))
            @test maximum(err, nodes) < 1e-13
            @test maximum(abs, a .- 1) > 1e-3
        end
    end
end
