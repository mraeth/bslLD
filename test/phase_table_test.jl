# The table-based phase multiply of the Fourier sweeps (`_phase_table`, `_apply_phase!`) equals the per-element kernel
# (`spectral_multiply_kernel!` with `ctx(i)`) for every x and v axis, with a rotation (phase ≠ 0) and an electric field that varies
# in x. Runs on the active backend (the CPU in the suite; `use_cuda!()`/`use_amdgpu!()` before including it on a GPU).
using Test

table_multiply(buf, ctx) = bslLD._apply_phase!(buf, bslLD._phase_table(ctx), ctx)
reference_multiply(buf, ctx) = (
    bslLD.spectral_multiply_kernel!(bslLD.get_backend(buf))(
        buf,
        ctx;
        ndrange = length(buf),
    );
    buf
)

@testset "Fourier sweep: phase table = per-element multiply" begin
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
        sp = bslLD.Distribution(grid, 0.01)                      # a kinetic Species
        plan = bslLD._get_plan(sp.dist, grid)
        t = bslLD.SimulationTime(0.05, 0.05)
        t.phase = 0.7
        x = collect(grid.xaxes[1])
        E = bslLD.VectorField([
            bslLD.ScalarField(
                bslLD.backend_array(
                    [
                        0.15 * i + 0.1sin(x[a]) + 0.01b for
                        a = 1:dims[1], b = 1:prod(dims[2:nx])
                    ] |> m -> reshape(m, dims[1:nx]),
                ),
            ) for i = 1:3
        ])
        buf0 = bslLD.backend_array(rand(ComplexF64, dims...))
        for (kind, ctxs) in (
            ("x", [bslLD._x_context(sp, grid, t, d, plan) for d = 1:nx]),
            ("v", [bslLD._v_context(sp, grid, t, E, d, plan) for d = 1:3]),
        )
            for (d, ctx) in enumerate(ctxs)
                a = table_multiply(copy(buf0), ctx)
                b = reference_multiply(copy(buf0), ctx)
                @test maximum(abs, Array(a) .- Array(b)) < 1e-13
            end
        end
    end
end
