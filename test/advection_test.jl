cartesian_test_cases() = ((1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (3, 1))

all_axes(grid) = (grid.xaxes..., grid.vaxes...)

function cartesian_grid(nx::Int, nv::Int)
    eta_min = vcat(fill(0.0, nx), fill(-1.5, nv))
    eta_max = vcat(fill(2pi, nx), fill(1.5, nv))
    counts = vcat(fill(8, nx), fill(6, nv))
    return bslLD.Grid(eta_min, eta_max, counts, nx)
end

advection_time() = bslLD.SimulationTime(0.05, 0.05)

function advection_seed_data(grid)
    nx = length(grid.xaxes)
    nv = length(grid.vaxes)
    dims = Tuple(length.(all_axes(grid)))

    return Float64[
        sum(0.1 * dir * sin(2pi * (idx[dir] - 1) / dims[dir]) for dir = 1:nx) +
        sum(0.2 * dir * cos(2pi * (idx[nx+dir] - 1) / dims[nx+dir]) for dir = 1:nv) for
        idx in CartesianIndices(dims)
    ]
end

function expected_after_advect_x(grid, simTime; vth = 1.0)
    nx = length(grid.xaxes)
    nv = length(grid.vaxes)
    dims = Tuple(length.(all_axes(grid)))
    expected = Array{Float64}(undef, dims...)

    for idx in CartesianIndices(expected)
        shift_sum = 0.0
        for dir = 1:nx
            shift =
                dir <= nv ?
                simTime.dt * simTime.fraction_dt * vth * grid.vaxes[dir][idx[nx+dir]] /
                grid.delta[dir] : 0.0
            shift_sum += 0.1 * dir * sin(2pi * ((idx[dir] - 1) - shift) / dims[dir])
        end

        velocity_sum =
            sum(0.2 * dir * cos(2pi * (idx[nx+dir] - 1) / dims[nx+dir]) for dir = 1:nv)

        expected[idx] = shift_sum + velocity_sum
    end

    return expected
end

function constant_electric_field(grid)
    dims = Tuple(length.(grid.xaxes))
    nv = length(grid.vaxes)

    return bslLD.VectorField([fill(0.15 * dir, dims) for dir = 1:nv])
end

function expected_after_advect_v(grid, simTime, e_field; electric_scale = 1.0)
    nx = length(grid.xaxes)
    nv = length(grid.vaxes)
    dims = Tuple(length.(all_axes(grid)))
    field_strengths = [component.data[begin] for component in e_field]
    expected = Array{Float64}(undef, dims...)

    for idx in CartesianIndices(expected)
        spatial_sum = sum(0.1 * dir * sin(2pi * (idx[dir] - 1) / dims[dir]) for dir = 1:nx)

        shift_sum = 0.0
        for dir = 1:nv
            shift =
                simTime.dt * simTime.fraction_dt * electric_scale * field_strengths[dir] /
                grid.delta[nx+dir]
            shift_sum += 0.2 * dir * cos(2pi * ((idx[nx+dir] - 1) - shift) / dims[nx+dir])
        end

        expected[idx] = spatial_sum + shift_sum
    end

    return expected
end

@testset "Advection" begin
    bslLD.set_execution_space!(exec = bslLD.backend())

    @testset "Cartesian ndmv exactness" begin
        for (nx, nv) in cartesian_test_cases()
            @testset "$(nx)d$(nv)v" begin
                grid = cartesian_grid(nx, nv)
                simTime = advection_time()
                initial = advection_seed_data(grid)

                f_x = bslLD.Distribution(grid, 0.01)
                f_x.data .= initial
                expected_x = expected_after_advect_x(grid, simTime)
                initial_mass_x = sum(f_x.data)
                bslLD.advectX!(f_x, grid, simTime)

                @test size(f_x.data) == Tuple(length.(all_axes(grid)))
                @test all(isfinite, f_x.data)
                @test maximum(abs.(f_x.data .- expected_x)) < 1e-10
                @test abs(sum(f_x.data) - initial_mass_x) <
                      1e-10 * max(abs(initial_mass_x), 1.0)

                f_v = bslLD.Distribution(grid, 0.01)
                f_v.data .= initial
                e_field = constant_electric_field(grid)
                expected_v = expected_after_advect_v(grid, simTime, e_field)
                initial_mass_v = sum(f_v.data)
                bslLD.advectV!(f_v, grid, simTime, e_field)

                @test size(f_v.data) == Tuple(length.(all_axes(grid)))
                @test all(isfinite, f_v.data)
                @test maximum(abs.(f_v.data .- expected_v)) < 1e-10
                @test abs(sum(f_v.data) - initial_mass_v) <
                      1e-10 * max(abs(initial_mass_v), 1.0)
            end
        end
    end

    @testset "Species-scaled Cartesian advection" begin
        grid = cartesian_grid(1, 1)
        simTime = advection_time()
        initial = advection_seed_data(grid)
        species_m = 4.0
        species_q = -3.0

        f_x = bslLD.Distribution(grid, 0.01; m = species_m, q = species_q)
        f_x.data .= initial
        expected_x = expected_after_advect_x(grid, simTime; vth = inv(sqrt(species_m)))
        bslLD.advectX!(f_x, grid, simTime)

        @test maximum(abs.(f_x.data .- expected_x)) < 1e-10

        f_v = bslLD.Distribution(grid, 0.01; m = species_m, q = species_q)
        f_v.data .= initial
        e_field = constant_electric_field(grid)
        expected_v = expected_after_advect_v(
            grid,
            simTime,
            e_field;
            electric_scale = species_q / sqrt(species_m),
        )
        bslLD.advectV!(f_v, grid, simTime, e_field)

        @test maximum(abs.(f_v.data .- expected_v)) < 1e-10
    end
end

@testset "Cartesian Lagrange advection" begin
    grid = cartesian_grid(1, 1)
    simTime = bslLD.SimulationTime(0.5, 0.5)     # shift up to ~0.95 cells
    initial = advection_seed_data(grid)
    expected_x = expected_after_advect_x(grid, simTime)

    errs = map((4, 8, 16)) do W
        f = bslLD.Distribution(grid, 0.01)
        f.data .= initial
        mass0 = sum(f.data)
        bslLD.advectX!(f, grid, simTime; method = bslLD.Lagrange(W))

        @test all(isfinite, f.data)
        # constant shift per line + periodic wrap + sum(w) == 1  =>  mass is exact
        @test abs(sum(f.data) - mass0) < 1e-12 * max(abs(mass0), 1.0)
        maximum(abs, f.data .- expected_x)
    end

    @test errs[2] < errs[1]                      # higher order, smaller error
    @test errs[3] <= errs[2]
    @test errs[2] < 1e-3

    e_field = constant_electric_field(grid)
    expected_v = expected_after_advect_v(grid, simTime, e_field)
    f_v = bslLD.Distribution(grid, 0.01)
    f_v.data .= initial
    mass_v = sum(f_v.data)
    bslLD.advectV!(f_v, grid, simTime, e_field; method = bslLD.Lagrange(8))

    @test maximum(abs, f_v.data .- expected_v) < 1e-3
    @test abs(sum(f_v.data) - mass_v) < 1e-12 * max(abs(mass_v), 1.0)

    # Fourier stays the default and is bit-for-bit unchanged by the refactor
    f_default = bslLD.Distribution(grid, 0.01)
    f_default.data .= initial
    f_fourier = bslLD.Distribution(grid, 0.01)
    f_fourier.data .= initial
    bslLD.advectX!(f_default, grid, simTime)
    bslLD.advectX!(f_fourier, grid, simTime; method = bslLD.Fourier())

    @test f_default.data == f_fourier.data
    @test maximum(abs, f_default.data .- expected_x) < 1e-10

    # One velocity axis along Bdir = 2 (`vdirs`): streams x2, exact (Fourier) or to the stencil order.
    stream_err(N, method) = begin
        g = bslLD.Grid([0.0, 0.0, -1.0], [4pi, 8pi, 1.0], [N, N, 16], 2, 1.0, 2)
        sf = bslLD.ScalarField(zeros(N, N, 17))
        sp = bslLD.Species(
            1.0,
            1.0,
            bslLD.DistributionGridImpl{2,1,bslLD.Cart,typeof(sf)}(sf),
        )
        sp.dist.data .=
            [cos(z / 4 + x / 2) for x in g.xaxes[1], z in g.xaxes[2], v in g.vaxes[1]]
        t = bslLD.SimulationTime(0.3, 0.3)
        bslLD.advectX!(sp, g, t, 2; method, vdirs = (2,))
        maximum(
            abs.(
                sp.dist.data .- [
                    cos((z - 0.3v) / 4 + x / 2) for
                    x in g.xaxes[1], z in g.xaxes[2], v in g.vaxes[1]
                ],
            ),
        )
    end
    @test stream_err(8, bslLD.Fourier()) < 1e-13
    @test 30 < stream_err(16, bslLD.Lagrange(6)) / stream_err(32, bslLD.Lagrange(6)) < 80   # → 2^6

    # `vdirs = (2, 1)` on a 1d2v grid at a nonzero gyro-phase equals the identity map on swapped velocity axes
    # (covers the rotation index order, advectX! and advectV!).
    let N = 8,
        Nv = 16,
        g = bslLD.Grid([0.0, -3.0, -3.0], [2pi, 3.0, 3.0], [N, Nv, Nv], 1, 1.0, 3)

        mk(swap) = begin
            sf = bslLD.ScalarField(zeros(N, Nv + 1, Nv + 1))
            sp = bslLD.Species(
                1.0,
                1.0,
                bslLD.DistributionGridImpl{1,2,bslLD.Cart,typeof(sf)}(sf),
            )
            val(x, v1, v2) =
                exp(-(v1 - 0.4)^2 / 2 - (v2 + 0.3)^2 / 3) * (1 + 0.2 * cos(x)) * (1 + 0.3v1)
            for (i, x) in enumerate(g.xaxes[1]),
                (j, a) in enumerate(g.vaxes[1]),
                (k, b) in enumerate(g.vaxes[2])

                sp.dist.data[i, j, k] = swap ? val(x, b, a) : val(x, a, b)      # swapped: axis 1 holds direction 2
            end
            sp
        end
        e = bslLD.VectorField([
            bslLD.ScalarField([0.1cos(x + d) for x in g.xaxes[1]]) for d = 1:3
        ])
        t = bslLD.SimulationTime(0.3, 0.3)
        t.phase = 0.8
        t.fraction_dt = 0.5
        a, b = mk(true), mk(false)
        bslLD.advectX!(a, g, t; vdirs = (2, 1))
        bslLD.advectX!(b, g, t)
        @test maximum(abs, a.dist.data .- permutedims(b.dist.data, (1, 3, 2))) < 1e-12
        a, b = mk(true), mk(false)
        bslLD.advectV!(a, g, t, e; vdirs = (2, 1))
        bslLD.advectV!(b, g, t, e)
        @test maximum(abs, a.dist.data .- permutedims(b.dist.data, (1, 3, 2))) < 1e-12
        # validation
        for bad in ((1,), (1, 1), (1, 4), [1, 2], (0, 2))
            @test_throws ArgumentError bslLD.advectX!(mk(false), g, t; vdirs = bad)
            @test_throws ArgumentError bslLD.advectV!(mk(false), g, t, e; vdirs = bad)
        end
    end

    @test bslLD.Lagrange(8) === bslLD.Lagrange{8}()
    @test_throws ArgumentError bslLD.Lagrange(7)
    @test_throws ArgumentError bslLD.Lagrange(0)
end

@testset "Mirror boundary conditions" begin
    nx, nvx = 16, 6
    grid = bslLD.Grid([0.0, -1.5, -1.5], [2pi, 1.5, 1.5], [nx, nvx, nvx], 1)
    simTime = bslLD.SimulationTime(0.3, 0.3)
    nv1, nv2 = length.(grid.vaxes)          # v axes include both endpoints
    walls = (; boundary = bslLD.Mirror(), method = bslLD.Lagrange(8))

    function seed(fun)
        f = bslLD.Distribution(grid, 0.01; walls...)
        for ix = 1:nx, j1 = 1:nv1, j2 = 1:nv2
            f.data[ix, j1, j2] =
                fun(grid.xaxes[1][ix], grid.vaxes[1][j1], grid.vaxes[2][j2])
        end
        return f
    end
    # mass of a node-centred reflecting domain: half weight on the mirror nodes
    trapz(d) = sum(d) - (sum(@view d[1, :, :]) + sum(@view d[end, :, :])) / 2

    @testset "reflection with velocity flip is exact" begin
        # uniform in x and even in both velocity components: every stencil, halo
        # included, sees the same value, so the mirror must be a no-op
        f = seed((x, v1, v2) -> exp(-(v1^2 + v2^2) / 2))
        before = copy(f.data)
        bslLD.advectX!(f, grid, simTime)
        @test maximum(abs, f.data .- before) < 1e-15
    end

    @testset "mirror acts only near the wall" begin
        # odd in v2: the reflected halo carries the opposite sign, so the wall
        # region changes while the interior stays a plain periodic-free shift
        f = seed((x, v1, v2) -> v2 * exp(-(v1^2 + v2^2) / 2))
        before = copy(f.data)
        bslLD.advectX!(f, grid, simTime)
        delta = abs.(f.data .- before)
        @test maximum(delta) > 0.1                      # the wall reacts
        @test maximum(delta[7:10, :, :]) < 1e-15        # the interior does not
    end

    @testset "mass is conserved in the reflecting-domain norm" begin
        f = seed((x, v1, v2) -> (1 + 0.3sin(x)) * exp(-(v1^2 + v2^2) / 2) * (1 + 0.2v1))
        m_plain, m_trapz = sum(f.data), trapz(f.data)
        for _ = 1:20
            bslLD.advectX!(f, grid, simTime)
        end
        @test abs(trapz(f.data) - m_trapz) < 1e-13 * abs(m_trapz)
        # the plain sum over-weights the two mirror nodes and drifts at O(h^2)
        @test abs(sum(f.data) - m_plain) > 1e-6 * abs(m_plain)
    end

    @testset "boundary nodes are symmetrised" begin
        f = seed((x, v1, v2) -> (1 + 0.3sin(x)) * exp(-(v1^2 + v2^2) / 2) * (1 + 0.2v1))
        before = copy(f.data)
        still = bslLD.SimulationTime(1.0, 1.0)          # no shift: symmetrise only
        still.dt = 0.0                                  # (dt = 0 up front divides by zero)
        bslLD.advectX!(f, grid, still)
        for i in (1, nx), j1 = 1:nv1, j2 = 1:nv2
            @test f.data[i, j1, j2] ≈
                  (before[i, j1, j2] + before[i, nv1+1-j1, nv2+1-j2]) / 2
        end
        @test f.data[2:(end-1), :, :] ≈ before[2:(end-1), :, :]
    end

    @testset "the flipped velocity components follow vdirs" begin
        # B along y (Bdir = 2), wall normal x: the mirror flips the components perpendicular to B only.
        # With axis 1 holding direction 2 (`vdirs = (2, 1)`) the flip moves from axis 2 to axis 1, so the
        # result equals the default map on swapped velocity axes.
        gB = bslLD.Grid([0.0, -1.5, -1.5], [2pi, 1.5, 1.5], [nx, nvx, nvx], 1, 1.0, 2)
        val(x, v1, v2) =
            (1 + 0.3sin(x)) * exp(-(v1^2 + v2^2) / 2) * (1 + 0.2v1 + 0.4v2 + 0.1v1 * v2^2)
        function mk(swap)
            f = bslLD.Distribution(gB, 0.01; walls...)
            for ix = 1:nx, j1 = 1:nv1, j2 = 1:nv2
                w1, w2 = gB.vaxes[1][j1], gB.vaxes[2][j2]
                f.data[ix, j1, j2] =
                    swap ? val(gB.xaxes[1][ix], w2, w1) : val(gB.xaxes[1][ix], w1, w2)
            end
            return f
        end
        a, b = mk(true), mk(false)
        bslLD.advectX!(a, gB, simTime; vdirs = (2, 1))
        bslLD.advectX!(b, gB, simTime)
        @test maximum(abs, a.data .- permutedims(b.data, (1, 3, 2))) < 1e-12
        # the test is not vacuous: the wall acts, and the flip of one component differs from the flip of both
        # (the default map on the same data without the swap gives another result)
        c = mk(true)
        bslLD.advectX!(c, gB, simTime)
        @test maximum(abs, c.data .- a.data) > 1e-3
        @test maximum(abs, b.data .- mk(false).data) > 1e-3
    end

    @testset "rejected combinations" begin
        f = seed((x, v1, v2) -> 1.0)
        e_field = bslLD.VectorField([fill(0.1, nx) for _ = 1:2])
        @test_throws ArgumentError bslLD.advectX!(
            f,
            grid,
            simTime;
            method = bslLD.Fourier(),
        )
        @test_throws ArgumentError bslLD.Kinetic(f.dist; boundary = bslLD.Mirror())
        # the boundary belongs to the model: the advectors take none
        @test_throws MethodError bslLD.advectX!(f, grid, simTime; boundary = bslLD.Mirror())
        @test_throws MethodError bslLD.advectV!(
            f,
            grid,
            simTime,
            e_field;
            boundary = bslLD.Mirror(),
        )

        # a velocity axis that is not symmetric about zero cannot pair v with -v
        skew = bslLD.Grid([0.0, -1.0, -1.5], [2pi, 2.0, 1.5], [nx, nvx, nvx], 1)
        g = bslLD.Distribution(skew, 0.01; walls...)
        @test_throws ArgumentError bslLD.advectX!(g, skew, simTime)
    end

    @testset "one boundary per direction: Mirror() in x1, periodic x2" begin
        g2 = bslLD.Grid([0.0, 0.0, -1.5, -1.5], [2pi, 2pi, 1.5, 1.5], [12, 10, 6, 6], 2)
        make(b) = (
            f = bslLD.Distribution(g2, 0.0; boundary = b, method = bslLD.Lagrange(4));
            f.data .= bslLD.backend_array([
                1 + 0.5sin(1.7k) + 0.25cos(0.37k) for k in LinearIndices(f.data)
            ]);
            f
        )
        M, P = bslLD.Mirror(), bslLD.Periodic()
        a, b, c = make((M, P)), make((M, M)), make((P, P))
        bslLD.advectX!(a, g2, simTime)
        bslLD.advectX!(b, g2, simTime, 1)               # x1 with Mirror(), then x2 periodic
        x1 = copy(b.data)
        c.data .= x1
        bslLD.advectX!(c, g2, simTime, 2)
        @test a.data == c.data
        bslLD.advectX!(b, g2, simTime, 2)
        @test maximum(abs, a.data .- b.data) > 1e-3
    end
end
