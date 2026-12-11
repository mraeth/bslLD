# The PointMirror() boundary of the x advection (boundaries.jl, advectorPointMirror.jl) and the boundary and method of
# `Kinetic`: the exact Fourier push against the closed form of free streaming, against the periodic push of the doubled box
# (Fourier and Lagrange), the species push through `Kinetic(dist; boundary = PointMirror())`, and the default `Kinetic(dist)`
# unchanged (periodic Fourier).

# 3x3v: half box [0, L] (N1 nodes, walls on nodes 1 and N1), doubled box [0, 2L) (2N1 − 2 nodes), x2 periodic with a node
# at 0, x3 periodic; v grids symmetric about 0 (Nv nodes including both ends).
function pmb_grids(; N1 = 9, Ny = 4, Nz = 4, Nv = 8, vm = 5.0, L = 12.0, Ly = 9.0, Lz = 300.0)
    Δ = L / (N1 - 1)
    lo = [0.0, 0.0, 0.0, -vm, -vm, -vm]
    gh = bslLD.Grid(lo, [L + Δ, Ly, Lz, vm, vm, vm], [N1, Ny, Nz, Nv, Nv, Nv], 3, 1.0, 3)
    gd = bslLD.Grid(lo, [2L, Ly, Lz, vm, vm, vm], [2N1 - 2, Ny, Nz, Nv, Nv, Nv], 3, 1.0, 3)
    return gh, gd, L, Ly, Lz
end
pmb_species(a; kw...) = (sf = bslLD.ScalarField(copy(a));
                         bslLD.Species(1.0, 1.0, bslLD.Kinetic(bslLD.DistributionGridImpl{3,3,bslLD.Cart,typeof(sf)}(sf); kw...)))
pmb_rel(a, b) = maximum(abs, a .- b) / maximum(abs, b)

# A point-symmetric mode, f = M(v) [1 + ε cos(k1 x + k2 y) (1 + δ cos(k3 z))] with k1 = π m1/L: invariant under
# (x, y, v⊥) → (2L − x, −y, −v⊥) and under (−x, −y, −v⊥); under free streaming with the displacement s(v) it is f(x − s(v), v).
function pmb_mode(g, L, Ly, Lz; m1 = 1, m2 = 1, s = (0.0, 0.0, 0.0), ε = 0.3, δ = 0.5)
    x, y, z, v = collect(g.xaxes[1]), collect(g.xaxes[2]), collect(g.xaxes[3]), collect(g.vaxes[1])
    k1, k2, k3 = π * m1 / L, 2π * m2 / Ly, 2π / Lz
    M = exp.(-v .^ 2 ./ 2)
    return [M[a] * M[b] * M[c] * (1 + ε * cos(k1 * (x[i] - s[1] * v[a]) + k2 * (y[j] - s[2] * v[b])) *
                                  (1 + δ * cos(k3 * (z[l] - s[3] * v[c]))))
            for i in eachindex(x), j in eachindex(y), l in eachindex(z), a in eachindex(v), b in eachindex(v), c in eachindex(v)]
end

# A generic f on the half box (no symmetry in the interior), its wall nodes symmetrised (f(x_w, y, v) = f(x_w, −y, R v)), and
# its point extension to the doubled box.
function pmb_state(gh, L, Ly, Lz; ε = 0.1)
    x, y, z, v = collect(gh.xaxes[1]), collect(gh.xaxes[2]), collect(gh.xaxes[3]), collect(gh.vaxes[1])
    N1, Ny = length(x), length(y)
    M = exp.(-v .^ 2 ./ 2)
    f = [exp(0.2 * cos(π * (x[i] + v[b]) / L)) *
         (1 + ε * (sin(2π * y[j] / Ly + 0.3) * cos(π * x[i] / L + 0.2) * (1 + 0.3cos(2π * z[l] / Lz)) +
                   0.5 * v[a] * sin(2π * y[j] / Ly) + 0.3 * v[b] * cos(π * x[i] / L) + 0.2 * v[c] * sin(2π * z[l] / Lz))) *
         M[a] * M[b] * M[c] for i in 1:N1, j in 1:Ny, l in eachindex(z), a in eachindex(v), b in eachindex(v), c in eachindex(v)]
    jf = [mod(-(j - 1), Ny) + 1 for j in 1:Ny]
    for i in (1, N1)
        w = f[i:i, :, :, :, :, :]
        f[i:i, :, :, :, :, :] .= (w .+ w[:, jf, :, end:-1:1, end:-1:1, :]) ./ 2
    end
    return f, vcat(f, f[N1-1:-1:2, jf, :, end:-1:1, end:-1:1, :])
end

@testset "PointMirror() boundary and Kinetic(boundary, method)" begin
    gh, gd, L, Ly, Lz = pmb_grids()
    N1 = length(gh.xaxes[1])

    @testset "Kinetic default unchanged: periodic Fourier" begin
        f, _ = pmb_state(gh, L, Ly, Lz)
        a = pmb_species(f)
        md = getfield(a, :model)
        @test md.boundary === bslLD.Periodic() && md.method === bslLD.Fourier()
        @test getfield(bslLD.Species(1.0, 1.0, a.dist), :model).boundary === bslLD.Periodic()
        @test bslLD.backend_copy(md).boundary === bslLD.Periodic()
        b = pmb_species(f)
        bslLD.push_free!(a, gh, 0.3, bslLD.FirstHalf(); phase = 0.2)
        bslLD.advectX!(b, gh, bslLD._kinetic_time(b, gh, 0.3, 0.2, 0.25, 0.5))
        @test a.dist.data == b.dist.data
        # the earlier keyword form
        @test getfield(pmb_species(f; x_boundary = :point_mirror), :model).method === bslLD.Lagrange(8)
        @test getfield(pmb_species(f; x_boundary = :mirror, order = 4), :model).boundary === bslLD.Mirror()
        @test getfield(pmb_species(f; boundary = bslLD.Mirror()), :model).method === bslLD.Lagrange(8)
        @test getfield(pmb_species(f; boundary = bslLD.PointMirror()), :model).method === bslLD.Fourier()
        @test_throws ArgumentError pmb_species(f; boundary = bslLD.Mirror(), method = bslLD.Fourier())
        @test_throws ArgumentError pmb_species(f; x_boundary = :walls)
    end

    @testset "exact Fourier push = closed form of free streaming" begin
        old = bslLD.PM_PAIR_VPERP[]
        try
            for pair in (true, false), (m1, m2) in ((1, 1), (3, 1))
                bslLD.PM_PAIR_VPERP[] = pair
                sp = pmb_species(pmb_mode(gh, L, Ly, Lz; m1, m2); boundary = bslLD.PointMirror())
                dt = 0.7                                  # gyro-phase 0: the lab velocity is the frame velocity
                t = bslLD.SimulationTime(dt, dt)
                t.phase = 0.0
                t.fraction_dt = 0.5
                bslLD.advectX!(sp, gh, t; boundary = bslLD.PointMirror())
                τ = dt * 0.5                              # half step, v_th = 1
                @test pmb_rel(sp.dist.data, pmb_mode(gh, L, Ly, Lz; m1, m2, s = (τ, τ, τ))) < 1e-13
            end
        finally
            bslLD.PM_PAIR_VPERP[] = old
        end
    end

    @testset "= the periodic push of the doubled box" begin
        for (dt, phase) in ((0.3, 0.0), (0.7, 0.9))
            f, fd = pmb_state(gh, L, Ly, Lz)
            sh, sd = pmb_species(f; boundary = bslLD.PointMirror()), pmb_species(fd)
            t = bslLD._kinetic_time(sd, gd, dt, phase, 0.75, 0.5)
            bslLD.advectX!(sh, gh, t; boundary = bslLD.PointMirror())
            bslLD.advectX!(sd, gd, t)
            @test pmb_rel(sh.dist.data, sd.dist.data[1:N1, :, :, :, :, :]) < 1e-13
            # the species push (push_free!) is the same
            sh2 = pmb_species(f; boundary = bslLD.PointMirror())
            bslLD.push_free!(sh2, gh, dt, bslLD.SecondHalf(); phase)
            @test sh2.dist.data == sh.dist.data
        end
        # merged shifts with the density between: half-box density = the doubled-box density on nodes 1 … N1
        f, fd = pmb_state(gh, L, Ly, Lz)
        sh, sd = pmb_species(f; boundary = bslLD.PointMirror()), pmb_species(fd)
        t1 = bslLD._kinetic_time(sd, gd, 0.4, 0.3, 0.75, 0.5)
        t2 = bslLD._kinetic_time(sd, gd, 0.4, 0.7, 0.25, 0.5)
        nh = bslLD._pm_fused_advect_x!(sh, gh, (t1, t2); density_after = 1)
        nd = bslLD._fused_advect_x!(sd, gd, (t1, t2); density_after = 1)
        @test size(nh) == size(f)[1:3]
        @test pmb_rel(nh, nd[1:N1, :, :]) < 1e-13
        @test pmb_rel(sh.dist.data, sd.dist.data[1:N1, :, :, :, :, :]) < 1e-13
        # x2 and x3 alone are periodic sweeps; x1 alone has no spectral point-mirror push
        f, fd = pmb_state(gh, L, Ly, Lz)
        sh, sd = pmb_species(f; boundary = bslLD.PointMirror()), pmb_species(fd)
        t = bslLD._kinetic_time(sd, gd, 0.5, 0.4, 0.25, 0.5)
        bslLD.advectX!(sh, gh, t, 2; boundary = bslLD.PointMirror())
        bslLD.advectX!(sd, gd, t, 2)
        @test pmb_rel(sh.dist.data, sd.dist.data[1:N1, :, :, :, :, :]) < 1e-13
        @test_throws ArgumentError bslLD.advectX!(sh, gh, t, 1; boundary = bslLD.PointMirror())
    end

    @testset "Lagrange: the Mirror() sweep with the image at −x2 = the doubled box" begin
        f, fd = pmb_state(gh, L, Ly, Lz)
        sh, sd = pmb_species(f; boundary = bslLD.PointMirror(), method = bslLD.Lagrange(4)), pmb_species(fd)
        t = bslLD._kinetic_time(sd, gd, 0.2, 0.4, 0.25, 0.5)        # within one cell (Δx = 1.5, |v| ≤ 5)
        bslLD.advectX!(sh, gh, t, 1; method = bslLD.Lagrange(4), boundary = bslLD.PointMirror())
        bslLD.advectX!(sd, gd, t, 1; method = bslLD.Lagrange(4), boundary = bslLD.Periodic())
        @test pmb_rel(sh.dist.data, sd.dist.data[1:N1, :, :, :, :, :]) < 1e-13
        # = the Mirror() sweep with yflip, and ≠ the plain Mirror()
        sy, sm = pmb_species(f), pmb_species(f)
        bslLD.advectX!(sy, gh, t, 1; method = bslLD.Lagrange(4), boundary = bslLD.Mirror(), yflip = true)
        bslLD.advectX!(sm, gh, t, 1; method = bslLD.Lagrange(4), boundary = bslLD.Mirror())
        @test sy.dist.data == sh.dist.data
        @test pmb_rel(sm.dist.data, sh.dist.data) > 1e-6
    end

    @testset "species: the moment predictor of a standalone spectral point mirror is not defined" begin
        f, _ = pmb_state(gh, L, Ly, Lz)
        sp = pmb_species(f; boundary = bslLD.PointMirror())
        @test_throws ArgumentError bslLD._moment_predictor(sp, gh, 0.25, 0.0, 3)
        @test !bslLD._can_merge(sp)
    end
end
