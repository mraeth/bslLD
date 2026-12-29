include("fixtures.jl")
# Point-mirror walls along x1 (`PointMirror()`, boundaries.jl) with half-box storage. The reference is the periodic code
# on the doubled box, started from the point extension (x1, x2, v⊥) → (2L − x1, −x2, −v⊥) of the half-box state: every
# operation that couples x1 nodes, and whole steps, must give its restriction to the nodes 1 … N1.
using Test
using bslLD: Periodic, PointMirror, Fourier, Lagrange

pm_walls(nx) = (PointMirror(), Periodic(), Periodic())[1:nx]
pm_rel(a, b) = maximum(abs, a .- b) / maximum(abs, b)

# nx x axes and three v axes: the half box [0, L] (N1 nodes, walls on nodes 1 and N1) and the doubled box [0, 2L).
function pm_grids(nx = 3; N1 = 9, Ny = 6, Nz = 4, Nv = 8, vm = 5.0, L = 12.0, Lz = 300.0)
    N, Ls = [Ny, Nz][1:(nx-1)], [9.0, Lz][1:(nx-1)]
    lo, v, Nvs = [zeros(nx); fill(-vm, 3)], fill(vm, 3), fill(Nv, 3)
    gh = bslLD.Grid(lo, [L; Ls; v], [N1; N; Nvs], nx, 1.0, 3; boundary = pm_walls(nx))
    gd = bslLD.Grid(lo, [2L; Ls; v], [2N1 - 2; N; Nvs], nx, 1.0, 3)
    return gh, gd
end
pm_lengths(gh) = Tuple(gh.max[1:length(gh.xaxes)])

# s times the nodes `i1` of x1 at −x2, with the v⊥ axes `flip` (array dimensions) reversed.
function pm_image(a, i1, s, flip)
    N2 = size(a, 2)
    rest = ntuple(d -> d + 2 in flip ? (size(a, d+2):-1:1) : (:), ndims(a) - 2)
    return s .* a[i1, [mod(1 - j, N2) + 1 for j = 1:N2], rest...]
end
# The point image of the interior nodes appended.
pm_double(a, s = 1; flip = ()) = cat(a, pm_image(a, (size(a, 1)-1):-1:2, s, flip); dims = 1)
# The wall nodes, which are their own images, made symmetric.
function pm_symmetric!(a, s = 1; flip = ())
    w = [1, size(a, 1)]
    selectdim(a, 1, w) .= (selectdim(a, 1, w) .+ pm_image(a, w, s, flip)) ./ 2
    return a
end
pm_double_f(f) = pm_double(f; flip = (ndims(f) - 2, ndims(f) - 1))
pm_restrict(a, gh) = copy(selectdim(a, 1, 1:length(gh.xaxes[1])))

# A field on the half box with structure in every direction, its wall lines made symmetric (parity s).
function pm_field(gh, s = 1; ph = 0.0)
    x = collect.(gh.xaxes)
    L = pm_lengths(gh)
    a = [
        (sin(2x1 / L[1] + 0.4 + ph) + 0.3cos(7x1 / L[1])) *
        (1 + 0.6sin(2π * x2 / L[2] + 0.3) + 0.2cos(4π * x2 / L[2] + ph)) for
        x1 in x[1], x2 in x[2]
    ]
    length(x) == 3 &&
        (a = a .* reshape(1 .+ 0.4 .* cos.(2π .* x[3] ./ L[3] .+ 0.2), 1, 1, :))
    return pm_symmetric!(a, s)
end

# An ion distribution on the half box: near n(x1 + v2) M(v) (point-symmetric), times 1 + ε × structure in every
# variable; the wall nodes made symmetric.
function pm_ions(gh; ε = 0.1)
    x, v = collect.(gh.xaxes), collect(gh.vaxes[1])
    nx, L = length(x), pm_lengths(gh)
    M = exp.(-v .^ 2 ./ 2)
    M ./= sum(M) * gh.delta[end]
    z = nx == 3 ? 2π .* x[3] ./ L[3] : [0.0]
    y = 2π .* x[2] ./ L[2]
    f = [
        exp(0.2cos(π * (x1 + v[b]) / L[1])) *
        M[a] *
        M[b] *
        M[c] *
        (
            1 +
            ε * (
                sin(y2 + 0.3) * cos(π * x1 / L[1] + 0.2) * (1 + 0.3cos(z3)) +
                0.5v[a] * sin(y2) +
                0.3v[b] * cos(π * x1 / L[1]) +
                0.2v[c] * sin(z3 + 0.1)
            )
        ) for x1 in x[1],
        y2 in y,
        z3 in z,
        a in eachindex(v),
        b in eachindex(v),
        c in eachindex(v)
    ]
    pm_symmetric!(f; flip = (4, 5))
    return nx == 3 ? f : dropdims(f; dims = 3)
end
function pm_species(grid, f; kw...)
    sp = bslLD.Species(bslLD.Kinetic(grid; kw...); q = 1.0, m = 1.0)
    sp.data .= f
    return sp
end
# The half-box species and the periodic one on the doubled box.
function pm_pair(gh, gd; ε = 0.1, method = Fourier())
    f = pm_ions(gh; ε)
    return pm_species(gh, f; method), pm_species(gd, pm_double_f(f); method)
end

@testset "point-mirror walls" begin
    @testset "the boundaries come from the grid" begin
        gh, gd = pm_grids()
        P, W = Periodic(), PointMirror()
        x1 = gh.xaxes[1]
        @test (length(x1), first(x1), last(x1), gh.delta[1]) == (9, 0.0, 12.0, 1.5)     # nodes on both walls
        @test gd.boundary === (P, P, P)
        n(g) = ones(Tuple(length.(g.xaxes)))
        for g in (gh, gd)
            dk = bslLD.FullDK(g, n(g); T_e = 1.0)
            @test dk.grid.boundary === g.boundary && dk.grid.xaxes == g.xaxes
        end
        grid(b) =
            bslLD.Grid(zeros(6) .- [0, 0, 0, 1, 1, 1], ones(6), fill(4, 6), 3; boundary = b)
        M = parentmodule(Periodic).Mirror()                          # PlasmaCore's specular wall is refused
        for b in (W, (P, W, P), (W, W, P), M, (M, P, P), (P, M, P))
            g = grid(b)
            sp = bslLD.Species(1.0, 1.0, bslLD.Distribution(grid(P), 0.0).dist)
            @test_throws ArgumentError bslLD.Kinetic(g; method = Lagrange(4))
            @test_throws ArgumentError bslLD.Kinetic(g)
            @test_throws ArgumentError bslLD.Distribution(g, 0.0)
            @test_throws ArgumentError bslLD.FullDK(g, n(g); T_e = 1.0)
            @test_throws ArgumentError bslLD.advectX!(sp, g, step_part(g, 0.01, 0, 1))
            @test_throws ArgumentError bslLD.es_field(n(g), g)
        end
        g1 = bslLD.Grid([0.0, -1, -1, -1], [1.0, 1, 1, 1], [8, 4, 4, 4], 1; boundary = W)
        @test_throws ArgumentError bslLD.Kinetic(g1)          # no x2
        # the models take no boundary
        @test_throws MethodError bslLD.Kinetic(gh; boundary = pm_walls(3))
        @test_throws MethodError bslLD.FullDK(gh, n(gh); T_e = 1.0, boundary = pm_walls(3))
        @test_throws MethodError bslLD.Distribution(gh, 0.0; boundary = pm_walls(3))
    end

    @testset "unsupported grids: an error at construction, or at the first push without a grid" begin
        # 2x3v grid with one axis changed
        grid(; v1 = 1.0, v3 = 1.0, x2 = 0.0, Bdir = 3) = bslLD.Grid(
            [0.0, x2, -1, -1, -1],
            [1.0, x2 + 1, v1, 1, v3],
            [8, 4, 4, 4, 4],
            2,
            1.0,
            Bdir;
            boundary = pm_walls(2),
        )
        lo, hi = [0.0, 0, -1, -1], [1.0, 1, 1, 1]
        two_v = bslLD.Grid(lo, hi, [8, 4, 4, 4], 2, 1.0, 3; boundary = pm_walls(2))
        all_methods = (Fourier(), Lagrange(4))
        for (g, methods) in (
            (grid(; v1 = 2.0), all_methods),              # a skew v⊥ axis has no image
            (grid(; Bdir = 1), all_methods),
            (two_v, (Fourier(),)),                        # the fused push needs three v axes
        )
            for method in methods
                @test_throws ArgumentError bslLD.Kinetic(g; method)
                @test_throws ArgumentError bslLD.Distribution(g, 0.0; method)
                sf = bslLD.ScalarField(ones(length.((g.xaxes..., g.vaxes...))...))
                NV = length(g.vaxes)
                dist = bslLD.DistributionGridImpl{2,NV,bslLD.Cart,typeof(sf)}(sf)
                sp = bslLD.Species(bslLD.Kinetic(dist; method); q = 1.0, m = 1.0)
                @test_throws ArgumentError bslLD.advectX!(sp, g, step_part(g, 0.01, 0, 1))
                @test all(==(1), sp.data)
            end
        end
        @test bslLD.Kinetic(two_v; method = Lagrange(4)) isa bslLD.Kinetic
        @test_throws ArgumentError bslLD.FullDK(grid(; Bdir = 1), ones(8, 4); T_e = 1.0)
        # the image does not reverse v∥, and it is about the first x2 node, wherever that is
        for method in all_methods
            g = grid(; v3 = 2.0)
            sp = bslLD.Species(bslLD.Kinetic(g; method); q = 1.0, m = 1.0)
            @test bslLD.advectX!(sp, g, step_part(g, 0.01, 0, 1)) === nothing
            f = map((0.0, -0.5, 0.3)) do x2
                g = grid(; x2)
                s = bslLD.Species(bslLD.Kinetic(g; method); q = 1.0, m = 1.0)
                s.data .= [2 + sin(1.3i^1.2) for i in LinearIndices(s.data)]
                bslLD.advectX!(s, g, step_part(g, 0.1, 0, 1))
                s.data
            end
            @test f[1] == f[2] == f[3]
        end
    end

    @testset "init_fields refuses an f without the symmetry of the walls, nx = $nx" for nx in
                                                                                        (
        2,
        3,
    )
        gh, _ = pm_grids(nx)
        ions = pm_species(gh, pm_ions(gh))
        ne = bslLD.compute_density(ions.dist, gh).data
        el(ne) =
            bslLD.Species(bslLD.FullDK(gh, ne; T_e = 1.0, Nv = 4); q = -1.0, m = 1 / 3670)
        init(species...) = bslLD.init_fields(species, gh, bslLD.ESChargeForm())
        @test init(ions, el(ne)) isa bslLD.FieldSolution
        top = maximum(ions.data)
        for i1 in (1, size(ne, 1)), (ε, ok) in ((1e-12, true), (1e-8, false))
            # one node of a wall: x2 and v⊥ off their own images
            I = CartesianIndex(i1, 2, ntuple(_ -> 1, nx - 2)..., 3, 4, 5)
            bad = pm_species(gh, copy(ions.data))
            bad.data[I] += ε * top
            if ok
                @test init(bad, el(ne)) isa bslLD.FieldSolution
            else
                @test_throws "symmetry of the walls" init(bad, el(ne))
            end
        end
        # the image reverses v⊥: symmetric in x2 alone is not enough; electrons: x2 only
        tilted = pm_species(
            gh,
            ions.data .* (1 .+ 0.1 .* reshape(gh.vaxes[1], ntuple(_ -> 1, nx)..., :)),
        )
        @test_throws ArgumentError init(tilted, el(ne))
        y = reshape(collect(gh.xaxes[2]), 1, :)
        @test_throws ArgumentError init(ions, el(ne .* (1 .+ 1e-3 .* sin.(2π / 9 .* y))))
        @test init(ions, el(ne .* (1 .+ 1e-3 .* cos.(2π / 9 .* y)))) isa bslLD.FieldSolution
        # inside the box f is free
        inside = pm_species(gh, copy(ions.data))
        inside.data[2, 2, ntuple(_->1, nx-2)..., 3, 4, 5] *= 1.1
        @test init(inside, el(ne)) isa bslLD.FieldSolution
    end

    @testset "extension and restriction, nx = $nx" for nx in (2, 3)
        gh, _ = pm_grids(nx)
        W = PointMirror()
        for s in (1, -1)
            a = pm_field(gh, s)
            d = bslLD._extended(a, W, s)
            @test d == pm_double(a, s)
            @test bslLD._half(d, W) == a
            # the wall lines are averaged with their images: the other parity vanishes there
            b = bslLD._extended(a, W, -s)
            @test all(iszero, b[[1, size(a, 1)], ntuple(_->:, nx-1)...])
        end
        r = [sin(1.3i^1.5) for i in LinearIndices(pm_field(gh))]        # walls not symmetric
        d = bslLD._extended(r, W)
        @test d == pm_double(pm_symmetric!(copy(r)))
        @test bslLD._extended(bslLD._half(d, W), W) == d                 # E R = 1 on symmetric arrays
        # one parity per trailing index
        a, b = pm_field(gh), pm_field(gh, -1)
        S = cat(a, b; dims = nx + 1)
        signs = repeat([1.0, -1.0]; inner = size(a, 3))
        @test bslLD._extended(S, W, signs) ==
              cat(pm_double(a), pm_double(b, -1); dims = nx + 1)
        v = [1.0, 2.0, 3.0, 5.0]
        @test bslLD._extended(v, W) == [1, 2, 3, 5, 3, 2]
        @test bslLD._extended(a, Periodic()) === a && bslLD._half(a, Periodic()) === a
    end

    @testset "Fourier push = the closed form of free streaming" begin
        gh, _ = pm_grids()
        x, v, L = collect.(gh.xaxes), collect(gh.vaxes[1]), pm_lengths(gh)
        M = exp.(-v .^ 2 ./ 2)
        mode(m, s) = [
            M[a] *
            M[b] *
            M[c] *
            (
                1 +
                0.3 *
                cos(π * m / L[1] * (x1 - s * v[a]) + 2π / L[2] * (x2 - s * v[b])) *
                (1 + 0.5cos(2π / L[3] * (x3 - s * v[c])))
            ) for x1 in x[1],
            x2 in x[2],
            x3 in x[3],
            a in eachindex(v),
            b in eachindex(v),
            c in eachindex(v)
        ]
        for m in (1, 3)
            sp = pm_species(gh, mode(m, 0))
            t = bslLD.SimulationTime(0.7, 0.7)
            bslLD.advectX!(sp, gh, t)                       # phase 0: the lab velocity is the frame velocity
            @test pm_rel(sp.data, mode(m, 0.7)) < 1e-13
        end
    end

    @testset "Fourier push = the doubled box, nx = $nx, $(Nv + 1) v nodes" for nx in (2, 3),
        Nv in (7, 8)

        gh, gd = pm_grids(nx; Nv)
        t = step_part(gh, 0.7, 1 / 2, 1; phase = 0.9)
        same(sh, sd) = pm_rel(sh.data, pm_restrict(sd.data, gh))
        # all axes, then every single axis
        for dirs in ((), 1, 2, 3)
            dirs == 3 && nx == 2 && continue
            sh, sd = pm_pair(gh, gd)
            f0 = copy(sh.data)
            bslLD.advectX!(sh, gh, t, dirs...)
            bslLD.advectX!(sd, gd, t, dirs...)
            @test same(sh, sd) < 1e-13
            @test pm_rel(sh.data, f0) > 1e-4
        end
        # one axis after the other = all at once
        a, b = pm_pair(gh, gd)[1], pm_pair(gh, gd)[1]
        bslLD.advectX!(a, gh, t)
        foreach(d -> bslLD.advectX!(b, gh, t, d), 1:nx)
        @test pm_rel(b.data, a.data) < 1e-13
        # a merged pair of shifts and the density between them
        sh, sd = pm_pair(gh, gd)
        t2 = step_part(gh, 0.7, 1, 3 / 2; phase = 0.9)
        nh = bslLD._fused_advect_x!(sh, gh, (t, t2))
        nd = bslLD._fused_advect_x!(sd, gd, (t, t2))
        @test pm_rel(nh, pm_restrict(nd, gh)) < 1e-13
        @test pm_rel(nh, bslLD.compute_density(a.dist, gh).data) < 1e-13
        @test same(sh, sd) < 1e-13
        # particles are conserved with weight 1/2 on the wall nodes
        w = [i in (1, size(nh, 1)) ? 0.5 : 1.0 for i in axes(nh, 1)]
        n0 = bslLD.compute_density(pm_pair(gh, gd)[1].dist, gh).data
        @test sum(w .* nh) ≈ sum(w .* n0) rtol = 1e-13
    end

    @testset "Lagrange push = the doubled box, nx = $nx" for nx in (2, 3)
        gh, gd = pm_grids(nx; N1 = 17)
        method = Lagrange(4)
        for dt in (0.1, 1.5), dirs in ((), 1, 2)     # up to 0.5 and 7 cells
            sh, sd = pm_pair(gh, gd; method)
            t = step_part(gh, dt, 0, 1 / 2; phase = 0.4)
            bslLD.advectX!(sh, gh, t, dirs...)
            bslLD.advectX!(sd, gd, t, dirs...)
            @test pm_rel(sh.data, pm_restrict(sd.data, gh)) < 1e-13
        end
        sh, _ = pm_pair(gh, gd; method)
        # a shift beyond the other wall is refused, before any axis is advected
        far, before = step_part(gh, 6.0, 0, 1), copy(sh.data)
        @test_throws ArgumentError bslLD.advectX!(sh, gh, far, 1)
        @test_throws ArgumentError bslLD.advectX!(sh, gh, far)
        @test sh.data == before
    end

    @testset "Lagrange push: wall nodes, mass, vdirs" begin
        lo, hi = [0.0, 0, -1.5, -1.5], [6.0, 5, 1.5, 1.5]
        g = bslLD.Grid(lo, hi, [16, 6, 6, 6], 2, 1.0, 3; boundary = pm_walls(2))
        function species(f)
            sp = bslLD.Species(bslLD.Kinetic(g; method = Lagrange(8)); q = 1.0, m = 1.0)
            sp.data .= f
            return sp
        end
        rough = [2 + sin(1.3i^1.2) for i in LinearIndices(species(0.0).data)]
        # no shift: the wall nodes are averaged with their images, the others unchanged
        sp, still = species(rough), bslLD.SimulationTime(1.0, 1.0)
        still.dt = 0.0                                  # (dt = 0 up front divides by zero)
        bslLD.advectX!(sp, g, still)
        @test pm_rel(sp.data, pm_symmetric!(copy(rough); flip = (3, 4))) < 1e-14
        # mass is conserved with weight 1/2 on the wall nodes
        mass(a) = sum(a) - sum(selectdim(a, 1, [1, size(a, 1)])) / 2
        sp, t = species(rough), bslLD.SimulationTime(0.3, 0.3)
        foreach(_ -> bslLD.advectX!(sp, g, t), 1:20)
        @test mass(sp.data) ≈ mass(rough) rtol = 1e-13
        # velocity axes (v1, v3) and (v3, v1): the image reverses the v⊥ axis only, whichever it is
        a, b = species(permutedims(rough, (1, 2, 4, 3))), species(rough)
        bslLD.advectX!(a, g, t; vdirs = (3, 1))
        bslLD.advectX!(b, g, t; vdirs = (1, 3))
        @test pm_rel(a.data, permutedims(b.data, (1, 2, 4, 3))) < 1e-13
        c = species(rough)                              # the default (1, 2) reverses both
        bslLD.advectX!(c, g, t)
        @test pm_rel(c.data, b.data) > 1e-3
    end

    @testset "field operators and quasineutrality = the doubled box, nx = $nx" for nx in
                                                                                   (2, 3)
        gh, gd = pm_grids(nx; N1 = 17, Ny = 8)
        φ, n = pm_field(gh), 1 .+ 0.1 .* pm_field(gh; ph = 0.7)
        φd, nd = pm_double(φ), pm_double(n)
        g = bslLD._es_geometry(gh, φ)
        d = bslLD._es_geometry(gd, φd)
        rst(a) = pm_restrict(a, gh)
        Eh, Ed = bslLD.es_field(φ, gh, g), bslLD.es_field(φd, gd, d)
        for a = 1:nx
            @test pm_rel(Eh[a].data, rst(Ed[a].data)) < 1e-12
        end
        for (φ, grid, E) in ((φ, gh, Eh), (φd, gd, Ed))          # without a geometry: the walls of the grid
            @test all(a -> bslLD.es_field(φ, grid)[a].data == E[a].data, 1:3)
        end
        @test pm_rel(bslLD._es_project(n .* φ, g), rst(bslLD._es_project(nd .* φd, d))) <
              1e-12
        @test pm_rel(bslLD._es_perp(n, φ, g), rst(bslLD._es_perp(nd, φd, d))) < 1e-12
        nx == 3 &&
            @test pm_rel(bslLD._es_par(n, φ, g), rst(bslLD._es_par(nd, φd, d))) < 1e-12
        ph = bslLD._pad_plan_block(n, size(n), gh)
        pd = bslLD._pad_plan_block(nd, size(nd), gd)
        @test pm_rel(bslLD._es_exb(n, φ, ph), rst(bslLD._es_exb(nd, φd, pd))) < 1e-12
        # the solve: electrons on a fixed background, and with Boltzmann ions
        L = pm_lengths(gh)[1]
        n0(g) = 1 .+ 0.1 .* cos.(π .* collect(g.xaxes[1]) ./ L)
        for adi in (false, true)
            function solve(grid, ne)
                m = bslLD.FullDK(grid, ne; T_e = 1.0, Nv = 4)
                el = bslLD.Species(m; q = -1.0, m = 1 / 3670)
                kw =
                    adi ? (; adiabatic = (n = n0(grid), T = 1 .+ 0 .* n0(grid))) :
                    (; background = n0(grid) .* one.(ne))
                solver = bslLD.ESChargeForm(; rtol = 1e-12, kw...)
                return bslLD.init_fields((el,), grid, solver)
            end
            ne = n0(gh) .* (1 .+ 1e-3 .* pm_field(gh; ph = 0.2))
            sh, sd = solve(gh, ne), solve(gd, pm_double(ne))
            @test size(sh.phi.data) == size(ne)
            @test pm_rel(sh.phi.data, rst(sd.phi.data)) < 1e-9
            for a = 1:nx
                @test pm_rel(sh.E[a].data, rst(sd.E[a].data)) < 1e-9
            end
        end
    end

    @testset "E×B push of FullDK = the doubled box, nx = $nx" for nx in (2, 3)
        gh, gd = pm_grids(nx; N1 = 17, Ny = 8)
        n, φ = 1 .+ 0.2 .* pm_field(gh), pm_field(gh; ph = 0.7)
        T(x) = 1 + 0.2cos(π * x / pm_lengths(gh)[1])
        t = bslLD.SimulationTime(0.3, 0.3)
        el(grid, n; kw...) =
            bslLD.Species(bslLD.FullDK(grid, n; T_e = T, Nv = 9, kw...); q = -1.0, m = 1.0)
        for chunks in (1, 4)
            dealias = bslLD.Padded(; chunks)
            eh = el(gh, n; dealias)
            ed = el(gd, pm_double(n); dealias)
            F0 = copy(eh.data)
            @test pm_rel(F0, pm_restrict(ed.data, gh)) < 1e-15
            bslLD.advectExB!(eh, gh, t, bslLD.ScalarField(φ))
            bslLD.advectExB!(ed, gd, t, bslLD.ScalarField(pm_double(φ)))
            @test pm_rel(eh.data, pm_restrict(ed.data, gh)) < 1e-13
            @test pm_rel(eh.data, F0) > 1e-3
        end
        # refused with walls: the collocation bracket, and the bracket of a full-orbit species or a bare distribution
        eh, ions, Φ = el(gh, n), pm_pair(gh, gd)[1], bslLD.ScalarField(φ)
        dealias = bslLD.Collocation()
        @test_throws ArgumentError bslLD.exb_rk4!(eh, Φ, eh.grid, 0.3; dealias)
        @test_throws ArgumentError bslLD.exb_bracket(eh, Φ, eh.grid)
        @test_throws ArgumentError bslLD.exb_rk4!(ions, Φ, gh, 0.3)
        @test_throws ArgumentError bslLD.exb_rk4!(eh.dist, Φ, eh.grid, 0.3)
    end

    @testset "moment predictor and Jacobian = the doubled box, nx = $nx" for nx in (2, 3)
        gh, gd = pm_grids(nx; Ny = 8)
        sh, sd = pm_pair(gh, gd)
        φ = 0.05 .* pm_field(gh)
        t = bslLD.SimulationTime(0.25, 0.25; phase = 0.3)
        g = bslLD._es_geometry(gh, φ)
        d = bslLD._es_geometry(gd, pm_double(φ))
        Eh, Ed = bslLD.es_field(φ, gh, g), bslLD.es_field(pm_double(φ), gd, d)
        δ = pm_field(gh; ph = 1.1)
        δh, δd = bslLD.es_field(δ, gh, g), bslLD.es_field(pm_double(δ), gd, d)
        for order in (3, 5)
            Ph = bslLD._moment_predictor(sh, gh, t, order)
            Pd = bslLD._moment_predictor(sd, gd, t, order)
            nh, nd = bslLD._predict_density(Ph, Eh), bslLD._predict_density(Pd, Ed)
            @test pm_rel(nh, pm_restrict(nd, gh)) < 1e-12
            Jh = bslLD._predict_density_jacobian(Ph, Eh)(δh)
            Jd = bslLD._predict_density_jacobian(Pd, Ed)(δd)
            @test pm_rel(Jh, pm_restrict(Jd, gh)) < 1e-12
        end
    end

    # `nsteps` steps of ions and FullDK electrons (T_e(x1), both filters); the potential, f and F on the half box. With
    # the default 2 corrections the iterates are not converged: they agree because Anderson weights the wall nodes.
    function pm_run(
        walls,
        gh,
        gd;
        nsteps,
        corrections = 2,
        method = Fourier(),
        merge = false,
        solver_kw...,
    )
        nx = length(gh.xaxes)
        sh, sd = pm_pair(gh, gd; ε = 1e-4, method)
        ions, grid = walls ? (sh, gh) : (sd, gd)
        ni = bslLD.compute_density(sh.dist, gh).data
        ne = ni .* (1 .+ 1e-5 .* pm_field(gh; ph = 0.5))
        model = bslLD.FullDK(
            grid,
            walls ? ne : pm_double(ne);
            T_e = x -> 1 + 0.2cos(π * x / pm_lengths(gh)[1]),
            Nv = 15,
            vfilter = (36, 36),
            kyfilter = (0.5, 1.0, 2),
        )
        species = (ions, bslLD.Species(model; q = -1.0, m = 1 / 3670))
        solver = bslLD.ESChargeForm(; rtol = 1e-12, precondition_every = 2, solver_kw...)
        sol = bslLD.init_fields(species, grid, solver)
        simTime = bslLD.SimulationTime(0.05, 0.05nsteps)
        for _ = 1:nsteps                       # the last step is never merged
            bslLD.step_es_charge_form!(
                species,
                sol,
                grid,
                solver,
                simTime;
                damping_rate = 0.5,
                corrections,
                merge_free = merge,
            )
            bslLD.advance!(simTime, grid)
        end
        h(a) = walls ? copy(a) : pm_restrict(a, gh)
        return h(sol.phi.data), h(ions.data), h(species[2].data)
    end

    @testset "coupled steps = the doubled box, nx = $nx" for nx in (2, 3)
        gh, gd = pm_grids(nx)
        cases = NamedTuple[
            (; nsteps, ion_response, merge) for
            (nsteps, merge) in ((1, false), (6, false), (6, true)) for
            ion_response in (:moments, :push)
        ]
        for ion_response in (:moments, :push)
            push!(cases, (; nsteps = 6, ion_response, method = Lagrange(6)))
        end
        for kw in cases
            φh, fh, Fh = pm_run(true, gh, gd; kw...)
            φd, fd, Fd = pm_run(false, gh, gd; kw...)
            zonal = sum(φd; dims = 2:nx) ./ prod(size(φd)[2:nx])
            dφ = maximum(abs, φh .- φd) / maximum(abs, φd .- zonal)
            @test dφ < 1e-8                                  # 1.1e-9: round-off of the density × 1/(c_p k²)
            @test pm_rel(fh, fd) < 1e-12                     # 5e-14
            @test pm_rel(Fh, Fd) < 1e-12                     # 6e-14
        end
    end

    @testset "FullDK refuses a grid with other walls or x axes, nx = $nx" for nx in (2, 3)
        gh, _ = pm_grids(nx; N1 = 10)                                # even: for the periodic grids below
        N, v, Ls = collect(length.(gh.xaxes)), fill(5.0, 3), collect(pm_lengths(gh))
        grid(hi, N; kw...) =
            bslLD.Grid([zeros(nx); -v], [hi; v], [N; 8; 8; 8], nx, 1.0, 3; kw...)
        longer = grid([2Ls[1]; Ls[2:end]], N; boundary = pm_walls(nx))
        periodic = grid(Ls, N)
        same_nodes = grid([Ls[1] + gh.delta[1]; Ls[2:end]], N)       # periodic, the nodes of gh
        @test same_nodes.delta[1] ≈ gh.delta[1]
        t, φ = bslLD.SimulationTime(0.05, 0.05), bslLD.ScalarField(pm_field(gh))
        E = bslLD.zero_vectorfield3(gh)
        for (own, other) in
            ((gh, periodic), (gh, same_nodes), (gh, longer), (same_nodes, gh))
            ions = bslLD.Species(bslLD.Kinetic(own); q = 1.0, m = 1.0)
            ions.data .= 1.0
            el = bslLD.Species(
                bslLD.FullDK(own, ones(N...); T_e = 1.0, Nv = 7);
                q = -1.0,
                m = 1 / 3670,
            )
            species, solver = (ions, el), bslLD.ESChargeForm()
            sol = bslLD.init_fields(species, own, solver)
            f, F = copy(ions.data), copy(el.data)
            for call in (
                () -> bslLD.init_fields(species, other, solver),
                () -> bslLD.step_es_charge_form!(species, sol, other, solver, t),
                () -> bslLD.advectX!(el, other, t),
                () -> bslLD.advectV!(el, other, t, E),
                () -> bslLD.advectExB!(el, other, t, φ),
                () -> bslLD.moments_at(el, other, 0),
            )
                @test_throws "FullDK was built on" call()
            end
            @test ions.data == f && el.data == F                     # refused before any push
            @test bslLD.advectX!(el, own, t) === nothing
        end
    end

    @testset "add_kappaT! refuses a grid with walls" begin
        gh, gd = pm_grids(2)
        E(g) = bslLD.zero_vectorfield3(g)
        ions(g) = bslLD.Species(bslLD.Kinetic(g); q = 1.0, m = 1.0)
        @test_throws ArgumentError bslLD.add_kappaT!(ions(gh), gh, 0.1, 0.1, E(gh))
        @test bslLD.add_kappaT!(ions(gd), gd, 0.1, 0.1, E(gd)) isa bslLD.DistributionGrid
    end

    @testset "the periodic field solvers refuse a grid with walls" begin
        gh, gd = pm_grids(2)
        ρ(g) = bslLD.ScalarField(ones(Tuple(length.(g.xaxes))))
        m(g) = bslLD.Moments(ρ(g), bslLD.zero_vectorfield3(g), bslLD.zero_vectorfield3(g))
        for solver in (bslLD.PoissonSolver(), bslLD.AdiabaticSolver())
            # periodic with the shape and spacing of gh first: walls must not find its cached workspace
            N1, L1 = length(gh.xaxes[1]), gh.max[1] + gh.delta[1]
            v = fill(5.0, 3)
            gp = bslLD.Grid([0.0; 0.0; -v], [L1; 9.0; v], [N1, 6, 8, 8, 8], 2)
            @test bslLD.solve_fields(m(gp), gp, solver) isa bslLD.FieldSolution
            @test_throws ArgumentError bslLD.solve_fields(m(gh), gh, solver)
        end
        fields(g) =
            bslLD.FieldSolution(bslLD.zero_vectorfield3(g), bslLD.background_field(g))
        for solver in (
            bslLD.EMSolverDKNoPol(1.0, 1 / 3670),
            bslLD.EMSolverDKPol(1.0, 1 / 3670),
            bslLD.EMSolverVacuum(),
        )
            @test bslLD.init_fields((), gd, solver) isa bslLD.FieldSolution
            @test_throws ArgumentError bslLD.init_fields((), gh, solver)
            @test_throws ArgumentError bslLD.solve_fields!(
                fields(gh),
                m(gh),
                gh,
                solver,
                0.1,
            )
        end
    end
end
