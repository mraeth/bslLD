include("fixtures.jl")
# Point-mirror walls along x1 (`PointMirror()`, boundaries.jl) with half-box storage. The reference is the periodic code on the
# doubled box, started from the point extension (x1, x2, v⊥) → (2L − x1, −x2, −v⊥) of the half-box state: every operation that
# couples x1 nodes, and whole steps, must give its restriction to the nodes 1 … N1.
using Test
using bslLD: Periodic, Mirror, PointMirror, Fourier, Lagrange

const PM_WALLS3 = (PointMirror(), Periodic(), Periodic())
pm_rel(a, b) = maximum(abs, a .- b) / maximum(abs, b)

# nx x axes and three v axes: the half box [0, L] (N1 nodes, walls on nodes 1 and N1) and the doubled box [0, 2L).
function pm_grids(nx = 3; N1 = 9, Ny = 6, Nz = 4, Nv = 8, vm = 5.0, L = 12.0, Lz = 300.0)
    N, Ls = [Ny, Nz][1:(nx-1)], [9.0, Lz][1:(nx-1)]
    lo, v, Nvs = [zeros(nx); fill(-vm, 3)], fill(vm, 3), fill(Nv, 3)
    gh = bslLD.Grid(lo, [L + L / (N1 - 1); Ls; v], [N1; N; Nvs], nx, 1.0, 3)
    gd = bslLD.Grid(lo, [2L; Ls; v], [2N1 - 2; N; Nvs], nx, 1.0, 3)
    return gh, gd
end
pm_lengths(gh) = (gh.max[1] - gh.delta[1], gh.max[2:length(gh.xaxes)]...)

# The point image of the interior nodes appended: parity s, and the v⊥ axes `flip` (array dimensions) reversed.
function pm_double(a, s = 1; flip = ())
    N1, N2 = size(a, 1), size(a, 2)
    I = ntuple(ndims(a)) do d
        d == 1 ? ((N1-1):-1:2) :
        d == 2 ? [mod(1 - j, N2) + 1 for j = 1:N2] : d in flip ? (size(a, d):-1:1) : (:)
    end
    return cat(a, s .* a[I...]; dims = 1)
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
    N1, N2 = size(a, 1), size(a, 2)
    jr = [mod(1 - j, N2) + 1 for j = 1:N2]
    w = [1, N1]
    rest = ntuple(_ -> Colon(), ndims(a) - 2)
    a[w, :, rest...] = (a[w, :, rest...] .+ s .* a[w, jr, rest...]) ./ 2
    return a
end

# An ion distribution on the half box: near n(x1 + v2) M(v) (point-symmetric), times 1 + ε × structure in every variable;
# the wall nodes made symmetric.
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
    N1, N2 = size(f, 1), size(f, 2)
    w, jr = [1, N1], [mod(1 - j, N2) + 1 for j = 1:N2]
    f[w, :, :, :, :, :] = (f[w, :, :, :, :, :] .+ f[w, jr, :, end:-1:1, end:-1:1, :]) ./ 2
    return nx == 3 ? f : dropdims(f; dims = 3)
end
pm_walls(nx) = PM_WALLS3[1:nx]
function pm_species(grid, f; kw...)
    sp = bslLD.Species(bslLD.Kinetic(grid; kw...); q = 1.0, m = 1.0)
    sp.data .= f
    return sp
end
# The half-box species and the periodic one on the doubled box.
function pm_pair(gh, gd; ε = 0.1, method = Fourier())
    f = pm_ions(gh; ε)
    return pm_species(gh, f; boundary = pm_walls(length(gh.xaxes)), method),
    pm_species(gd, pm_double_f(f); method)
end

@testset "point-mirror walls" begin
    @testset "boundaries of the model" begin
        gh, _ = pm_grids()
        K(b; kw...) = bslLD.Kinetic(gh; boundary = b, kw...)
        P, W = Periodic(), PointMirror()
        @test bslLD.Kinetic(gh).boundary === (P, P, P)
        @test K(PM_WALLS3).boundary === PM_WALLS3 && K(PM_WALLS3).method === Fourier()
        @test bslLD.backend_copy(K(PM_WALLS3)).boundary === PM_WALLS3
        @test bslLD.Species(K(PM_WALLS3); q = 1, m = 1).boundary === PM_WALLS3
        @test K((Mirror(), P, P); method = Lagrange(4)).boundary === (Mirror(), P, P)
        for b in
            ((W, P), W, (P, W, P), (W, Mirror(), P), (W, P, Mirror()), (P, P, :wall), 1)
            @test_throws Exception K(b; method = Lagrange(4))
        end
        @test_throws ArgumentError K(Mirror())                       # Fourier
        g1 = bslLD.Grid([0.0, -1, -1, -1], [1.0, 1, 1, 1], [8, 4, 4, 4], 1)
        @test_throws ArgumentError bslLD.Kinetic(g1; boundary = (W,))          # no x2
        shifted =
            bslLD.Grid([0.0, 0.5, -1, -1, -1], [1.0, 1.5, 1, 1, 1], [8, 4, 4, 4, 4], 2)
        @test_throws ArgumentError bslLD.Kinetic(shifted; boundary = (W, P))   # no x2 node at 0
        n = ones(Tuple(length.(gh.xaxes)))
        @test bslLD.FullDK(gh, n; T_e = 1.0, boundary = PM_WALLS3).boundary === PM_WALLS3
        @test bslLD.FullDK(gh, n; T_e = 1.0).boundary === (P, P, P)
        @test_throws ArgumentError bslLD.FullDK(gh, n; T_e = 1.0, boundary = Mirror())
        # the advectors take no boundary
        sp, t = pm_species(gh, 1.0), step_part(gh, 0.1, 0, 1)
        E = bslLD.zero_vectorfield3(gh)
        @test_throws MethodError bslLD.advectX!(sp, gh, t; boundary = P)
        @test_throws MethodError bslLD.advectX!(sp, gh, t, 1; boundary = P)
        @test_throws MethodError bslLD.advectV!(sp, gh, t, E; boundary = P)
        @test_throws MethodError bslLD.advectV!(sp, gh, t, E, 1; boundary = P)
        # a skew v⊥ axis has no image
        skew = bslLD.Grid([0.0, 0, -1, -1, -1], [1.0, 1, 2, 1, 1], [8, 4, 4, 4, 4], 2)
        for method in (Fourier(), Lagrange(4))
            s = pm_species(skew, 1.0; boundary = (W, P), method)
            @test_throws ArgumentError bslLD.advectX!(s, skew, step_part(skew, 0.01, 0, 1))
        end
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
        @test d == pm_double(bslLD._fold_walls!(copy(r), W))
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
            sp = pm_species(gh, mode(m, 0); boundary = PM_WALLS3)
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
        # the image is at −x2: not the plain mirror
        t = step_part(gh, 0.4, 0, 1 / 2; phase = 0.4)
        sh, _ = pm_pair(gh, gd; method)
        sm = pm_species(gh, sh.data; boundary = (Mirror(), pm_walls(nx)[2:end]...), method)
        bslLD.advectX!(sh, gh, t, 1)
        bslLD.advectX!(sm, gh, t, 1)
        @test pm_rel(sm.data, sh.data) > 1e-5
        # the tiled sweep = the general one
        sh, _ = pm_pair(gh, gd; method)
        plan = bslLD._get_plan(sh.dist, gh)
        ctx = bslLD._x_context(sh, gh, t, 1, plan)
        a = copy(sh.data)
        @test bslLD._tiled(ctx, Val(4), PointMirror(), Float64)
        bslLD._lagrange_sweep!(a, a, ctx, Val(4), PointMirror(), plan, true)
        src, b = copy(sh.data), similar(sh.data)
        bslLD._lagrange_sweep!(b, src, ctx, Val(4), PointMirror(), plan, false)
        @test a == b
        # a shift beyond the other wall is refused
        far = step_part(gh, 6.0, 0, 1)
        @test_throws ArgumentError bslLD.advectX!(sh, gh, far, 1)
    end

    @testset "field operators and quasineutrality = the doubled box, nx = $nx" for nx in
                                                                                   (2, 3)
        gh, gd = pm_grids(nx; N1 = 17, Ny = 8)
        φ, n = pm_field(gh), 1 .+ 0.1 .* pm_field(gh; ph = 0.7)
        φd, nd = pm_double(φ), pm_double(n)
        g = bslLD._es_geometry(gh, φ; boundary = PointMirror())
        d = bslLD._es_geometry(gd, φd)
        rst(a) = pm_restrict(a, gh)
        Eh, Ed = bslLD.es_field(φ, gh, g), bslLD.es_field(φd, gd, d)
        for a = 1:nx
            @test pm_rel(Eh[a].data, rst(Ed[a].data)) < 1e-12
        end
        @test pm_rel(bslLD._es_project(n .* φ, g), rst(bslLD._es_project(nd .* φd, d))) <
              1e-12
        @test pm_rel(bslLD._es_perp(n, φ, g), rst(bslLD._es_perp(nd, φd, d))) < 1e-12
        nx == 3 &&
            @test pm_rel(bslLD._es_par(n, φ, g), rst(bslLD._es_par(nd, φd, d))) < 1e-12
        ph = bslLD._pad_plan_block(n, size(n), gh, PointMirror())
        pd = bslLD._pad_plan_block(nd, size(nd), gd)
        @test pm_rel(bslLD._es_exb(n, φ, ph), rst(bslLD._es_exb(nd, φd, pd))) < 1e-12
        # the solve: electrons on a fixed background, and with Boltzmann ions
        L = pm_lengths(gh)[1]
        n0(g) = 1 .+ 0.1 .* cos.(π .* collect(g.xaxes[1]) ./ L)
        for adi in (false, true)
            function solve(grid, ne, boundary)
                m = bslLD.FullDK(grid, ne; T_e = 1.0, Nv = 4, boundary)
                el = bslLD.Species(m; q = -1.0, m = 1 / 3670)
                kw =
                    adi ? (; adiabatic = (n = n0(grid), T = 1 .+ 0 .* n0(grid))) :
                    (; background = n0(grid) .* one.(ne))
                solver = bslLD.ESChargeForm(; rtol = 1e-12, kw...)
                return bslLD.init_fields((el,), grid, solver)
            end
            ne = n0(gh) .* (1 .+ 1e-3 .* pm_field(gh; ph = 0.2))
            sh, sd = solve(gh, ne, pm_walls(nx)), solve(gd, pm_double(ne), Periodic())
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
        el(grid, n, boundary; kw...) = bslLD.Species(
            bslLD.FullDK(grid, n; T_e = T, Nv = 9, boundary, kw...);
            q = -1.0,
            m = 1.0,
        )
        for chunks in (1, 4)
            dealias = bslLD.Padded(; chunks)
            eh = el(gh, n, pm_walls(nx); dealias)
            ed = el(gd, pm_double(n), Periodic(); dealias)
            F0 = copy(eh.data)
            @test pm_rel(F0, pm_restrict(ed.data, gh)) < 1e-15
            bslLD.advectExB!(eh, gh, t, bslLD.ScalarField(φ))
            bslLD.advectExB!(ed, gd, t, bslLD.ScalarField(pm_double(φ)))
            @test pm_rel(eh.data, pm_restrict(ed.data, gh)) < 1e-13
            @test pm_rel(eh.data, F0) > 1e-3
        end
        # the aliased bracket, through the species
        eh, ed = el(gh, n, pm_walls(nx)), el(gd, pm_double(n), Periodic())
        gFh, gFd = eh.grid, ed.grid
        dealias = bslLD.Collocation()
        bslLD.exb_rk4!(eh, bslLD.ScalarField(φ), gFh, 0.3; dealias)
        bslLD.exb_rk4!(ed, bslLD.ScalarField(pm_double(φ)), gFd, 0.3; dealias)
        @test pm_rel(eh.data, pm_restrict(ed.data, gh)) < 1e-13
        # an asymmetric part of F on the wall nodes has no meaning and is removed
        eh.data[1, 2, ntuple(_->:, nx-1)...] .+= 0.1
        bslLD.advectExB!(eh, gh, t, bslLD.ScalarField(φ))
        @test bslLD._fold_walls!(copy(eh.data), PointMirror()) ≈ eh.data rtol = 1e-14
        # the bracket of a full-orbit species would need the v⊥ reversal
        ions = pm_pair(gh, gd)[1]
        @test_throws ArgumentError bslLD.exb_bracket(ions, bslLD.ScalarField(φ), gh)
    end

    @testset "moment predictor and Jacobian = the doubled box, nx = $nx" for nx in (2, 3)
        gh, gd = pm_grids(nx; Ny = 8)
        sh, sd = pm_pair(gh, gd)
        φ = 0.05 .* pm_field(gh)
        t = bslLD.SimulationTime(0.25, 0.25; phase = 0.3)
        g = bslLD._es_geometry(gh, φ; boundary = PointMirror())
        Eh, Ed = bslLD.es_field(φ, gh, g), bslLD.es_field(pm_double(φ), gd)
        δ = pm_field(gh; ph = 1.1)
        δh, δd = bslLD.es_field(δ, gh, g), bslLD.es_field(pm_double(δ), gd)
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

    # Whole steps. GMRES and Anderson weight the wall nodes differently on the half box (their inner products), so the iterates agree only
    # once the corrections have converged: with 4 of them φ differs by 1e-8 … 1e-5, with these by 1e-9.
    # `nsteps` steps of ions and FullDK electrons (T_e(x1), both filters); the potential, f and F on the half box.
    function pm_run(
        walls,
        gh,
        gd;
        nsteps,
        corrections = 8,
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
            boundary = walls ? pm_walls(nx) : Periodic(),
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
        push!(
            cases,
            (; nsteps = 6, ion_response = :push, corrections = 16, method = Lagrange(6)),
        )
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

    @testset "the ES step takes its boundaries from the species" begin
        gh, gd = pm_grids(2)
        n = bslLD.compute_density(pm_pair(gh, gd)[1].dist, gh).data
        W, P = pm_walls(2), (Periodic(), Periodic())
        el(b) = bslLD.Species(
            bslLD.FullDK(gh, n; T_e = 1.0, Nv = 4, boundary = b);
            q = -1.0,
            m = 1 / 3670,
        )
        ions(b; kw...) = pm_species(gh, pm_ions(gh); boundary = b, kw...)
        init(sp...; kw...) = bslLD.init_fields(sp, gh, bslLD.ESChargeForm(; kw...))
        @test init(ions(W), el(W)) isa bslLD.FieldSolution
        @test_throws ArgumentError init(ions(W), el(P))
        @test_throws ArgumentError init(ions(P), el(W))
        M = (Mirror(), Periodic())
        @test_throws ArgumentError init(ions(M; method = Lagrange(4)))
        lag = ions(W; method = Lagrange(4))
        @test_throws ArgumentError init(lag, el(W); ion_response = :moments)
        @test init(lag, el(W); ion_response = :push) isa bslLD.FieldSolution
    end
end
