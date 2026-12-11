# Point-mirror walls with the exact Fourier x push (PointMirror() with Fourier(), advectorPointMirror.jl, through the
# adapter PointMirrorKinetic, point_mirror.jl): the half-box
# species against the periodic Fourier species of the doubled box started from the point-extended state, to round-off: one
# and two free-streaming shifts (with the density between), the moment predictor, and coupled steps with FullDK electrons
# (`:push` and `:moments`, with and without merged half-steps).

# 3x3v: half box [0, L] (N1 nodes, walls on nodes 1 and N1), doubled box [0, 2L) (2N1 − 2 nodes), x2 periodic with a node
# at 0, x3 periodic; v⊥ symmetric grids.
function pmf_grids(; N1 = 9, Ny = 4, Nz = 4, Nv = 8, vm = 5.0, L = 12.0, Ly = 9.0, Lz = 300.0)
    Δ = L / (N1 - 1)
    lo = [0.0, 0.0, 0.0, -vm, -vm, -vm]
    gh = bslLD.Grid(lo, [L + Δ, Ly, Lz, vm, vm, vm], [N1, Ny, Nz, Nv, Nv, Nv], 3, 1.0, 3)
    gd = bslLD.Grid(lo, [2L, Ly, Lz, vm, vm, vm], [2N1 - 2, Ny, Nz, Nv, Nv, Nv], 3, 1.0, 3)
    return gh, gd, L, Ly, Lz
end

# f on the half box: the equilibrium-like n(x + v_y) M(v) (point-symmetric about both walls) times (1 + ε g), g with x, y,
# z and v structure; the wall nodes symmetrised; and its point extension (x, y, v⊥) → (2L − x, −y, −v⊥) on the doubled box.
function pmf_state(gh, gd, L, Ly, Lz; ε = 0.1)
    x, y, z, v = collect(gh.xaxes[1]), collect(gh.xaxes[2]), collect(gh.xaxes[3]), collect(gh.vaxes[1])
    N1, Ny, Nz, Nv = length(x), length(y), length(z), length(v)
    M = exp.(-v .^ 2 ./ 2)
    M ./= sum(M) * gh.delta[4]
    f = [exp(0.2 * cos(π * (x[i] + v[b]) / L)) *
         (1 + ε * (sin(2π * y[j] / Ly + 0.3) * cos(π * x[i] / L + 0.2) * (1 + 0.3cos(2π * z[l] / Lz)) +
                   0.5 * v[a] * sin(2π * y[j] / Ly) + 0.3 * v[b] * cos(π * x[i] / L) + 0.2 * v[c] * sin(2π * z[l] / Lz))) *
         M[a] * M[b] * M[c] for i in 1:N1, j in 1:Ny, l in 1:Nz, a in 1:Nv, b in 1:Nv, c in 1:Nv]
    jf = [mod(-(j - 1), Ny) + 1 for j in 1:Ny]
    for i in (1, N1)
        w = f[i:i, :, :, :, :, :]
        f[i:i, :, :, :, :, :] .= (w .+ w[:, jf, :, end:-1:1, end:-1:1, :]) ./ 2
    end
    fd = vcat(f, f[N1-1:-1:2, jf, :, end:-1:1, end:-1:1, :])
    mk(a, xb) = (sf = bslLD.ScalarField(copy(a));
                 bslLD.Species(1.0, 1.0, bslLD.Kinetic(bslLD.DistributionGridImpl{3,3,bslLD.Cart,typeof(sf)}(sf);
                                                         x_boundary = xb)))
    sh = mk(f, :point_mirror)
    return bslLD.Species(1.0, 1.0, bslLD.PointMirrorKinetic(sh, gh, gd)), sh, mk(fd, :periodic)
end
pmf_rel(a, b) = maximum(abs, a .- b) / maximum(abs, b)

@testset "point-mirror walls, Fourier x push" begin
    gh, gd, L, Ly, Lz = pmf_grids()
    N1 = length(gh.xaxes[1])
    old = bslLD.FREE_STREAMING[]
    try
        bslLD.FREE_STREAMING[] = :fused
        @testset "free streaming = the doubled-box push" begin
            for (dt, phase) in ((0.3, 0.0), (0.7, 0.9))
                spm, sh, sd = pmf_state(gh, gd, L, Ly, Lz)
                for half in (bslLD.FirstHalf(), bslLD.SecondHalf())
                    bslLD.push_free!(spm, gd, dt, half; phase)
                    bslLD.push_free!(sd, gd, dt, half; phase)
                    @test pmf_rel(sh.dist.data, sd.dist.data[1:N1, :, :, :, :, :]) < 1e-13
                end
            end
            # merged pair with the density after the first shift (es_charge_form's `_free_merge!`)
            spm, sh, sd = pmf_state(gh, gd, L, Ly, Lz)
            t1 = bslLD._kinetic_time(sd, gd, 0.4, 0.3, 0.75, 0.5)
            t2 = bslLD._kinetic_time(sd, gd, 0.4, 0.7, 0.25, 0.5)
            nm = bslLD._fused_advect_x!(spm, gd, (t1, t2); density_after = 1)
            nd = bslLD._fused_advect_x!(sd, gd, (t1, t2); density_after = 1)
            @test pmf_rel(sh.dist.data, sd.dist.data[1:N1, :, :, :, :, :]) < 1e-13
            @test pmf_rel(nm, nd) < 1e-13
            # the extended density is the point image of the half-box density
            @test pmf_rel(bslLD._charge_density(spm, gd, 0.0), bslLD._charge_density(sd, gd, 0.0)) < 1e-13
        end
        @testset "v⊥ pairs (PM_PAIR_VPERP), even and odd v grids" begin
            oldp = bslLD.PM_PAIR_VPERP[]
            try
                for Nv in (7, 8), pair in (true, false)
                    bslLD.PM_PAIR_VPERP[] = pair
                    g7 = pmf_grids(; Nv)
                    gh7, gd7 = g7[1], g7[2]
                    n7 = length(gh7.xaxes[1])
                    spm, sh, sd = pmf_state(g7...)
                    bslLD.push_free!(spm, gd7, 0.6, bslLD.FirstHalf(); phase = 0.4)
                    bslLD.push_free!(sd, gd7, 0.6, bslLD.FirstHalf(); phase = 0.4)
                    @test pmf_rel(sh.dist.data, sd.dist.data[1:n7, :, :, :, :, :]) < 1e-13
                    t1 = bslLD._kinetic_time(sd, gd7, 0.4, 0.3, 0.75, 0.5)
                    t2 = bslLD._kinetic_time(sd, gd7, 0.4, 0.7, 0.25, 0.5)
                    nm = bslLD._fused_advect_x!(spm, gd7, (t1, t2); density_after = 1)
                    nd = bslLD._fused_advect_x!(sd, gd7, (t1, t2); density_after = 1)
                    @test pmf_rel(sh.dist.data, sd.dist.data[1:n7, :, :, :, :, :]) < 1e-13
                    @test pmf_rel(nm, nd) < 1e-13
                    nvp = size(sh.dist.data, 4)            # v nodes per axis (the grid includes both ends)
                    fb = bslLD._pm_fused_buffers(bslLD._get_plan(sh.dist, gh7), sh.dist, gh7)
                    @test size(fb.sd, 4) == (pair ? (nvp^2 + 1) ÷ 2 : nvp)
                end
            finally
                bslLD.PM_PAIR_VPERP[] = oldp
            end
        end
        @testset "moment predictor = the doubled-box predictor" begin
            spm, sh, sd = pmf_state(gh, gd, L, Ly, Lz)
            dt, phase = 0.25, 0.3
            solver = bslLD.ESChargeForm(; variable_coefficients = true, ion_response = :moments, ion_moment_order = 5)
            bslLD.push_free!(spm, gd, dt, bslLD.FirstHalf(); phase); bslLD.push_free!(sd, gd, dt, bslLD.FirstHalf(); phase)
            Pm = bslLD._moment_predictor(spm, gd, dt, phase, solver)
            Pd = bslLD._moment_predictor(sd, gd, dt, phase, solver)
            @test Pm isa bslLD._MomentPredictor && Pm.xw === nothing
            xd, yd, zd = collect.(gd.xaxes)
            φ = [0.05 * (cos(π * xd[i] / L) * cos(2π * yd[j] / Ly) + 0.5sin(π * xd[i] / L) * sin(2π * yd[j] / Ly)) *
                 (1 + 0.5cos(2π * zd[l] / Lz)) for i in eachindex(xd), j in eachindex(yd), l in eachindex(zd)]
            g = bslLD._es_geometry(gd, φ, solver)
            E = bslLD.es_field(φ, gd, g)
            @test pmf_rel(bslLD._predict_density(Pm, E, g), bslLD._predict_density(Pd, E, g)) < 1e-12
            Jm, Jd = bslLD._predict_density_jacobian(Pm, E, g), bslLD._predict_density_jacobian(Pd, E, g)
            @test pmf_rel(Jm(E), Jd(E)) < 1e-12
        end
        @testset "mode-symmetric preconditioners (ES_MODE_SYMMETRY) = all modes" begin
            μ, dt, phase = 1 / 3670, 0.05, 0.3
            spm, sh, sd = pmf_state(gh, gd, L, Ly, Lz; ε = 1e-3)
            ni = bslLD._species_density(sd, gd, 0.0)
            el = bslLD.Species(bslLD.FullDK(gd, ni; T_e = 1.0, Nv = 16); q = -1.0, m = μ)
            xd = collect(gd.xaxes[1])
            r = randn(size(ni))
            θ = 0.5 + 0.5dt
            oldm = bslLD.ES_MODE_SYMMETRY[]
            try
                for (ions, point) in ((spm, true), (sd, false))
                    species = (ions, el)
                    @test bslLD._es_point_symmetric(species) == point
                    solver = bslLD.ESChargeForm(; variable_coefficients = true, precondition_every = 2)
                    g = bslLD._es_geometry(gd, ni, solver)
                    r̂ = bslLD._es_fft(r, g)
                    bslLD.ES_MODE_SYMMETRY[] = true
                    Wr = bslLD._es_reused_preconditioner(species, gd, solver, g, dt, phase, θ, size(ni))
                    @test Wr isa bslLD._ESModeOps
                    @test size(Wr.W, 3) == (point ? 4 : 5)            # 9 non-Nyquist modes of 4 × 4: 5 conj classes, 4 with P
                    bslLD.ES_MODE_SYMMETRY[] = false
                    ops = bslLD._es_operators(species, gd, solver, g, dt, phase)
                    Wf = bslLD._es_inverses(ops.A .+ ops.P ./ θ, g)
                    a, b = bslLD._es_batched_apply(Wr, r̂), bslLD._es_batched_apply(Wf, r̂)
                    @test maximum(abs, a .- b) / maximum(abs, b) < 1e-10
                    md = bslLD._drift_species(species)
                    cp = solver.w * md.m / gd.b0^2
                    bslLD.ES_MODE_SYMMETRY[] = true
                    Qr = bslLD._es_reused_qn_preconditioner(md, gd, solver, g, phase, cp, size(ni); point)
                    Qf = bslLD._es_qn_preconditioner(md, gd, g, phase, cp)
                    a, b = bslLD._es_batched_apply(Qr, r̂), bslLD._es_batched_apply(Qf, r̂)
                    @test maximum(abs, a .- b) / maximum(abs, b) < 1e-10
                end
            finally
                bslLD.ES_MODE_SYMMETRY[] = oldm
            end
        end
        @testset "steps with FullDK electrons = the doubled box" begin
            μ, dt = 1 / 3670, 0.05
            function run(resp, merge, which; nsteps = 4)
                spm, sh, sd = pmf_state(gh, gd, L, Ly, Lz; ε = 1e-4)
                ions = which === :pm ? spm : sd
                ni = bslLD._species_density(sd, gd, 0.0)
                xd, yd, zd = collect.(gd.xaxes)
                pert = [1 + 1e-5 * (cos(π * xd[i] / L) * cos(2π * yd[j] / Ly) + 0.5 * sin(π * xd[i] / L) * sin(2π * yd[j] / Ly)) *
                        cos(2π * zd[l] / Lz) for i in eachindex(xd), j in eachindex(yd), l in eachindex(zd)]
                el = bslLD.Species(bslLD.FullDK(gd, ni .* pert; T_e = 1.0, Nv = 16); q = -1.0, m = μ)
                z3() = bslLD.VectorField([bslLD.ScalarField(zeros(size(ni))) for _ in 1:3])
                sol = bslLD.FieldSolution(z3(), z3())
                solver = bslLD.ESChargeForm(; variable_coefficients = true, ion_response = resp, ion_moment_order = 5,
                                            merge_free = merge, rtol = 1e-12)
                bslLD.es_quasineutral_phi!(sol, (ions, el), gd, solver)
                for n in 1:nsteps
                    bslLD.step_es_charge_form!((ions, el), sol, gd, solver, dt; phase = (n - 1) * dt, damping_rate = 0.5,
                                               corrections = 4)
                end
                bslLD.es_sync_free!((ions,), gd, solver)
                fi = which === :pm ? sh.dist.data : sd.dist.data[1:N1, :, :, :, :, :]
                (copy(sol.phi.data), copy(fi))
            end
            for resp in (:push, :moments), merge in (false, true)
                φm, fm = run(resp, merge, :pm)
                φd, fd = run(resp, merge, :dbl)
                fl = maximum(abs, φd .- sum(φd; dims = (2, 3)) ./ (size(φd, 2) * size(φd, 3)))
                @test maximum(abs, φm .- φd) / fl < 1e-8
                @test pmf_rel(fm, fd) < 1e-12
            end
        end
    finally
        bslLD.FREE_STREAMING[] = old
    end
end
