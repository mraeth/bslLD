# Device results of the implicit-E×B pieces equal the CPU results to round-off, on the backend named by
# BSLLD_BACKEND (cpu, amdgpu, cuda; default cpu). The CPU reference and the device run share one process, so
# the workspace caches (keyed by shape and eltype, not by array type) are emptied between them.
using Test
using LinearAlgebra: norm

const _backend_name = lowercase(get(ENV, "BSLLD_BACKEND", "cpu"))
_backend_name in ("cpu", "amdgpu", "cuda") || error("BSLLD_BACKEND must be cpu, amdgpu or cuda, got $_backend_name")

# The GPU package is loaded at top level, so that the functions below see it (world age).
const _gpu_pkg = Dict("amdgpu" => :AMDGPU, "cuda" => :CUDA)
if haskey(_gpu_pkg, _backend_name)
    try
        Core.eval(Main, :(using $(_gpu_pkg[_backend_name])))
    catch err
        @info "backend $_backend_name: $(_gpu_pkg[_backend_name]) could not be loaded" err
    end
end

function _clear_workspace_caches!()
    empty!(parentmodule(bslLD.ScalarField)._spectral_ws_cache)   # PlasmaCore
    empty!(bslLD._solver_workspace_cache)
    empty!(bslLD._plan_cache)
    empty!(bslLD._exb_plan_cache)
    return nothing
end

# Returns true if the device backend is active.
function _use_device!(name)
    name == "cpu" && (bslLD.use_cpu!(); return true)
    isdefined(Main, _gpu_pkg[name]) || return false
    if name == "amdgpu"
        bslLD.amdgpu_available() || return false
        bslLD.use_amdgpu!()
        Main.AMDGPU.allowscalar(false)
    else
        bslLD.cuda_available() || return false
        bslLD.use_cuda!()
        Main.CUDA.allowscalar(false)
    end
    return true
end

_host(a) = Array(a)
_reldiff(a, b) = norm(a .- b) / max(norm(b), floatmin())

# Spatial (x, y, z) grid with one v∥ axis; φ and n0 with a profile in x and Fourier structure in y, z.
function _backend_dk_setup(; L = 100.0, N = (8, 8, 4), a = 0.05)
    grid = bslLD.Grid([0.0, 0.0, 0.0, -1.0], [L, L, L, 1.0], [N..., 2], 3, 1.0, 3)
    x, y, z = collect.(grid.xaxes)
    φ = [a * sin(2π * x[i] / L + 0.3) * cos(2π * (y[j] / L + z[l] / L)) for i in 1:N[1], j in 1:N[2], l in 1:N[3]]
    n0 = [exp(0.05L / 2π * sin(2π * x[i] / L)) * (1 + 0.1 * cos(2π * y[j] / L + 0.2)) * (1 + 0.1 * sin(2π * z[l] / L))
          for i in 1:N[1], j in 1:N[2], l in 1:N[3]]
    return grid, φ, n0
end

function _backend_cases()
    μ = 1 / 3670
    out = Dict{String,Array{Float64}}()
    F(sp) = getfield(sp, :model).dist.data
    # Pushes are compared by their increment f − f0, which is small against f.
    Δ(f, f0) = _host(f) .- f0

    # E×B RK4 push with and without 2/3 dealiasing; frozen φ.
    grid, φa, n0 = _backend_dk_setup()
    for dealias in (false, true, :pad)
        el = bslLD.Species(bslLD.FullDK(grid, n0; T_e = 1.0, Nv = 16, exb = :rk4, dealias); q = -1.0, m = μ)
        f0 = _host(F(el))
        bslLD.push_drift!(el, bslLD.ScalarField(φa), grid, 0.5)
        out["exb_rk4 dealias=$dealias Δf"] = Δ(F(el), f0)
    end

    # FullDK parallel streaming (k_z ≠ 0) and the symmetric C step (kick, E×B, kick).
    el = bslLD.Species(bslLD.FullDK(grid, n0; T_e = 1.0, Nv = 16, exb = :rk4, dealias = true); q = -1.0, m = μ)
    f0 = _host(F(el))
    bslLD.push_free!(el, grid, 0.3, bslLD.FirstHalf())
    out["FullDK push_free Δf"] = Δ(F(el), f0)
    Ef = bslLD.es_field(φa, grid)
    E = bslLD.VectorField([bslLD.ScalarField(Ef[d].data) for d in 1:3])
    f0 = _host(F(el))
    bslLD._push_stage!(el, E, bslLD.ScalarField(φa), grid, 0.3; phase = 0)
    out["FullDK _push_stage Δf"] = Δ(F(el), f0)
    ρ, J = bslLD.moments_at(el, grid, 0.0)
    out["FullDK moments ρ"] = _host(ρ)
    out["FullDK moments J∥"] = _host(J[3])

    # 3x1v electrons on a fixed background, k_z ≠ 0: one charge-form step (variable coefficients, GMRES, the
    # parallel-streaming factor of the stage operator).
    el = bslLD.Species(bslLD.FullDK(grid, n0; T_e = 1.0, Nv = 16, exb = :rk4, dealias = true); q = -1.0, m = μ)
    nb = n0 .* (1 .+ 1e-4 .* φa ./ maximum(abs, φa))
    zk() = bslLD.VectorField([bslLD.ScalarField(zeros(size(n0))) for _ in 1:3])
    sol = bslLD.FieldSolution(zk(), zk())
    solver = bslLD.ESChargeForm(; background = nb, variable_coefficients = true)
    bslLD.es_quasineutral_phi!(sol, (el,), grid, solver)
    fe0 = _host(F(el))
    φm = bslLD.step_es_charge_form!((el,), sol, grid, solver, 0.1; damping_rate = 1.0, corrections = 2)
    out["step 3x1v k_z φm"] = _host(φm)
    out["step 3x1v k_z φ"] = _host(sol.phi.data)
    out["step 3x1v k_z Δf_e"] = Δ(F(el), fe0)

    # The same with walls along x1 (Mirror() grid, φ = 0 on the walls).
    N1 = 9
    gw = bslLD.Grid([0.0, 0.0, 0.0, -1.0], [N1 * 100.0 / (N1 - 1), 100.0, 100.0, 1.0], [N1, 8, 4, 2], 3, 1.0, 3)
    xw, yw, zw = collect.(gw.xaxes)
    nw = [exp(0.1 * cos(π * xw[i] / 100)) * (1 + 0.1 * sin(2π * zw[l] / 100)) for i in 1:N1, j in 1:8, l in 1:4]
    nbw = nw .* [1 + 1e-4 * sin(2π * xw[i] / 100) * cos(2π * (yw[j] + zw[l]) / 100) for i in 1:N1, j in 1:8, l in 1:4]
    el = bslLD.Species(bslLD.FullDK(gw, nw; T_e = 1.0, Nv = 16, exb = :rk4, dealias = :pad, x_boundary = :mirror);
                       q = -1.0, m = μ)
    zw3() = bslLD.VectorField([bslLD.ScalarField(zeros(size(nw))) for _ in 1:3])
    sol = bslLD.FieldSolution(zw3(), zw3())
    solver = bslLD.ESChargeForm(; background = nbw, variable_coefficients = true, x_boundary = :dirichlet)
    bslLD.es_quasineutral_phi!(sol, (el,), gw, solver)
    out["walls es_quasineutral_phi φ"] = _host(sol.phi.data)
    fe0 = _host(F(el))
    φm = bslLD.step_es_charge_form!((el,), sol, gw, solver, 0.1; damping_rate = 1.0, corrections = 3)
    out["walls step φm"] = _host(φm)
    out["walls step φ"] = _host(sol.phi.data)
    out["walls step Δf_e"] = Δ(F(el), fe0)

    # 3x1v electrons with Boltzmann ions (`ESChargeForm(adiabatic)`), k_z ≠ 0: quasineutral φ and one step.
    grid, φa, _ = _backend_dk_setup()
    xa, La = collect(grid.xaxes[1]), grid.max[1] - grid.min[1]
    na = [exp(0.05La / 2π * sin(2π * x / La)) for x in xa]
    Ta = [1 + 0.1 * cos(2π * x / La) for x in xa]
    el = bslLD.Species(bslLD.FullDK(grid, na .* (1 .+ 1e-3 .* φa ./ maximum(abs, φa)); T_e = 1.0, Nv = 16, exb = :rk4,
                                    dealias = :pad); q = -1.0, m = μ)
    sol = bslLD.FieldSolution(zk(), zk())
    solver = bslLD.ESChargeForm(; adiabatic = (n = na, T = Ta), variable_coefficients = true)
    bslLD.es_quasineutral_phi!(sol, (el,), grid, solver)
    out["es_quasineutral adiabatic φ"] = _host(sol.phi.data)
    fe0 = _host(F(el))
    φm = bslLD.step_es_charge_form!((el,), sol, grid, solver, 0.1; damping_rate = 1.0, corrections = 3)
    out["step adiabatic φm"] = _host(φm)
    out["step adiabatic φ"] = _host(sol.phi.data)
    out["step adiabatic Δf_e"] = Δ(F(el), fe0)

    # Kinetic ions (2x3v) with FullDK electrons: quasineutral φ and one charge-form step with variable
    # coefficients (GMRES) and the dealiased RK4 E×B push.
    Nx, Ny, Nv, Lx, vm = 16, 8, 8, 100.0, 5.0
    grid = bslLD.Grid([0.0, 0.0, -vm, -vm, -vm], [Lx, 100.0, vm, vm, vm], [Nx, Ny, Nv, Nv, Nv], 2, 1.0, 3)
    x, y, v = collect(grid.xaxes[1]), collect(grid.xaxes[2]), collect(grid.vaxes[1])
    M = exp.(-v .^ 2 ./ 2)
    M ./= sum(M) * grid.delta[3]
    Nprof(X) = exp(0.05Lx / 2π * sin(2π * X / Lx))
    f = [Nprof(x[i] + v[b]) * M[a_] * M[b] * M[c] for i in 1:Nx, j in 1:Ny, a_ in eachindex(v), b in eachindex(v), c in eachindex(v)]
    f1 = copy(f)                      # ScalarField wraps a host array without copying; the step changes it
    sf = bslLD.ScalarField(f)
    ions = bslLD.Species(1.0, 1.0, bslLD.DistributionGridImpl{2,3,bslLD.Cart,typeof(sf)}(sf))
    ni = _host(bslLD.compute_density(ions.dist, grid).data)
    ne = ni .* [1 + 1e-3 * cos(2π * y[j] / 100 + 0.3) * sin(4π * x[i] / Lx) for i in 1:Nx, j in 1:Ny]
    el = bslLD.Species(bslLD.FullDK(grid, ne; T_e = 1.0, Nv = 4, exb = :rk4, dealias = true); q = -1.0, m = μ)
    z3() = bslLD.VectorField([bslLD.ScalarField(zeros(Nx, Ny)) for _ in 1:3])
    sol = bslLD.FieldSolution(z3(), z3())
    solver = bslLD.ESChargeForm(; variable_coefficients = true)
    bslLD.es_quasineutral_phi!(sol, (ions, el), grid, solver)
    out["es_quasineutral_phi φ"] = _host(sol.phi.data)
    fi0, fe0 = _host(ions.dist.data), _host(F(el))
    φm = bslLD.step_es_charge_form!((ions, el), sol, grid, solver, 0.05; damping_rate = 1.0, corrections = 2)
    out["step_es_charge_form φm"] = _host(φm)
    out["step_es_charge_form φ"] = _host(sol.phi.data)
    out["step_es_charge_form Δf_i"] = Δ(ions.dist.data, fi0)
    out["step_es_charge_form Δf_e"] = Δ(F(el), fe0)

    # The same step from the same state with the ions predicted from their moments (ion_response = :moments, order 5).
    sf = bslLD.ScalarField(f1)
    ions = bslLD.Species(1.0, 1.0, bslLD.DistributionGridImpl{2,3,bslLD.Cart,typeof(sf)}(sf))
    el = bslLD.Species(bslLD.FullDK(grid, ne; T_e = 1.0, Nv = 4, exb = :rk4, dealias = true); q = -1.0, m = μ)
    sol = bslLD.FieldSolution(z3(), z3())
    solver = bslLD.ESChargeForm(; variable_coefficients = true, ion_response = :moments, ion_moment_order = 5)
    bslLD.es_quasineutral_phi!(sol, (ions, el), grid, solver)
    φm = bslLD.step_es_charge_form!((ions, el), sol, grid, solver, 0.05; damping_rate = 1.0, corrections = 2)
    out["step_es_charge_form moments φm"] = _host(φm)
    out["step_es_charge_form moments Δf_i"] = Δ(ions.dist.data, fi0)

    # Two steps from the same state with the merged, fused free streaming of the ions (merge_free), then es_sync_free!.
    sf = bslLD.ScalarField(copy(fi0))                 # f1 may have been changed in place by the case above (CPU)
    ions = bslLD.Species(1.0, 1.0, bslLD.DistributionGridImpl{2,3,bslLD.Cart,typeof(sf)}(sf))
    el = bslLD.Species(bslLD.FullDK(grid, ne; T_e = 1.0, Nv = 4, exb = :rk4, dealias = true); q = -1.0, m = μ)
    sol = bslLD.FieldSolution(z3(), z3())
    solver = bslLD.ESChargeForm(; variable_coefficients = true, merge_free = true)
    bslLD.es_quasineutral_phi!(sol, (ions, el), grid, solver)
    for ph in (0.0, 0.05)
        bslLD.step_es_charge_form!((ions, el), sol, grid, solver, 0.05; phase = ph, damping_rate = 1.0, corrections = 2)
    end
    out["step_es_charge_form merged φ"] = _host(sol.phi.data)
    bslLD.es_sync_free!((ions, el), grid, solver)
    out["step_es_charge_form merged Δf_i"] = Δ(ions.dist.data, fi0)

    # Moment predictor of walled ions (Lagrange(8), Mirror()): predicted density at a Dirichlet φ.
    Nw = 17
    gwi = bslLD.Grid([0.0, 0.0, -vm, -vm, -vm], [Nw * Lx / (Nw - 1), 100.0, vm, vm, vm], [Nw, Ny, Nv, Nv, Nv], 2, 1.0, 3)
    xw = collect(gwi.xaxes[1])
    fw = [Nprof(xw[i] + v[b]) * M[a_] * M[b] * M[c] for i in 1:Nw, j in 1:Ny, a_ in eachindex(v), b in eachindex(v), c in eachindex(v)]
    sfw = bslLD.ScalarField(fw)
    iw = bslLD.Species(1.0, 1.0, bslLD.Kinetic(bslLD.DistributionGridImpl{2,3,bslLD.Cart,typeof(sfw)}(sfw); x_boundary = :mirror))
    φw = bslLD.backend_array([0.05 * sin(π * xw[i] / Lx) * cos(2π * y[j] / 100 + 0.2) + 0.02 * sin(2π * xw[i] / Lx) for i in 1:Nw, j in 1:Ny])
    gw2 = bslLD._es_geometry(gwi, φw; x_boundary = :dirichlet)
    bslLD.push_free!(iw, gwi, 0.25, bslLD.FirstHalf(); phase = 0.3)
    Pw = bslLD._moment_predictor(iw, gwi, 0.25, 0.3, 3)
    out["walls moment predictor n"] = _host(bslLD._predict_density(Pw, bslLD.es_field(φw, gwi, gw2), gw2))
    Jw = bslLD._predict_density_jacobian(Pw, bslLD.es_field(φw, gwi, gw2), gw2)
    δφw = bslLD.backend_array([0.03 * sin(π * xw[i] / Lx) * sin(4π * y[j] / 100 + 0.7) for i in 1:Nw, j in 1:Ny])
    out["walls moment predictor Jacobian"] = _host(Jw(bslLD.es_field(δφw, gwi, gw2)))

    # Point-mirror walls (3x3v, Fourier x push with v⊥ pairs, odd v grid: the self-paired v⊥ = 0 column): two merged :moments
    # steps with FullDK electrons on the doubled box, and the mode-symmetric stage preconditioner applied to a field.
    N1, Np, vp, Lp, Lyp, Lzp = 9, 4, 5.0, 12.0, 9.0, 300.0
    Δp = Lp / (N1 - 1)
    lop = [0.0, 0.0, 0.0, -vp, -vp, -vp]
    gph = bslLD.Grid(lop, [Lp + Δp, Lyp, Lzp, vp, vp, vp], [N1, Np, Np, 6, 6, 6], 3, 1.0, 3)
    gpd = bslLD.Grid(lop, [2Lp, Lyp, Lzp, vp, vp, vp], [2N1 - 2, Np, Np, 6, 6, 6], 3, 1.0, 3)
    xp, yp, zp, vv = collect(gph.xaxes[1]), collect(gph.xaxes[2]), collect(gph.xaxes[3]), collect(gph.vaxes[1])
    Mp = exp.(-vv .^ 2 ./ 2); Mp ./= sum(Mp) * gph.delta[4]
    fp = [exp(0.2 * cos(π * (xp[i] + vv[b]) / Lp)) *
          (1 + 0.01 * (sin(2π * yp[j] / Lyp + 0.3) * cos(π * xp[i] / Lp + 0.2) * (1 + 0.3cos(2π * zp[l] / Lzp)) +
                       0.5 * vv[a_] * sin(2π * yp[j] / Lyp) + 0.2 * vv[c] * sin(2π * zp[l] / Lzp))) * Mp[a_] * Mp[b] * Mp[c]
          for i in 1:N1, j in 1:Np, l in 1:Np, a_ in eachindex(vv), b in eachindex(vv), c in eachindex(vv)]
    jf = [mod(-(j - 1), Np) + 1 for j in 1:Np]
    for i in (1, N1)                                  # the wall nodes are their own image
        w = fp[i:i, :, :, :, :, :]
        fp[i:i, :, :, :, :, :] .= (w .+ w[:, jf, :, end:-1:1, end:-1:1, :]) ./ 2
    end
    sfp = bslLD.ScalarField(bslLD.backend_array(fp))
    shp = bslLD.Species(1.0, 1.0, bslLD.Kinetic(bslLD.DistributionGridImpl{3,3,bslLD.Cart,typeof(sfp)}(sfp);
                                                x_boundary = :point_mirror))
    pm = bslLD.Species(1.0, 1.0, bslLD.PointMirrorKinetic(shp, gph, gpd))
    xd = collect(gpd.xaxes[1])
    pert = [1 + 1e-4 * (cos(π * xd[i] / Lp) * cos(2π * yp[j] / Lyp) + 0.5 * sin(π * xd[i] / Lp) * sin(2π * yp[j] / Lyp)) *
            cos(2π * zp[l] / Lzp) for i in eachindex(xd), j in 1:Np, l in 1:Np]
    nip = _host(bslLD._species_density(pm, gpd, 0.0))
    elp = bslLD.Species(bslLD.FullDK(gpd, nip .* pert; T_e = 1.0, Nv = 8); q = -1.0, m = μ)
    zp3() = bslLD.VectorField([bslLD.ScalarField(zeros(size(nip))) for _ in 1:3])
    solp = bslLD.FieldSolution(zp3(), zp3())
    solverp = bslLD.ESChargeForm(; variable_coefficients = true, merge_free = true, ion_response = :moments,
                                 ion_moment_order = 5, precondition_every = 2, rtol = 1e-12)
    bslLD.es_quasineutral_phi!(solp, (pm, elp), gpd, solverp)
    fp0 = _host(shp.dist.data)
    for ph in (0.0, 0.05)
        bslLD.step_es_charge_form!((pm, elp), solp, gpd, solverp, 0.05; phase = ph, damping_rate = 0.5, corrections = 3)
    end
    out["step point mirror merged φ"] = _host(solp.phi.data)
    bslLD.es_sync_free!((pm, elp), gpd, solverp)
    out["step point mirror merged Δf_i"] = Δ(shp.dist.data, fp0)
    gp = bslLD._es_geometry(gpd, solp.phi.data, solverp)
    rp = bslLD.backend_array([sin(1.3i + 0.7j) * cos(0.9l + 0.4i) for i in eachindex(xd), j in 1:Np, l in 1:Np])
    Wp = solverp.pcache[].W
    Wp isa bslLD._ESModeOps || error("the point-mirror stage preconditioner is not mode-symmetric")
    out["step point mirror preconditioner"] = _host(bslLD._es_precondition(rp, Wp, gp))
    return out
end

@testset "backend: $_backend_name results equal the CPU" begin
    _clear_workspace_caches!()
    bslLD.use_cpu!()
    ref = _backend_cases()
    _clear_workspace_caches!()
    if _use_device!(_backend_name)
        dev = try
            _backend_cases()
        finally
            _clear_workspace_caches!()
            bslLD.use_cpu!()
        end
        for k in sort(collect(keys(ref)))
            d = _reldiff(dev[k], ref[k])
            @info "backend $_backend_name: $k" reldiff = d norm = norm(ref[k])
            @test norm(ref[k]) > 0
            @test d < (startswith(k, "step") || startswith(k, "es_") || startswith(k, "walls") ? 1e-9 : 1e-12)
        end
    else
        @info "backend $_backend_name not available: device comparison skipped"
    end
end
