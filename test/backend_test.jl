# Device results of the kinetic engine (Fourier sweeps in chunks, padded E×B push, moments) equal the
# CPU results to round-off, on the backend named by BSLLD_BACKEND (cpu, amdgpu, cuda; default cpu). The CPU reference and
# the device run share one process, so the workspace caches (keyed by shape and eltype, not by array type) are emptied
# between them.
using Test
using LinearAlgebra: norm

const _backend_name = lowercase(get(ENV, "BSLLD_BACKEND", "cpu"))
_backend_name in ("cpu", "amdgpu", "cuda") ||
    error("BSLLD_BACKEND must be cpu, amdgpu or cuda, got $_backend_name")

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

# A 3x3v kinetic species with smooth f, and a field E and potential φ with structure in x, y.
function _backend_kinetic_setup()
    grid = bslLD.Grid(
        [0.0, 0.0, 0.0, -4.0, -4.0, -4.0],
        [10.0, 7.0, 30.0, 4.0, 4.0, 4.0],
        [8, 6, 5, 6, 5, 4],
        3,
        1.0,
        3,
    )
    dims = Tuple(length.((grid.xaxes..., grid.vaxes...)))
    sp = bslLD.Distribution(grid, 0.01)
    r = [sin(0.37i) for i = 1:prod(dims)]
    sp.dist.data .= bslLD.backend_array(reshape(1 .+ 0.3 .* r, dims))
    x, y = collect(grid.xaxes[1]), collect(grid.xaxes[2])
    nxs = Tuple(length.(grid.xaxes))
    E = bslLD.VectorField([
        bslLD.ScalarField(
            bslLD.backend_array([
                0.15i + 0.1sin(x[a]) + 0.05cos(y[b]) + 0.01c for
                a = 1:nxs[1], b = 1:nxs[2], c = 1:nxs[3]
            ]),
        ) for i = 1:3
    ])
    φ = bslLD.ScalarField(
        bslLD.backend_array([
            0.05sin(2π * x[a] / 10 + 0.3) * cos(2π * y[b] / 7) + 0.0c for
            a = 1:nxs[1], b = 1:nxs[2], c = 1:nxs[3]
        ]),
    )
    return sp, grid, E, φ
end

# Two ES charge-form steps (kinetic ions by the moment predictor, FullDK electrons, GMRES stage solves with a reused
# preconditioner, Anderson, merged free streaming): the potential and the ion f.
function _backend_es_steps()
    L, Nx, Ny, Nv, vm, μ = 40.0, 16, 8, 12, 6.0, 1 / 3670
    grid = bslLD.Grid(
        [0.0, 0.0, -vm, -vm, -vm],
        [L, L, vm, vm, vm],
        [Nx, Ny, Nv, Nv, Nv],
        2,
        1.0,
        3,
    )
    x, y, v = collect(grid.xaxes[1]), collect(grid.xaxes[2]), collect(grid.vaxes[1])
    M = exp.(-v .^ 2 ./ 2)
    M ./= sum(M) * grid.delta[3]
    f = [
        exp(0.2 * sin(2π * (x[i] + v[b]) / L)) * M[a] * M[b] * M[c] for
        i = 1:Nx, j = 1:Ny, a in eachindex(v), b in eachindex(v), c in eachindex(v)
    ]
    sf = bslLD.ScalarField(f)
    ions =
        bslLD.Species(1.0, 1.0, bslLD.DistributionGridImpl{2,3,bslLD.Cart,typeof(sf)}(sf))
    ni = bslLD.compute_density(ions.dist, grid).data
    ne =
        _host(ni) .*
        [1 + 1e-3 * cos(2π * y[j] / L + 0.3) * sin(4π * x[i] / L) for i = 1:Nx, j = 1:Ny]
    el = bslLD.Species(
        bslLD.FullDK(grid, ne; T_e = 1.0, Nv = 4, exb = :rk4, dealias = bslLD.Padded());
        q = -1.0,
        m = μ,
    )
    z3() = bslLD.VectorField([bslLD.ScalarField(zeros(Nx, Ny)) for _ = 1:3])
    sol = bslLD.FieldSolution(z3(), z3())
    solver = bslLD.ESChargeForm(;
        variable_coefficients = true,
        ion_response = :moments,
        precondition_every = 2,
        anderson = 1,
        merge_free = true,
        moment_chunks = 3,
    )
    bslLD.es_quasineutral_phi!(sol, (ions, el), grid, solver)
    for _ = 1:2
        bslLD.step_es_charge_form!((ions, el), sol, grid, solver, 0.25; damping_rate = 1.0)
    end
    bslLD.es_sync_free!((ions, el), grid, solver)
    return Dict(
        "es φ" => _host(sol.phi.data),
        "es ion f" => _host(ions.dist.data),
        "es electron F" => _host(el.dist.data),
    )
end

function _backend_cases()
    out = Dict{String,Array{Float64}}()
    t = bslLD.SimulationTime(0.05, 0.05)
    t.phase = 0.7
    # Fourier sweeps: all of f at once and in chunks, x and v.
    for nc in (1, 8)
        sp, grid, E, _ = _backend_kinetic_setup()
        f0 = _host(sp.dist.data)
        bslLD.advectV!(sp, grid, t, E; method = bslLD.Fourier(chunks = nc))
        bslLD.advectX!(sp, grid, t; method = bslLD.Fourier(chunks = nc))
        out["sweeps chunks=$nc Δf"] = _host(sp.dist.data) .- f0
    end
    # E×B RK4 push, collocation and padded (in batches).
    for dealias in
        (bslLD.Collocation(), bslLD.Padded(batches = 1), bslLD.Padded(batches = 4))
        sp, grid, _, φ = _backend_kinetic_setup()
        f0 = _host(sp.dist.data)
        bslLD.exb_rk4!(sp.dist, φ, grid, 0.5; dealias)
        out["exb_rk4 $dealias Δf"] = _host(sp.dist.data) .- f0
    end
    # Fused free streaming: a merged pair of shifts and the density after the first.
    sp, grid, _, _ = _backend_kinetic_setup()
    t1, t2 = bslLD._kinetic_time(sp, grid, 0.05, 0.7, 0.75, 0.5),
    bslLD._kinetic_time(sp, grid, 0.05, 0.9, 0.25, 0.5)
    n = bslLD._fused_advect_x!(sp, grid, (t1, t2); density_after = 1)
    out["fused f"] = _host(sp.dist.data)
    out["fused density"] = _host(n)
    # Moments.
    sp, grid, _, _ = _backend_kinetic_setup()
    out["density"] = _host(bslLD.compute_density(sp.dist, grid).data)
    J = bslLD.compute_current(sp.dist, grid)
    for a = 1:3
        out["current $a"] = _host(J[a].data)
    end
    ρ, Jφ = bslLD.moments_at(sp, grid, 0.9)
    out["moments_at ρ"] = _host(ρ)
    for a = 1:3
        out["moments_at J$a"] = _host(Jφ[a])
    end
    merge!(out, _backend_es_steps())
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
            @test d < (startswith(k, "es ") ? 1e-8 : 1e-12)     # GMRES: summation order
        end
    else
        @info "backend $_backend_name not available: device comparison skipped"
    end
end
