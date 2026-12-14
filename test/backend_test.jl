# Device results of the kinetic engine (Fourier sweeps in chunks, fused free streaming, padded E×B push, moments) equal the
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

function _backend_cases()
    out = Dict{String,Array{Float64}}()
    t = bslLD.SimulationTime(0.05, 0.05)
    t.phase = 0.7
    # Fourier sweeps: all of f at once and in chunks, x and v.
    for nc in (1, 8)
        sp, grid, E, _ = _backend_kinetic_setup()
        f0 = _host(sp.dist.data)
        bslLD.advectV!(sp, grid, t, E; chunks = nc)
        bslLD.advectX!(sp, grid, t; chunks = nc)
        out["sweeps chunks=$nc Δf"] = _host(sp.dist.data) .- f0
    end
    # Fused free streaming of one shift and of a merged pair with the density between them.
    sp, grid, _, _ = _backend_kinetic_setup()
    f0 = _host(sp.dist.data)
    t2 = bslLD.SimulationTime(0.05, 0.05)
    t2.phase = 0.75
    n = bslLD._fused_advect_x!(sp, grid, (t, t2); density_after = 1)
    out["fused pair Δf"] = _host(sp.dist.data) .- f0
    out["fused pair density"] = _host(n)
    # E×B RK4 push, collocation and padded (in batches).
    for (dealias, batches) in ((false, 8), (:pad, 1), (:pad, 4))
        sp, grid, _, φ = _backend_kinetic_setup()
        f0 = _host(sp.dist.data)
        bslLD.exb_rk4!(sp.dist, φ, grid, 0.5; dealias, batches)
        out["exb_rk4 dealias=$dealias batches=$batches Δf"] = _host(sp.dist.data) .- f0
    end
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
            @test d < 1e-12
        end
    else
        @info "backend $_backend_name not available: device comparison skipped"
    end
end
