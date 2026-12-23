# Device results of the kinetic engine (Fourier sweeps in chunks, padded E×B push, moments) equal the
# CPU results to round-off, on the backend named by BSLLD_BACKEND (amdgpu, cuda). The CPU reference and
# the device run share one process, so the workspace caches (keyed by shape and eltype, not by array type) are emptied
# between them.
using Test
using LinearAlgebra: norm
include("fixtures.jl")

const _backend_name = lowercase(get(ENV, "BSLLD_BACKEND", ""))
_backend_name in ("amdgpu", "cuda") ||
    error("BSLLD_BACKEND must be amdgpu or cuda, got \"$_backend_name\"")

# The GPU package is loaded at top level, so that the functions below see it (world age). A requested device that is
# missing is an error, not a skipped test.
_backend_name == "amdgpu" ? (@eval Main using AMDGPU) : (@eval Main using CUDA)

function _clear_workspace_caches!()
    empty!(parentmodule(bslLD.ScalarField)._spectral_ws_cache)   # PlasmaCore
    empty!(bslLD._plan_cache)
    return nothing
end

function _use_device!(name)
    if name == "amdgpu"
        bslLD.amdgpu_available() || error("BSLLD_BACKEND=amdgpu, but no usable AMD GPU")
        bslLD.use_amdgpu!()
        Main.AMDGPU.allowscalar(false)
    else
        bslLD.cuda_available() || error("BSLLD_BACKEND=cuda, but no usable NVIDIA GPU")
        bslLD.use_cuda!()
        Main.CUDA.allowscalar(false)
    end
    return nothing
end

_reldiff(a, b) = norm(a .- b) / max(norm(b), floatmin())

function _backend_cases()
    out = Dict{String,Array{Float64}}()
    grid, t = kinetic_grid([8, 6, 5, 6, 5, 4], 3), kinetic_time()
    E, φ = kinetic_E(grid), kinetic_φ(grid)
    function change(push!)
        sp = kinetic_species(grid)
        f0 = Array(sp.dist.data)
        push!(sp)
        return Array(sp.dist.data) .- f0
    end
    # Fourier sweeps: all of f at once and in chunks, x and v.
    for nc in (1, 8)
        method = bslLD.Fourier(chunks = nc)
        out["sweeps chunks=$nc Δf"] = change() do sp
            bslLD.advectV!(sp, grid, t, E; method)
            bslLD.advectX!(sp, grid, t; method)
        end
    end
    # E×B RK4 push, collocation and padded (in chunks).
    for dealias in (bslLD.Collocation(), bslLD.Padded(chunks = 1), bslLD.Padded(chunks = 4))
        out["exb_rk4 $dealias Δf"] =
            change(sp -> bslLD.exb_rk4!(sp.dist, φ, grid, 0.5; dealias))
    end
    # Moments.
    sp = kinetic_species(grid)
    out["density"] = Array(bslLD.compute_density(sp.dist, grid).data)
    J = bslLD.compute_current(sp.dist, grid)
    ρ, Jφ = bslLD.moments_at(sp, grid, 0.9)
    out["moments_at ρ"] = Array(ρ)
    for a = 1:3
        out["current $a"] = Array(J[a].data)
        out["moments_at J$a"] = Array(Jφ[a])
    end
    return out
end

@testset "backend: $_backend_name results equal the CPU" begin
    _clear_workspace_caches!()
    bslLD.use_cpu!()
    ref = _backend_cases()
    _clear_workspace_caches!()
    dev = try
        _use_device!(_backend_name)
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
end
