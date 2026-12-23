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

_host(a) = Array(a)

# Two ES charge-form steps in 3x3v (kinetic ions by the moment predictor, FullDK electrons with T_e(x1) and both filters, GMRES
# stage solves with a reused preconditioner, merged free streaming): the potential, the ion f and the electron F.
function _backend_es_steps()
    L, N, Nv, vm = (40.0, 40.0, 300.0), (8, 6, 4), 10, 6.0
    grid = bslLD.Grid(
        [zeros(3); fill(-vm, 3)],
        [L...; fill(vm, 3)],
        [N...; fill(Nv, 3)],
        3,
        1.0,
        3,
    )
    x, y, z = collect.(grid.xaxes)
    v = collect(grid.vaxes[1])
    M = exp.(-v .^ 2 ./ 2)
    M ./= sum(M) * grid.delta[4]
    f = [
        exp(0.2 * sin(2π * (x1 + b) / L[1])) * Ma * Mb * Mc for
        x1 in x, _ in y, _ in z, Ma in M, (b, Mb) in zip(v, M), Mc in M
    ]
    ions = bslLD.Species(bslLD.Kinetic(grid); q = 1.0, m = 1.0)
    ions.data .= bslLD.backend_array(f)
    ne =
        _host(bslLD.compute_density(ions.dist, grid).data) .* [
            1 +
            1e-5 *
            cos(2π * y2 / L[2] + 0.3) *
            sin(2π * x1 / L[1]) *
            (1 + 0.5cos(2π * z3 / L[3])) for x1 in x, y2 in y, z3 in z
        ]
    el = bslLD.Species(
        bslLD.FullDK(
            grid,
            bslLD.backend_array(ne);
            T_e = x1 -> 1 + 0.2cos(2π * x1 / L[1]),
            Nv = 15,
            vfilter = (36, 36),
            kyfilter = (0.5, 0.3, 2),
        );
        q = -1.0,
        m = 1 / 3670,
    )
    solver = bslLD.ESChargeForm(; rtol = 1e-10, precondition_every = 2)
    sol = bslLD.init_fields((ions, el), grid, solver)
    simTime = bslLD.SimulationTime(0.05, 0.1)
    while bslLD.continue_advection(simTime)
        bslLD.step_es_charge_form!(
            (ions, el),
            sol,
            grid,
            solver,
            simTime;
            merge_free = true,          # the first step; the last one is never merged
            damping_rate = 0.5,
        )
        bslLD.advance!(simTime, grid)
    end
    return Dict(
        "es φ" => _host(sol.phi.data),
        "es ion f" => _host(ions.dist.data),
        "es electron F" => _host(el.dist.data),
    )
end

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
    # Fused free streaming: a merged pair of shifts and the density after the first.
    sp = kinetic_species(grid)
    t1, t2 = bslLD._kinetic_time(sp, grid, 0.05, 0.7, 0.75, 0.5),
    bslLD._kinetic_time(sp, grid, 0.05, 0.9, 0.25, 0.5)
    n = bslLD._fused_advect_x!(sp, grid, (t1, t2))
    out["fused f"] = _host(sp.dist.data)
    out["fused density"] = _host(n)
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
    merge!(out, _backend_es_steps())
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
        @test d < (startswith(k, "es ") ? 1e-8 : 1e-12)     # GMRES: summation order
    end
end
