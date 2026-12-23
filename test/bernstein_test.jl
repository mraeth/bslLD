# Kinetic ions in the full ES charge-form step against theory: ion Bernstein waves of a uniform plasma, k = k_y ⊥ b̂. With
# electrons that respond by their polarisation only (k∥ = 0, no gradient), quasineutrality gives
#
#   1 + (m_e/m_i) k² = Σ_n Γ_n(k²) ω/(ω − n),     Γ_n(b) = e^{−b} I_n(b)     (Ω_i = ρ_i = 1).
using LinearAlgebra: eigvals, pinv, svd

bernstein_Γ(n, b) = sum(t -> exp(b * (cos(t) - 1)) * cos(n * t), 2π .* (0:199) ./ 200) / 200
bernstein_D(ω, k, μ) =
    1 + μ * k^2 - bernstein_Γ(0, k^2) -
    sum(n -> 2bernstein_Γ(n, k^2) * ω^2 / (ω^2 - n^2), 1:20)
function bernstein_root(n, k, μ)                  # the root between the harmonics n and n + 1, by bisection
    a, b = n + 1e-6, n + 1 - 1e-6
    for _ = 1:50
        c = (a + b) / 2
        sign(bernstein_D(c, k, μ)) == sign(bernstein_D(a, k, μ)) ? (a = c) : (b = c)
    end
    return a
end

@testset "ion Bernstein waves: frequencies of the ES step against the dispersion relation" begin
    k, μ, dt = 1.0, 1 / 3670, 0.1
    grid = bslLD.Grid(
        [0.0, 0.0, -5.0, -5.0, -5.0],
        [2π, 2π / k, 5.0, 5.0, 5.0],
        [4, 8, 16, 16, 8],
        2,
        1.0,
        3,
    )
    y = collect(grid.xaxes[2])
    vx, vy, vz = collect.(grid.vaxes)
    M(v) = (m = exp.(-v .^ 2 ./ 2); m ./ (sum(m) * (v[2] - v[1])))
    ions = bslLD.Species(bslLD.Kinetic(grid); q = 1.0, m = 1.0)
    ions.data .= [
        (1 + 1e-4 * cos(k * s) * a^2) * Ma * Mb * Mc for
        _ = 1:4, s in y, (a, Ma) in zip(vx, M(vx)), Mb in M(vy), Mc in M(vz)
    ]
    n = bslLD.compute_density(ions, grid).data
    ne = fill(sum(n) / length(n), size(n))
    el = bslLD.Species(bslLD.FullDK(grid, ne; T_e = 1.0, Nv = 4); q = -1.0, m = μ)
    solver = bslLD.ESChargeForm()
    sol = bslLD.init_fields((ions, el), grid, solver)
    simTime = bslLD.SimulationTime(dt, 40.0)
    s = Float64[]
    while bslLD.continue_advection(simTime)
        bslLD.step_es_charge_form!(
            (ions, el),
            sol,
            grid,
            solver,
            simTime;
            damping_rate = 0.5,
            merge_free = true,
        )
        bslLD.advance!(simTime, grid)
        push!(s, sum(sol.phi.data[1, :] .* cos.(k .* y)))
    end
    # frequencies of the signal for t ≥ 5 (the fast wave ω ≈ 60 has decayed), sampled at 0.2, by the matrix pencil of rank 12
    s = s[50:2:end]
    m = length(s) ÷ 2
    V = svd([s[i+j-1] for i = 1:(length(s)-m), j = 1:(m+1)]).V[:, 1:12]
    ω = real.(im .* log.(complex(eigvals(pinv(V[1:(end-1), :]) * V[2:end, :]))) ./ 0.2)
    for n = 1:3                                     # 1.5685, 2.8359, 3.9519
        @test minimum(abs, ω .- bernstein_root(n, k, μ)) < 1e-3
    end
end
