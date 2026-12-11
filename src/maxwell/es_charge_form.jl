# Electrostatic quasineutral charge form with an x-dependent profile, and its X–C–X step.
#
# Quasineutrality with the polarisation density of the drift species d,
#
#   Σ_s q_s n_s + w m_d ∇⊥·(n_d ∇⊥φ)/b0² = 0,
#
# is imposed at t^{n+1}. The species are kicked by the stage field E^m = −∇φ^m with
# φ^m = θ φ^{n+1} + (1 − θ) φ^n, θ = 1/2 + κ dt. The charge density after the step, ρ^{n+1}(φ^m), is
# measured by a trial push (push_field!, push_drift!, push_free!; for FullDK the kick in halves around the
# E×B push, `_push_stage!`) at a predicted φ^p and continued
# linearly with a model operator A of the species responses:
#
#   (A + P/θ) φ^m = −ρ^{n+1}(φ^p) + A φ^p + (1 − θ)/θ P φ^n,     P = w m_d ∇⊥·(n̄_d ∇⊥)/b0²,
#
#   A = Σ_magnetised (dt²/2)(q²/m) ∇·(n̄ ∇)                              kick, then half a free push
#     + Σ_drift G(k∥) [(dt²/2)(q²/m) ∂∥(n̄ ∂∥) + q dt (b̂×∇n̄)·∇/b0]       parallel kick; E×B on n̄(x)
#
# with n̄(x) the species densities averaged over the Fourier axes at the predictor. The E×B term is
# the implicit E×B response; `implicit_drift = false` leaves it out of A (the response is then only in
# the trial push, i.e. lagged). G(k∥) = ⟨e^{−i k∥ v∥ dt/2}⟩ over the Maxwellian of the drift species on its
# v∥ grid (`parallel_streaming = true`; 1 otherwise): the kick and the E×B push perturb f by ∂_v F_M and
# F_M shapes, which the second X(dt/2) streams along b̂. Without it the corrections converge only slowly
# once k∥ v_t dt ~ 1. Geometry: b̂ = x̂3; x1 carries the profile (periodic, spectral
# differentiation matrix), x2 (and x3, the parallel axis, if present) are Fourier axes, so A and P are
# one dense x1-operator per (k2, k3). After the step φ^{n+1} solves quasineutrality of the new state.
# `background` is a fixed charge density added to Σ q n (immobile ions: no species, no response in A).
# `adiabatic = (n = n0(x1), T = T(x1))`: Boltzmann ions of charge 1 without a species, n_i = n0 (1 − φ/T) (pure Boltzmann:
# also the zonal and the k⊥ = 0 parts respond). Imposed at t^{n+1} like the polarisation density, its response is a part of
# P: P → P − diag(n0/T) in the stage solve, the final quasineutrality solve and their preconditioners; n0 is a fixed charge.
# For a drift species with a 2/3-dealiased E×B push the E×B term of A is the linearisation of that push,
# q dt P[(b̂×∇Pn̄)·∇Pφ]/b0; with the 3/2-padded push the variable-coefficient E×B term is the padded product (the n̄
# operators keep the collocation form).
#
# `variable_coefficients = true` (nonlinear runs) uses the predictor densities n(x1, x2, x3) instead of
# n̄(x1) in A and P, with the full E×B term q dt (∂1n ∂2φ − ∂2n ∂1φ)/b0, and the full n_d in the
# polarisation density of quasineutrality. The operators then couple the Fourier indices; they are
# applied pseudo-spectrally and solved by GMRES, right-preconditioned with the n̄ operators per index.
# `krylov = false` replaces the GMRES solve of a correction by one step of defect correction with the n̄
# operator (semi-implicit: the stage operator frozen at n̄, the residual with n(x)).
#
# Backends: the solve runs on the backend of the field arrays (`sol.phi.data`), the species' backend. The
# per-index n̄ operators (N1 × N1 per (k2, k3)) are built and inverted on the host from the x1 profiles and
# uploaded once per solve as one (N1, N1, modes) array, applied by a batched kernel; everything else
# (pseudo-spectral operators, projections, GMRES vectors) stays on the backend.

"""
    ESChargeForm(; w = 1, implicit_drift = true, background = nothing, variable_coefficients = false,
                 krylov = true, rtol = 1e-10, parallel_streaming = true, x_boundary = :periodic, anderson = 0,
                 ion_response = :push, ion_moment_order = 3, ion_jacobian = true, precondition_every = 1,
                 merge_free = false, adiabatic = nothing)

Electrostatic quasineutral charge-form solve with the polarisation density (weight `w`) of the single
drift species and an x1-dependent profile. `implicit_drift` puts the E×B response of the drift
species into the stage operator. `background`: a fixed charge density (array of the spatial shape)
added to the species charge, e.g. immobile ions with only a drift species in `species`.
`variable_coefficients`: the densities n(x) of all axes in the stage operator and the polarisation density
(nonlinear runs), solved by GMRES to the relative residual `rtol` (`krylov = false`: one defect
correction with the averaged operator per correction instead); otherwise their average over the Fourier axes.
`parallel_streaming`: the drift species' response in the stage operator includes its parallel streaming over
the second half step (the factor G(k∥)). `x_boundary`: `:periodic`, or `:dirichlet` for walls on the first and last
x1 node (the `Mirror()` grid, Δx = L/(N−1)) with φ = 0 there. `anderson`: depth m of the Anderson acceleration of the
corrections (0: plain corrections). `ion_response`: `:push` measures the charge of the kinetic species by a trial push,
`:moments` predicts their density from velocity moments of f^* up to `ion_moment_order` (es_moment_predictor.jl; one
push of the kinetic species per step, the final one). `ion_jacobian` (with `:moments` and `variable_coefficients`): the
response of those species in the stage operator is the predictor's own linearisation at the current φ^m (a Newton step
for them) instead of the n̄ model; the preconditioner keeps the n̄ model. `precondition_every` (with
`variable_coefficients` and `krylov`, where the n̄ operators only precondition GMRES): rebuild them every that many steps
and reuse them in between (cached in the solver; rebuilt when Δt, θ or the field size change); the same for the n̄
polarisation preconditioner of the quasineutrality solve at the end of each step (`es_quasineutral_phi!`).
`merge_free`: kinetic species with periodic x skip the separate X(dt/2) at the end of a step; it is merged with the
X(dt/2) at the start of the next step into one fused free streaming (advectorFused.jl), and their density at t^{n+1} for
the quasineutrality solve is reduced from the same transform. Between steps their f is then already advanced by the next
X(dt/2): call [`es_sync_free!`](@ref) before reading it (moments, output, checkpoints); the next step then starts normally.
If the next step's Δt or phase differ from the ones assumed, it undoes the advance itself. `adiabatic = (n = n0, T = T)`
(vectors along x1, host): Boltzmann ions of charge 1 that are not a species, n_i = n0 (1 − φ/T) with the whole φ (pure
Boltzmann; e.g. the ions of an ETG model): their response enters the polarisation operator, P → P − diag(n0/T), and n0 the
fixed charge. See [`step_es_charge_form!`](@ref).
"""
Base.@kwdef struct ESChargeForm{BG}
    w::Float64 = 1.0
    implicit_drift::Bool = true
    background::BG = nothing
    variable_coefficients::Bool = false
    krylov::Bool = true
    rtol::Float64 = 1e-10
    parallel_streaming::Bool = true
    x_boundary::Symbol = :periodic
    anderson::Int = 0
    ion_response::Symbol = :push
    ion_moment_order::Int = 3
    ion_jacobian::Bool = true
    precondition_every::Int = 1
    pcache::Base.RefValue{Any} = Ref{Any}(nothing)     # (key, W, age) of the reused preconditioner
    qcache::Base.RefValue{Any} = Ref{Any}(nothing)     # (key, W, age) of the reused quasineutrality preconditioner
    merge_free::Bool = false
    fcache::Dict{UInt,Any} = Dict{UInt,Any}()           # species (objectid of f) → (dt, phase) of an X(dt/2) applied ahead
    adiabatic::Any = nothing                            # nothing or (n = n0(x1), T = T(x1)): Boltzmann ions (host vectors)
    function ESChargeForm{BG}(w, implicit_drift, background::BG, variable_coefficients, krylov, rtol,
                              parallel_streaming, x_boundary, anderson, ion_response, ion_moment_order,
                              ion_jacobian, precondition_every = 1, pcache = Ref{Any}(nothing),
                              qcache = Ref{Any}(nothing), merge_free = false,
                              fcache = Dict{UInt,Any}(), adiabatic = nothing) where {BG}
        ion_response in (:push, :moments) || throw(ArgumentError("ion_response must be :push or :moments"))
        ion_moment_order >= 1 || throw(ArgumentError("ion_moment_order must be ≥ 1"))
        precondition_every >= 1 || throw(ArgumentError("precondition_every must be ≥ 1"))
        if adiabatic !== nothing
            (hasproperty(adiabatic, :n) && hasproperty(adiabatic, :T) && length(adiabatic.n) == length(adiabatic.T)) ||
                throw(ArgumentError("adiabatic must be (n = n0, T = T), vectors along x1 of one length"))
            all(>(0), adiabatic.T) || throw(ArgumentError("adiabatic: T must be positive"))
            adiabatic = (n = Float64.(collect(adiabatic.n)), T = Float64.(collect(adiabatic.T)))
        end
        return new{BG}(w, implicit_drift, background, variable_coefficients, krylov, rtol, parallel_streaming,
                       x_boundary, anderson, ion_response, ion_moment_order, ion_jacobian, precondition_every, pcache,
                       qcache, merge_free, fcache, adiabatic)
    end
end
ESChargeForm(w, implicit_drift, background, args...) =
    ESChargeForm{typeof(background)}(w, implicit_drift, background, args...)

_to_host(a::Array) = a
_to_host(a::AbstractArray) = Array(a)

# `a` (a host array) on the backend of `like`.
_on(like::Array, a::Array) = a
_on(like, a::AbstractArray) = copyto!(similar(like, eltype(a), size(a)), a)

_fixed_charge(s::ESChargeForm) = (s.background === nothing ? 0 : _to_host(s.background)) .+
                                  (s.adiabatic === nothing ? 0 : reshape(s.adiabatic.n, :, 1))
_fixed_charge(s::ESChargeForm, g) = (s.background === nothing ? 0 : _on(g.Dd, _to_host(s.background))) .+
                                     (s.adiabatic === nothing ? 0 : _on(g.Dd, reshape(s.adiabatic.n, :, 1)))

# Boltzmann ions (`adiabatic`): the coefficient n0/T along x1 (host vector), or nothing; on the backend shaped (N1, 1).
_adiabatic_coef(s::ESChargeForm) = s.adiabatic === nothing ? nothing : s.adiabatic.n ./ s.adiabatic.T
_adiabatic_coef(s::ESChargeForm, g) = (a = _adiabatic_coef(s); a === nothing ? nothing : _on(g.Dd, reshape(a, :, 1)))
# P φ with the Boltzmann response: cp ∇⊥·(n ∇⊥φ) − (n0/T) φ.
_es_pol(cp, nd, φ, g, a) = a === nothing ? cp .* _es_perp(nd, φ, g) : cp .* _es_perp(nd, φ, g) .- a .* φ

# Periodic spectral differentiation matrix on N nodes (N even) of a period L.
function _spectral_diff_matrix(N::Int, L::Real)
    iseven(N) || throw(ArgumentError("the x1 axis needs an even number of nodes, got $N"))
    h = 2π / N
    return [i == j ? 0.0 : 0.5 * (-1)^(i - j) * cot((i - j) * h / 2) * (2π / L) for i in 1:N, j in 1:N]
end

# x1 with walls (`x_boundary = :dirichlet`). The N nodes of the `Mirror()` grid, walls on nodes 1 and N, extend to the
# periodic grid of 2(N−1) nodes, even (s = 1: n, f) or odd (s = −1: φ, zero on the walls):
# ã_j = a_j (j ≤ N), ã_{2N−j} = s a_j (2 ≤ j ≤ N−1). E_s is that extension as a 2(N−1) × N matrix, R the restriction.
function _wall_extension(N::Int, s)
    E = zeros(2N - 2, N)
    for j in 1:N
        E[j, j] = 1
    end
    for j in 2:N-1
        E[2N-j, j] = s
    end
    s < 0 && (E[:, 1] .= 0; E[:, N] .= 0)
    return E
end

struct _ESGeometry{M,K,B,DD,KK,MK,UV,UW}
    D::M          # d/dx1 on odd inputs (φ; host); periodic: the spectral matrix
    De::M         # d/dx1 on even inputs (n, f; host); periodic: = D
    Mxo::M        # 2/3 mask along x1 on odd inputs (host)
    Mxe::M        # 2/3 mask along x1 on even inputs (host)
    k::K          # (k2, k3) per Fourier index, k3 = 0 without an x3 axis (host)
    nyquist::B    # Nyquist index along x2 or x3 (host)
    nx::Int
    wall::Bool    # x1 walls (Dirichlet φ)
    kax::Vector{Vector{Float64}}  # k2 (and k3) axes (host)
    Dd::DD        # D on the backend of the field arrays
    Ded::DD       # De on the backend
    kk::KK        # (k2, k3) on the backend, shaped (1, N2[, N3])
    keep::MK      # 0 at the Nyquist indices, 1 elsewhere, shaped as kk
    u::UV         # x1 vectors projected out of φ (normalised), each shaped (N1, 1[, 1]), on the backend
    w::UW         # their weights per index: 1 or an array shaped as kk
    uh::Vector{Vector{Float64}}   # u on the host
    wh::Vector{Array{Float64}}    # w per index on the host (shape of k)
end

"""
    _es_geometry(grid, like = Float64[]; x_boundary = :periodic)

Geometry of the ES solve; its backend arrays live on the backend of `like` (an array, e.g. `sol.phi.data`).
Periodic x1: the projected vectors are the zigzag (−1)^j (all indices) and the constant (k2 = 0). Walls
(`:dirichlet`): the wall nodes, so that φ = 0 there and quasineutrality holds on the interior nodes.
"""
function _es_geometry(grid::Grid, like::AbstractArray = Float64[]; x_boundary::Symbol = :periodic)
    grid.Bdir == 3 || throw(ArgumentError("ESChargeForm needs b̂ = x̂3 (Bdir = 3)"))
    x_boundary in (:periodic, :dirichlet) || throw(ArgumentError("x_boundary must be :periodic or :dirichlet"))
    nx = length(grid.xaxes)
    2 <= nx <= 3 || throw(ArgumentError("ESChargeForm needs 2 or 3 spatial axes, got $nx"))
    N = length.(grid.xaxes)
    L = [grid.max[d] - grid.min[d] for d in 1:nx]
    kax = [collect(2π .* fftfreq(N[d], N[d] / L[d])) for d in 2:nx]
    I = CartesianIndices(Tuple(N[2:nx]))
    k = map(J -> (kax[1][J[1]], nx == 3 ? kax[2][J[2]] : 0.0), I)
    nyq = map(J -> any(d -> iseven(N[d+1]) && J[d] == N[d+1] ÷ 2 + 1, 1:nx-1), I)
    up(a) = _on(like, a)
    ms = (1, size(I)...)
    kk = ntuple(d -> up(reshape(getindex.(k, d), ms)), 2)
    keep = up(reshape(Float64.(.!nyq), ms))
    vs = (N[1], ntuple(_ -> 1, nx - 1)...)
    N1 = N[1]
    wall = x_boundary === :dirichlet
    if wall
        h = grid.delta[1]
        Ee, Eo = _wall_extension(N1, 1), _wall_extension(N1, -1)
        R = hcat(_es_diag(ones(N1)), zeros(N1, N1 - 2))     # restriction to nodes 1…N
        Dt = _spectral_diff_matrix(2N1 - 2, (2N1 - 2) * h)
        Mt = _es_mask_x(2N1 - 2)
        D, De, Mxo, Mxe = R * Dt * Eo, R * Dt * Ee, R * Mt * Eo, R * Mt * Ee
        e(j) = (v = zeros(N1); v[j] = 1; v)
        uh = [e(1), e(N1)]
        wh = Array{Float64}[ones(size(I)), ones(size(I))]
    else
        D = _spectral_diff_matrix(N1, L[1])
        De = D
        Mxo = Mxe = _es_mask_x(N1)
        uh = [[(-1.0)^j for j in 0:N1-1] ./ sqrt(N1), ones(N1) ./ sqrt(N1)]
        wh = Array{Float64}[ones(size(I)), Float64.(iszero.(getindex.(k, 1)))]
    end
    u = Tuple(up(reshape(v, vs)) for v in uh)
    w = Tuple(all(isone, x) ? 1 : up(reshape(x, ms)) for x in wh)
    return _ESGeometry(D, De, Mxo, Mxe, k, nyq, nx, wall, kax, up(D), up(De), kk, keep, u, w, uh, wh)
end

_es_geometry(grid::Grid, like::AbstractArray, solver::ESChargeForm) = _es_geometry(grid, like; solver.x_boundary)

# FFTs with plans cached per (direction, array type, size, dims): an unplanned transform makes a plan each call
# (2 ms against 0.07 ms on the MI300A for a 76² × 4 field batch), and the stage solve does several per GMRES iteration.
const _FFT_PLANS = Dict{Any,Any}()
const _FFT_LOCK = ReentrantLock()
function _planned_fft(a, dims, inverse::Bool = false)
    a isa DenseArray || return inverse ? ifft(a, dims) : fft(a, dims)
    key = (inverse, typeof(a), size(a), Tuple(dims))
    p = lock(_FFT_LOCK) do
        get!(() -> inverse ? plan_ifft(a, dims) : plan_fft(a, dims), _FFT_PLANS, key)
    end
    return p * a
end

_es_fft(a, g::_ESGeometry) = _planned_fft(complex(a), 2:g.nx)
_es_ifft(a, g::_ESGeometry) = real(_planned_fft(a, 2:g.nx, true))
_es_mean_x(a, g::_ESGeometry) = vec(sum(a; dims = 2:g.nx)) ./ prod(size(a)[2:g.nx])

# ∂/∂x1 by the differentiation matrix for an input of x1-parity s (−1: φ, 1: densities; only relevant with walls):
# BLAS on host arrays, a kernel on device arrays (AMDGPU 1.x has no dense matrix product on Julia ≥ 1.13).
_es_dx1(a::Array, g::_ESGeometry, s = -1) = reshape((s < 0 ? g.D : g.De) * reshape(a, size(a, 1), :), size(a))
function _es_dx1(a, g::_ESGeometry, s = -1)
    X = reshape(a, size(a, 1), :)
    Y = similar(X)
    be = get_backend(X)
    _es_matmul_kernel!(be)(Y, s < 0 ? g.Dd : g.Ded, X; ndrange = size(X))
    KernelAbstractions.synchronize(be)
    return reshape(Y, size(a))
end

@kernel function _es_matmul_kernel!(y, D, x)
    i, c = @index(Global, NTuple)
    acc = zero(eltype(y))
    for j in axes(D, 2)
        acc += D[i, j] * x[j, c]
    end
    y[i, c] = acc
end

# ∇⊥·(n ∇⊥) and ∂∥(n ∂∥) at (k2, k3) as x1-matrices.
_es_diag(v) = [i == j ? v[i] : zero(eltype(v)) for i in eachindex(v), j in eachindex(v)]
_es_perp(D, n, k2) = D * (n .* D) - k2^2 * _es_diag(n)
_es_perp(g::_ESGeometry, n, k2) = g.De * (n .* g.D) - k2^2 * _es_diag(n)
_es_par(n, k3) = -k3^2 * _es_diag(n)

# `dl`: nothing, or (Mx, keep) for a species whose E×B push is 2/3-dealiased (`_exb_dealiased`): the E×B
# response is then P{Pn̄, Pφ} with Mx the x1 mask and `keep` whether k2 lies in the kept band.
# (Single-index form, without the streaming factor; `_es_operators` assembles all indices.)
function _es_species_operator(sp, n, D, k2, k3, dt, b0, implicit_drift, dl = nothing)
    c = dt^2 / 2 * sp.q^2 / sp.m
    if is_drift(sp)
        A = complex(c * _es_par(n, k3))
        implicit_drift || return A
        if dl === nothing
            A += sp.q * dt / b0 * im * k2 * _es_diag(D * n)                # −dt u_E·∇n̄, u_E = b̂×∇φ/b0
        elseif dl[2]
            A += sp.q * dt / b0 * im * k2 * (dl[1] * _es_diag(D * (dl[1] * n)) * dl[1])
        end
        return A
    end
    return complex(c * (_es_perp(D, n, k2) + _es_par(n, k3)))
end

# 2/3 mask along x1 as an N×N matrix (the x1 part of exb_dealias!).
function _es_mask_x(N)
    keep = abs.(fftfreq(N, N)) .< N / 3
    return real(ifft(keep .* fft(_es_diag(ones(N)), 1), 1))
end

# G(k∥) = ⟨e^{−i k∥ v∥ dt/2}⟩ over the drift species' Maxwellian on its v∥ grid: its parallel streaming over the
# second X(dt/2) (real: the v∥ grid is symmetric). FullDK: a vector along x1 (the Maxwellian at T_e(x1)); 1 for species
# without one.
_streaming_factor(sp, k3, dt) = 1.0
function _streaming_factor(sp::FullDKSpecies, k3, dt)
    md = getfield(sp, :model)
    v = collect(md.grid.vaxes[1])
    ph = cis.(-k3 * thermal_velocity(sp) .* v .* dt / 2)
    return [(w = exp.(-v .^ 2 ./ (2T)); real(sum(w .* ph) / sum(w))) for T in md.T_e]
end
_streaming_factor(sp, k3, dt, solver::ESChargeForm) =
    is_drift(sp) && solver.parallel_streaming ? _streaming_factor(sp, k3, dt) : 1.0

_drift_species(species) = (d = filter(is_drift, collect(species)); length(d) == 1 ? only(d) :
    throw(ArgumentError("the polarisation density needs exactly one drift species, got $(length(d))")))

# Charge density q n of a species (no currents), on its backend.
_charge_density(sp, grid, phase) = moments_at(sp, grid, phase)[1]
_charge_density(sp::KineticSpecies, grid, phase) = sp.q .* compute_density(sp.dist, grid).data
_charge_density(sp::FullDKSpecies, grid, phase) =
    (md = getfield(sp, :model); sp.q .* compute_density(md.dist, md.grid).data)

_species_density(sp, grid, phase) = _charge_density(sp, grid, phase) ./ sp.q

# n̄ operators of all Fourier indices, (A, P) as host arrays (N1, N1, modes), P = w m_d ∇⊥·(n̄_d ∇⊥)/b0².
# The x1 parts that do not depend on the index (D n̄ D, the E×B diagonal) are formed once per species.
function _es_operators(species, grid, solver::ESChargeForm, g::_ESGeometry, dt, phase; sel = nothing)
    ns = [_to_host(_es_mean_x(_species_density(sp, grid, _phase_half(sp, grid, dt, phase)), g)) for sp in species]
    d = findfirst(is_drift, collect(species))
    md = _drift_species(species)
    cp = solver.w * md.m / grid.b0^2
    D, De, Mxo, Mxe = g.D, g.De, g.Mxo, g.Mxe
    N1 = size(D, 1)
    N2, L2 = length(grid.xaxes[2]), grid.max[2] - grid.min[2]
    parts = map(zip(species, ns)) do (sp, n)
        c = dt^2 / 2 * sp.q^2 / sp.m
        ex = !(is_drift(sp) && solver.implicit_drift) ? nothing :
             _exb_dealiased(sp) ? Mxe * _es_diag(De * (Mxe * n)) * Mxo : _es_diag(De * n)
        (sp = sp, c = c, DnD = is_drift(sp) ? nothing : (g.wall ? D : De) * (n .* D), N = _es_diag(n), ex = ex,
         dealiased = _exb_dealiased(sp))
    end
    DnDd = De * (ns[d] .* D)
    Nd = _es_diag(ns[d])
    Ad = (a = _adiabatic_coef(solver); a === nothing ? nothing : _es_diag(a))     # Boltzmann ions: P − diag(n0/T)
    modes = sel === nothing ? vec(g.k) : vec(g.k)[sel]     # `sel`: only these modes (linear indices), in this order
    # G(k3) depends on k3 only (one value per x3 Fourier index, not per mode)
    Gs = Dict(k3 => _streaming_factor(_drift_species(species), k3, dt, solver) for k3 in unique(last.(modes)))
    A = zeros(ComplexF64, N1, N1, length(modes))
    P = zeros(ComplexF64, N1, N1, length(modes))
    Threads.@threads for m in eachindex(modes)
        k2, k3 = modes[m]
        Am = view(A, :, :, m)
        for p in parts
            if is_drift(p.sp)
                G = Gs[k3]
                Am .+= G .* ((p.c * -k3^2) .* p.N)                         # G scales the rows (x1)
                p.ex === nothing || (p.dealiased && abs(k2) * L2 / 2π > N2 / 3 - 1e-9) ||
                    (Am .+= G .* ((p.sp.q * dt / grid.b0 * im * k2) .* p.ex))
            else
                Am .+= p.c .* (p.DnD .- (k2^2 + k3^2) .* p.N)
            end
        end
        P[:, :, m] .= cp .* (DnDd .- k2^2 .* Nd)
        Ad === nothing || (P[:, :, m] .-= Ad)
    end
    return (A = A, P = P)
end

# Solve M x = r per Fourier index, without Nyquist modes: φ has no x1-Nyquist component (−1)^j (in the
# null space of the even-N spectral D, and differentiated differently by the FFT derivatives of the
# pushes), no x1-constant at k2 = 0 (k⊥ = 0: the polarisation density does not fix φ there; with k3 ≠ 0
# this is the k⊥ → 0 limit of the ω_H branch), and no Nyquist mode along x2, x3 (φ̂ = 0 there).
# Galerkin on the complement Π⊥ = 1 − Π: (Π⊥ M Π⊥ + c Π) x = Π⊥ r gives Π x = 0 and Π⊥(M x − r) = 0.
# (Regularising only M + cΠ, with r projected, leaves a Π component in x through M and makes the
# θ-step map non-neutral: |g| up to 1.46 at Δt = 0.5, θ = 1/2, electrons only.)
function _es_factor(M, k, nyquist::Bool)
    N = size(M, 1)
    Z = [(-1)^j for j in 0:N-1] ./ sqrt(N)
    iszero(k[1]) && (Z = hcat(ones(N) ./ sqrt(N), Z))
    return _es_factor(M, Z, nyquist)
end
# With the projected vectors Z (columns) of an index; `_es_Z(g, J)` gives them for a geometry.
function _es_factor(M, Z::AbstractMatrix, nyquist::Bool)
    nyquist && return nothing
    N = size(M, 1)
    Π = Z * Z'
    Πc = _es_diag(ones(N)) - Π
    return (Πc * M * Πc + maximum(abs, M) * Π, Πc)
end
_es_solve(F, r) = F === nothing ? zero(r) : F[1] \ (F[2] * r)
_es_solve(M, r, k, nyquist::Bool) = _es_solve(_es_factor(M, k, nyquist), r)
_es_Z(g::_ESGeometry, J) = reduce(hcat, [g.uh[a] for a in eachindex(g.uh) if g.wh[a][J] != 0])

# The solution operators W = (Π⊥ M Π⊥ + cΠ)⁻¹ Π⊥ (0 at Nyquist indices) of the host operators M (N1, N1, modes),
# on the backend of the geometry: LAPACK per index on the host; on a device M is uploaded, the Galerkin matrices
# are formed there (`_es_galerkin`) and a batched Gauss–Jordan kernel solves them.
function _es_inverses(M::Array{<:Complex,3}, g::_ESGeometry; sel = nothing)
    if g.Dd isa Array
        W = zeros(ComplexF64, size(M))
        I = sel === nothing ? vec(CartesianIndices(g.k)) : vec(CartesianIndices(g.k))[sel]
        Threads.@threads for m in eachindex(I)
            Fm = _es_factor(M[:, :, m], _es_Z(g, I[m]), g.nyquist[I[m]])
            Fm === nothing || (W[:, :, m] .= Fm[1] \ Fm[2])
        end
        return W
    end
    G, Wd = _es_galerkin(_on(g.Dd, M), g; sel)
    _es_gauss_jordan!(G, Wd)
    return Wd
end

# (Π⊥ M Π⊥ + cΠ, Π⊥) of all indices as in _es_factor, on the backend of M (N1, N1, modes), by broadcasts:
# Π = Σ_a w_a u_a u_aᵀ with the geometry's vectors u and weights w (periodic: zigzag, and the constant at k2 = 0;
# walls: the wall nodes), c = max|M| per index, and
# Π⊥MΠ⊥ = M − ΠM − MΠ + ΠMΠ. At Nyquist indices (identity, 0), so that the solve gives W = 0 there.
function _es_galerkin(M, g::_ESGeometry; sel = nothing)
    N = size(M, 1)
    u = map(v -> reshape(v, N, 1, 1), g.u)
    ut = map(v -> reshape(v, 1, N, 1), g.u)
    pick(x) = sel === nothing ? reshape(x, 1, 1, :) : reshape(vec(x)[_on(g.Dd, sel)], 1, 1, :)   # per-mode data of `sel`
    w = map(x -> x isa Number ? x : pick(x), g.w)
    keep = pick(g.keep)
    Id = _on(g.Dd, reshape(_es_diag(ones(ComplexF64, N)), N, N, 1))
    A = eachindex(u)
    r = map(a -> sum(u[a] .* M; dims = 1), A)                 # u_aᵀ M, (1, N, modes)
    c = map(a -> sum(M .* ut[a]; dims = 2), A)                # M u_a, (N, 1, modes)
    s(a, b) = sum(r[a] .* ut[b]; dims = 2)                    # u_aᵀ M u_b, (1, 1, modes)
    Π = reduce((p, q) -> p .+ q, (w[a] .* u[a] .* ut[a] for a in A))
    F = copy(M)
    for a in A
        F .-= w[a] .* (u[a] .* r[a] .+ c[a] .* ut[a])
    end
    for a in A, b in A
        F .+= w[a] .* w[b] .* u[a] .* s(a, b) .* ut[b]
    end
    F .+= maximum(abs, M; dims = (1, 2)) .* Π
    return keep .* F .+ (1 .- keep) .* Id, keep .* (Id .- Π)
end

# Solves A[:, :, m] X = B[:, :, m] for every m in place (B ← X, A destroyed): Gauss–Jordan with partial pivoting,
# one workgroup per m. The first thread of the group finds the pivot and swaps the rows; rows are then eliminated
# in parallel.
@kernel function _es_gauss_jordan_kernel!(A, B, pv)
    m = @index(Group, Linear)
    t = @index(Local, Linear)
    T = @groupsize()[1]
    N = size(A, 1)
    R = size(B, 2)
    for k in 1:N
        if t == 1
            p = k
            amax = abs(A[k, k, m])
            for i in k+1:N
                a = abs(A[i, k, m])
                a > amax && (amax = a; p = i)
            end
            if p != k
                for j in 1:N
                    A[k, j, m], A[p, j, m] = A[p, j, m], A[k, j, m]
                end
                for j in 1:R
                    B[k, j, m], B[p, j, m] = B[p, j, m], B[k, j, m]
                end
            end
            pv[m] = A[k, k, m]
        end
        @synchronize
        for j in k+t-1:T:N
            A[k, j, m] /= pv[m]
        end
        for j in t:T:R
            B[k, j, m] /= pv[m]
        end
        @synchronize
        for i in t:T:N
            if i != k
                f = A[i, k, m]
                for j in k:N
                    A[i, j, m] -= f * A[k, j, m]
                end
                for j in 1:R
                    B[i, j, m] -= f * B[k, j, m]
                end
            end
        end
        @synchronize
    end
end

function _es_gauss_jordan!(A, B)
    be = get_backend(A)
    T = min(size(A, 1), 256)
    pv = similar(A, size(A, 3))
    _es_gauss_jordan_kernel!(be, T)(A, B, pv; ndrange = T * size(A, 3))
    KernelAbstractions.synchronize(be)
    return B
end

@kernel function _es_batched_matvec_kernel!(y, W, x)
    i, m = @index(Global, NTuple)
    acc = zero(eltype(y))
    for j in axes(W, 2)
        acc += W[i, j, m] * x[j, m]
    end
    y[i, m] = acc
end

# y[:, J] = W[:, :, J] x̂[:, J] for every Fourier index J (x̂ of shape (N1, modes...)).
function _es_batched_apply(W, x̂)
    X = reshape(x̂, size(x̂, 1), :)
    Y = similar(X)
    be = get_backend(X)
    _es_batched_matvec_kernel!(be)(Y, W, X; ndrange = size(X))
    KernelAbstractions.synchronize(be)
    return reshape(Y, size(x̂))
end

# --- Mode symmetries of the reused preconditioners ---------------------------------------------------------------------
# The n̄ operators M(k2, k3) of the reused preconditioners (`precondition_every > 1`, variable coefficients: they only
# precondition GMRES) are built and inverted for representative modes only:
#   - reality, on any box: M(−k2, −k3) = conj M(k2, k3) (the only complex coefficient is i k2 of the E×B term; G(k3) is real
#     and even), so W(−k) = conj W(k);
#   - point symmetry (point-mirror walls, point_mirror.jl; periodic x1): n̄(x1) is even about x1 = 0, R D R = −D for the
#     reflection R: x1 → −x1, so M(−k2, k3) = R M(k2, k3) R and W(−k2, k3) = R W R, W(k2, −k3) = conj(R W R).
# The Galerkin projection (zigzag, constant at k2 = 0) and c = max|M| are invariant under both. The four maps form a
# Klein group, so with rep = t(m) for a map t, W(m) = t(W(rep)). `ES_MODE_SYMMETRY[] = false` builds all modes.
const ES_MODE_SYMMETRY = Ref(true)

_es_point_symmetric(species) = any(_es_point_symmetric_species, species)
_es_point_symmetric_species(sp) = false

# Representatives (linear mode indices of g.k), and per mode its representative's position (0 at Nyquist modes, where
# W = 0) and the map (bit 1: conj, bit 2: reflect x1); host vectors.
function _es_mode_map(g::_ESGeometry, point::Bool)
    sz = size(g.k)
    L = LinearIndices(sz)
    neg(J, flip) = CartesianIndex(ntuple(d -> flip[d] ? mod(-(J[d] - 1), sz[d]) + 1 : J[d], length(sz)))
    all2 = ntuple(_ -> true, length(sz))
    # (flip per axis, map) of the group elements: identity, conj (−k2, −k3), and with point symmetry reflect (−k2, k3) and
    # conj ∘ reflect (k2, −k3)
    els = [(ntuple(_ -> false, length(sz)), 0), (all2, 1)]
    point && push!(els, (ntuple(d -> d == 1, length(sz)), 2), (ntuple(d -> d != 1, length(sz)), 3))
    repof = zeros(Int, length(L))
    flag = zeros(Int8, length(L))
    for J in CartesianIndices(sz)
        g.nyquist[J] && continue                          # W = 0 (the map keeps Nyquist modes Nyquist)
        best, bf = L[J], 0
        for (fl, t) in els
            l = L[neg(J, fl)]
            l < best && (best = l; bf = t)
        end
        repof[L[J]] = best
        flag[L[J]] = bf
    end
    reps = sort(unique(filter(>(0), repof)))
    pos = Dict(r => i for (i, r) in enumerate(reps))
    return (; reps, rep = [r == 0 ? 0 : pos[r] for r in repof], flag, point)
end

# Solution operators of the representatives with the map of every mode (applied by `_es_batched_apply`).
struct _ESModeOps{W,I,F}
    W::W          # (N1, N1, representatives)
    rep::I        # representative of each mode (position in W)
    flag::F       # bit 1: conj, bit 2: reflect x1
    rix::I        # x1 → −x1 (periodic)
end
function _es_mode_ops(Wr, mm, g::_ESGeometry)
    N1 = size(Wr, 1)
    return _ESModeOps(Wr, _on(g.Dd, Int32.(mm.rep)), _on(g.Dd, mm.flag), _on(g.Dd, Int32[mod(-(i - 1), N1) + 1 for i in 1:N1]))
end

@kernel function _es_mode_matvec_kernel!(y, W, x, rep, flag, rix)
    i, m = @index(Global, NTuple)
    r = rep[m]
    acc = zero(eltype(y))
    if r != 0                                             # 0: Nyquist mode, W = 0
        f = flag[m]
        refl = (f & Int8(2)) != 0
        cj = (f & Int8(1)) != 0
        ii = refl ? rix[i] : Int32(i)
        for j in axes(W, 2)
            jj = refl ? rix[j] : Int32(j)
            w = W[ii, jj, r]
            acc += (cj ? conj(w) : w) * x[j, m]
        end
    end
    y[i, m] = acc
end

function _es_batched_apply(W::_ESModeOps, x̂)
    X = reshape(x̂, size(x̂, 1), :)
    Y = similar(X)
    be = get_backend(X)
    _es_mode_matvec_kernel!(be)(Y, W.W, X, W.rep, W.flag, W.rix; ndrange = size(X))
    KernelAbstractions.synchronize(be)
    return reshape(Y, size(x̂))
end

# E = −∇φ: x1 by the differentiation matrix, the Fourier axes spectrally; three components.
function es_field(φ::AbstractArray, grid::Grid, g::_ESGeometry = _es_geometry(grid, φ))
    E1 = -_es_dx1(φ, g, -1)
    φ̂ = _es_fft(φ, g)
    E2 = _es_ifft(-im .* g.kk[1] .* φ̂, g)
    E3 = g.nx == 3 ? _es_ifft(-im .* g.kk[2] .* φ̂, g) : zero(E1)
    return VectorField([ScalarField(E1), ScalarField(E2), ScalarField(E3)])
end

# --- Variable coefficients -------------------------------------------------------------------------

# ∂/∂x_d of a real spatial array of x1-parity s (−1: φ-like, 1: density-like): x1 by the differentiation matrix, the
# Fourier axes spectrally.
function _es_deriv(a, g::_ESGeometry, d, s = -1)
    d == 1 && return _es_dx1(a, g, s)
    d > g.nx && return zero(a)
    return _es_ifft(im .* g.kk[d-1] .* _es_fft(a, g), g)
end

# `sf`: x1-parity taken for the flux n ∂xφ: 1 (even, the polarisation of the drift species), −1 (zero on the walls:
# the response of magnetised species, which `Mirror()` reflects).
_es_perp(n, φ, g::_ESGeometry, sf = 1) = (∂ = (a, d, s) -> _es_deriv(a, g, d, s);
    ∂(n .* ∂(φ, 1, -1), 1, sf) .+ ∂(n .* ∂(φ, 2, -1), 2, 1))
_es_par(n, φ, g::_ESGeometry) = (∂ = (a, d, s) -> _es_deriv(a, g, d, s); ∂(n .* ∂(φ, 3, -1), 3, 1))
_es_exb(n, φ, g::_ESGeometry) = (∂ = (a, d, s) -> _es_deriv(a, g, d, s);
    ∂(n, 1, 1) .* ∂(φ, 2, -1) .- ∂(n, 2, 1) .* ∂(φ, 1, -1))

# The E×B product {n, φ} of the 3/2-padded push (exb_bracket_padded!) on spatial arrays, with walls on the even (n) and
# odd (φ) extension. `k`: the wavenumbers (Nyquist zero) of x1 (extended with walls) and x2 on the backend.
function _es_exb_pad(n, φ, g::_ESGeometry, k)
    g.wall || return exb_bracket_padded!(similar(n), n, φ, k...)
    ñ, φ̃ = _x1_extend(n, 1), _x1_extend(φ, -1)
    return _x1_restrict(exb_bracket_padded!(similar(ñ), ñ, φ̃, k...), size(n, 1))
end

function _es_pad_k(g::_ESGeometry, grid::Grid)
    N1, h = length(grid.xaxes[1]), grid.delta[1]
    M, L = g.wall ? (2N1 - 2, (2N1 - 2) * h) : (N1, N1 * h)
    kn(N, L) = (k = collect(2π .* fftfreq(N, N / L)); iseven(N) && (k[N÷2+1] = 0); k)
    return (_on(g.Dd, kn(M, L)), _on(g.Dd, kn(length(grid.xaxes[2]), grid.max[2] - grid.min[2])))
end

# 2/3 truncation (exb_dealias!) of a copy of a spatial array of x1-parity s; with walls on its extension (1).
_es_dealias(a, g::_ESGeometry, s) =
    g.wall ? _x1_restrict(exb_dealias!(_x1_extend(a, s)), size(a, 1)) : exb_dealias!(copy(a))

# A and P of the module header with the predictor densities n(x), as functions on real arrays (on the backend
# of the geometry). The drift species' response is filtered by G(k∥) along x3. `A(φ, lin)`: `lin` per species nothing or
# a linear map δφ ↦ δn (the moment predictor's Jacobian) that replaces the model response of that species.
function _es_full_operators(species, grid, solver::ESChargeForm, g::_ESGeometry, dt, phase)
    ns = [_species_density(sp, grid, _phase_half(sp, grid, dt, phase)) for sp in species]
    nd = ns[findfirst(is_drift, collect(species))]
    cp = solver.w * _drift_species(species).m / grid.b0^2
    G = map(species) do sp
        (g.nx == 3 && is_drift(sp) && solver.parallel_streaming) || return nothing
        _on(g.Dd, reduce(hcat, [_streaming_factor(sp, k3, dt) .* ones(size(g.D, 1)) for k3 in g.kax[2]]) |>
                  G -> reshape(G, size(G, 1), 1, :))                       # (x1, 1, k3)
    end
    stream(y, Gs) = Gs === nothing ? y : _es_ifft(Gs .* _es_fft(y, g), g)
    kpad = any(_exb_padded, species) ? _es_pad_k(g, grid) : nothing
    function A(φ, lin = nothing)
        y = zero(φ)
        for (i, (sp, n, Gs)) in enumerate(zip(species, ns, G))
            c = dt^2 / 2 * sp.q^2 / sp.m
            if lin !== nothing && lin[i] !== nothing
                y .+= sp.q .* lin[i](φ)
            elseif is_drift(sp)
                yd = c .* _es_par(n, φ, g)
                solver.implicit_drift && (yd .+= sp.q * dt / grid.b0 .* (_exb_dealiased(sp) ?
                    _es_dealias(_es_exb(_es_dealias(n, g, 1), _es_dealias(φ, g, -1), g), g, 1) :
                    _exb_padded(sp) ? _es_exb_pad(n, φ, g, kpad) : _es_exb(n, φ, g)))
                y .+= stream(yd, Gs)
            else
                y .+= c .* (_es_par(n, φ, g) .+ _es_perp(n, φ, g, -1))
            end
        end
        return y
    end
    a = _adiabatic_coef(solver, g)
    P(φ) = _es_pol(cp, nd, φ, g, a)
    return A, P
end

# Removes the Nyquist modes and the x1-constant at k2 = 0 (see _es_solve) from a real array.
function _es_project(a, g::_ESGeometry)
    â = _es_fft(a, g)
    for (u, w) in zip(g.u, g.w)
        â .-= u .* (w .* sum(u .* â; dims = 1))
    end
    â .*= g.keep
    return _es_ifft(â, g)
end

# Per-index solve with the solution operators W of the n̄ operator (output in the projected space).
_es_precondition(r, W, g::_ESGeometry) = _es_ifft(_es_batched_apply(W, _es_fft(r, g)), g)

# Solves M x = b on the projected space: GMRES (JuliaGMG) on Q M x = Q b, right-preconditioned with
# the per-index solve with the solution operators W of the n̄ operator (whose range is the projected space).
# The Krylov vectors live on the backend of b. Returns (x, iterations, relative residual).
function _es_krylov(M, b, W, g::_ESGeometry; rtol = 1e-10, maxiter = 200)
    K!(y, r) = copyto!(y, vec(_es_precondition(reshape(r, size(b)), W, g)))
    A!(y, x) = copyto!(y, vec(_es_project(M(reshape(x, size(b))), g)))
    Qb = vec(_es_project(b, g))
    x, st, res, _ = JuliaGMG.solve(A!, Qb, K!, JuliaGMG.GMRES(); tol_rel = rtol, tol_abs = 0.0, max_iters = maxiter)
    return reshape(x, size(b)), st.niter, (isempty(res) ? 0.0 : res[end] / sqrt(sum(abs2, Qb)))
end

"""
    es_quasineutral_phi!(sol, species, grid, solver::ESChargeForm; phase = 0)

φ from quasineutrality of the current state, Σ q n + P φ = 0; writes `sol.phi` and `sol.E = −∇φ`.
With `solver.variable_coefficients`, GMRES iteration counts are pushed to `iters` (a vector) if given.
"""
function es_quasineutral_phi!(sol::FieldSolution, species, grid::Grid, solver::ESChargeForm; phase = 0,
                              iters = nothing, charge = nothing)
    g = _es_geometry(grid, sol.phi.data, solver)
    md = _drift_species(species)
    cp = solver.w * md.m / grid.b0^2
    ρs = charge === nothing ? map(_ -> nothing, species) : charge     # per species: given charge density or nothing
    ρ = sum(c === nothing ? _charge_density(sp, grid, phase) : c for (sp, c) in zip(species, ρs)) .+ _fixed_charge(solver, g)
    reuse = solver.variable_coefficients && solver.krylov && solver.precondition_every > 1
    W = reuse ? _es_reused_qn_preconditioner(md, grid, solver, g, phase, cp, size(sol.phi.data);
                                             point = _es_point_symmetric(species)) :
                _es_qn_preconditioner(md, grid, g, phase, cp, _adiabatic_coef(solver))
    if solver.variable_coefficients
        nd = _species_density(md, grid, phase)
        a = _adiabatic_coef(solver, g)
        φ, it, _ = _es_krylov(φ -> _es_pol(cp, nd, φ, g, a), -ρ, W, g; solver.rtol)
        iters === nothing || push!(iters, it)
    else
        φ = _es_precondition(-ρ, W, g)
    end
    φ = _es_symmetrize_all(species, φ)
    copyto!(sol.phi.data, φ)
    E = es_field(φ, grid, g)
    foreach(d -> sol.E[d].data .= E[d].data, 1:3)
    return sol
end

# C of one species at the stage field: kick, then E×B push. For FullDK the parallel kick is split in halves
# around the E×B push: the two do not commute for k_z ≠ 0 at finite amplitude (their commutator is the E×B
# advection of E∥), and kick-then-push is first order in it.
function _push_stage!(sp, E, φ, grid, dt; phase)
    push_field!(sp, E, grid, dt; phase)
    push_drift!(sp, φ, grid, dt)
end
function _push_stage!(sp::FullDKSpecies, E, φ, grid, dt; phase)
    push_field!(sp, E, grid, dt / 2; phase)
    push_drift!(sp, φ, grid, dt)
    push_field!(sp, E, grid, dt / 2; phase)
end

# `pred`: per species a moment predictor (its charge from the moments, no push; es_moment_predictor.jl) or nothing.
function _es_trial_rho(species, saved, φ, E, grid, dt, phase; pred = nothing, g = nothing)
    ρ = zero(φ)
    for (i, sp) in enumerate(species)
        if pred !== nothing && pred[i] !== nothing
            ρ .+= sp.q .* _predict_density(pred[i], E, g)
            continue
        end
        _push_stage!(sp, E, ScalarField(φ), grid, dt; phase)
        push_free!(sp, grid, dt, SecondHalf(); phase)
        ρ .+= _charge_density(sp, grid, _phase_end(sp, grid, dt, phase))
        restore_state!(sp, saved[i])
    end
    return ρ
end

# Anderson acceleration of the corrections φ ↦ G(φ) (one trial push and model solve each). With the residuals
# r = G(φ) − φ of the last m + 1 corrections, the next iterate is G(φ_k) − Σ_j γ_j ΔG_j with γ minimising
# ‖r_k − Σ_j γ_j ΔR_j‖ (ΔR, ΔG: differences of successive r and G). The vectors stay on the backend; the m × m normal
# equations are solved on the host. m = 0 returns G(φ_k).
struct _Anderson{V}
    m::Int
    G::Vector{V}
    R::Vector{V}
end
_Anderson(m, like) = _Anderson(m, typeof(like)[], typeof(like)[])

function _anderson!(acc::_Anderson, φ, Gφ)
    acc.m == 0 && return Gφ
    push!(acc.G, Gφ)
    push!(acc.R, Gφ .- φ)
    length(acc.G) > acc.m + 1 && (popfirst!(acc.G); popfirst!(acc.R))
    k = length(acc.G)
    k == 1 && return Gφ
    dR = [acc.R[j+1] .- acc.R[j] for j in 1:k-1]
    dG = [acc.G[j+1] .- acc.G[j] for j in 1:k-1]
    H = [sum(dR[i] .* dR[j]) for i in 1:k-1, j in 1:k-1]
    b = [sum(dR[i] .* acc.R[k]) for i in 1:k-1]
    γ = (H + 1e-14 * maximum(abs, H) * _es_diag(ones(k - 1))) \ b
    out = copy(Gφ)
    for j in 1:k-1
        out .-= γ[j] .* dG[j]
    end
    return out
end

# Solution operators of the n̄ polarisation operator cp ∇⊥·(n̄(x1) ∇⊥) per (k2, k3): the quasineutrality solve itself
# without variable coefficients, its GMRES preconditioner with them. One dense N1 × N1 inverse per mode (∝ N1³).
function _es_qn_preconditioner(md, grid, g, phase, cp, a = nothing; sel = nothing)
    n = _to_host(_es_mean_x(_species_density(md, grid, phase), g))
    ks = sel === nothing ? vec(g.k) : vec(g.k)[sel]
    Pm = zeros(ComplexF64, length(n), length(n), length(ks))
    DnD = g.De * (n .* g.D)
    Nd = _es_diag(n)
    Ad = a === nothing ? nothing : _es_diag(a)
    for (m, k) in enumerate(ks)
        Pm[:, :, m] .= cp .* (DnD .- k[1]^2 .* Nd)
        Ad === nothing || (Pm[:, :, m] .-= Ad)
    end
    return _es_inverses(Pm, g; sel)
end

# The same, rebuilt every `solver.precondition_every` calls (and when cp or the field size change) and reused in between, as
# _es_reused_preconditioner: with variable coefficients it only preconditions GMRES, which meets `rtol` with any of them.
function _es_reused_qn_preconditioner(md, grid, solver, g, phase, cp, sz; point = false)
    key = (cp, sz)
    c = solver.qcache[]
    if c !== nothing && c.key == key && c.age < solver.precondition_every
        solver.qcache[] = (key = key, W = c.W, age = c.age + 1)
        return c.W
    end
    if ES_MODE_SYMMETRY[]
        mm = _es_mode_map(g, point && !g.wall)
        W = _es_mode_ops(_es_qn_preconditioner(md, grid, g, phase, cp, _adiabatic_coef(solver); sel = mm.reps), mm, g)
    else
        W = _es_qn_preconditioner(md, grid, g, phase, cp, _adiabatic_coef(solver))
    end
    solver.qcache[] = (key = key, W = W, age = 1)
    return W
end

# The n̄ preconditioner of the GMRES stage solves, rebuilt every `solver.precondition_every` steps (and when Δt, θ or
# the field size change) and reused in between: n̄(x1) changes slowly, and GMRES meets its tolerance with any
# nonsingular preconditioner, at worst in more iterations.
function _es_reused_preconditioner(species, grid, solver, g, dt, phase, θ, sz)
    key = (dt, θ, sz)
    c = solver.pcache[]
    if c !== nothing && c.key == key && c.age < solver.precondition_every
        solver.pcache[] = (key = key, W = c.W, age = c.age + 1)
        return c.W
    end
    if ES_MODE_SYMMETRY[]
        mm = _es_mode_map(g, _es_point_symmetric(species) && !g.wall)
        ops = _es_operators(species, grid, solver, g, dt, phase; sel = mm.reps)
        W = _es_mode_ops(_es_inverses(ops.A .+ ops.P ./ θ, g; sel = mm.reps), mm, g)
    else
        ops = _es_operators(species, grid, solver, g, dt, phase)
        W = _es_inverses(ops.A .+ ops.P ./ θ, g)
    end
    solver.pcache[] = (key = key, W = W, age = 1)
    return W
end

"""
    step_es_charge_form!(species, sol, grid, solver::ESChargeForm, dt; phase = 0, damping_rate = 0,
                         corrections = 2, iters = nothing)

One electrostatic X–C–X step: X(dt/2); stage potential φ^m from quasineutrality at t^{n+1} with
φ^m = θφ^{n+1} + (1 − θ)φ^n, θ = 1/2 + κ dt (`damping_rate` κ), from `corrections` trial pushes (the
first at φ^p = φ^n; with `solver.ion_response = :moments` the kinetic species are predicted from their moments
instead of pushed) continued by the model operator, optionally Anderson-accelerated (`solver.anderson`); C (kick,
E×B; for FullDK half kick, E×B, half kick) with
φ^m; X(dt/2); then φ^{n+1}
from quasineutrality of the new state (`sol.phi`, `sol.E`). `sol.phi` must hold φ^n on entry
([`es_quasineutral_phi!`](@ref) before the first step). With `solver.variable_coefficients`, the GMRES
iteration counts of the stage solves and of the final solve are pushed to `iters` if given. Returns φ^m
(on the backend of `sol.phi`).
"""
function step_es_charge_form!(species, sol::FieldSolution, grid::Grid, solver::ESChargeForm, dt::Real;
                              phase::Real = 0, damping_rate::Real = 0, corrections::Int = 2, iters = nothing)
    θ = 1 / 2 + damping_rate * dt
    1 / 2 <= θ <= 1 || throw(ArgumentError("θ = 1/2 + κ dt must lie in [1/2, 1], got $θ"))
    g = _es_geometry(grid, sol.phi.data, solver)
    foreach(sp -> _free_applied_ahead!(sp, grid, solver, dt, phase) || push_free!(sp, grid, dt, FirstHalf(); phase, B = sol.B), species)
    if solver.variable_coefficients && solver.krylov && solver.precondition_every > 1
        W = _es_reused_preconditioner(species, grid, solver, g, dt, phase, θ, size(sol.phi.data))
    else
        ops = _es_operators(species, grid, solver, g, dt, phase)
        W = _es_inverses(ops.A .+ ops.P ./ θ, g)
    end
    pred = map(sp -> _moment_predictor(sp, grid, dt, phase, solver), species)
    saved = map((sp, p) -> p === nothing ? save_state(sp) : nothing, species, pred)
    φn = copy(sol.phi.data)
    φm = copy(φn)
    ρfix = _fixed_charge(solver, g)
    acc = _Anderson(solver.anderson, φm)
    if solver.variable_coefficients
        A, P = _es_full_operators(species, grid, solver, g, dt, phase)
        Pφn = P(φn)
        for _ in 1:corrections
            Em = es_field(φm, grid, g)
            ρ = _es_trial_rho(species, saved, φm, Em, grid, dt, phase; pred, g) .+ ρfix
            lin = !solver.ion_jacobian ? nothing : map(p -> p === nothing ? nothing :
                (J = _predict_density_jacobian(p, Em, g); φ -> J(es_field(φ, grid, g))), pred)
            M(φ) = A(φ, lin) .+ P(φ) ./ θ
            rhs = -ρ .+ A(φm, lin) .+ (1 - θ) / θ .* Pφn
            if solver.krylov
                Gφ, it, _ = _es_krylov(M, rhs, W, g; solver.rtol)
                iters === nothing || push!(iters, it)
            else
                Gφ = _es_project(φm, g) .+ _es_precondition(rhs .- M(φm), W, g)
            end
            φm = _es_symmetrize_all(species, _anderson!(acc, φm, Gφ))
        end
    else
        Ad, Pd = _on(g.Dd, ops.A), _on(g.Dd, ops.P)
        Pφn = _es_batched_apply(Pd, _es_fft(φn, g))
        for _ in 1:corrections
            ρ = _es_trial_rho(species, saved, φm, es_field(φm, grid, g), grid, dt, phase; pred, g) .+ ρfix
            rhs = -_es_fft(ρ, g) .+ _es_batched_apply(Ad, _es_fft(φm, g)) .+ (1 - θ) / θ .* Pφn
            φm = _es_symmetrize_all(species, _anderson!(acc, φm, _es_ifft(_es_batched_apply(W, rhs), g)))
        end
    end
    E = es_field(φm, grid, g)
    charge = map(species) do sp
        _push_stage!(sp, E, ScalarField(φm), grid, dt; phase)
        _free_merge!(sp, grid, solver, dt, phase)       # charge density at t^{n+1}, or nothing after a plain X(dt/2)
    end
    es_quasineutral_phi!(sol, species, grid, solver; phase, iters, charge)
    return φm
end

# Projection of φ on the subspace that all species represent: the identity, except for species on a symmetric part of the
# box (point-mirror walls, point_mirror.jl: φ ← (φ + Pφ)/2). Without it the part of φ outside that subspace (seeded at
# round-off) meets the other species without the response of the restricted one, and grows.
_es_symmetrize_all(species, φ) = foldl((a, sp) -> _es_symmetrize(sp, a), species; init = φ)
_es_symmetrize(sp, φ) = φ

# --- Merged free streaming (`merge_free`) ---------------------------------------------------------------------------
_can_merge(sp) = false
_can_merge(sp::KineticSpecies) = (md = getfield(sp, :model); md.boundary isa Periodic && md.method isa Fourier)
_free_key(sp) = objectid(sp.dist.data)                  # the fcache key of a species (its f)

# End of a step: X(dt/2) at ¾ of this step and X(dt/2) at ¼ of the next (assumed: same dt, phase + Ω dt, as `_phase_end`)
# in one fused free streaming; returns the charge density after the first. Otherwise the plain X(dt/2), returning nothing.
function _free_merge!(sp, grid, solver, dt, phase)
    (solver.merge_free && _can_merge(sp)) || (push_free!(sp, grid, dt, SecondHalf(); phase); return nothing)
    next = _phase_end(sp, grid, dt, phase)
    n = _fused_advect_x!(sp, grid, (_kinetic_time(sp, grid, dt, phase, 0.75, 0.5),
                                    _kinetic_time(sp, grid, dt, next, 0.25, 0.5)); density_after = 1)
    solver.fcache[_free_key(sp)] = (dt, next)
    return sp.q .* n
end

# Start of a step: true if this species' X(dt/2) was applied ahead for this dt and phase (nothing to do); if it was
# applied for another dt or phase, it is undone first and false returned (the caller does the plain X(dt/2)).
function _free_applied_ahead!(sp, grid, solver, dt, phase)
    _can_merge(sp) || return false
    key = _free_key(sp)
    haskey(solver.fcache, key) || return false
    dt0, ph0 = pop!(solver.fcache, key)
    dt0 == dt && isapprox(ph0, phase; rtol = 1e-12, atol = 1e-12) && return true
    _fused_advect_x!(sp, grid, (_kinetic_time(sp, grid, dt0, ph0, 0.25, -0.5),))
    return false
end

"""
    es_sync_free!(species, grid, solver::ESChargeForm)

With `merge_free`, undo the X(dt/2) that the last step applied ahead to the kinetic species, so that their f is at the
end of that step (t^{n+1}) for moments, output or checkpoints. The next step then does its first X(dt/2) itself. A no-op
for species without a pending advance. Nyquist modes of x keep the factor cos² of the advance and undo (as two sweeps).
"""
function es_sync_free!(species, grid::Grid, solver::ESChargeForm)
    for sp in species
        _can_merge(sp) || continue
        key = _free_key(sp)
        haskey(solver.fcache, key) || continue
        dt0, ph0 = pop!(solver.fcache, key)
        _fused_advect_x!(sp, grid, (_kinetic_time(sp, grid, dt0, ph0, 0.25, -0.5),))
    end
    return species
end
