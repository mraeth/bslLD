# Electrostatic quasineutral charge form with an x-dependent profile, and its X–C–X step.
#
# Quasineutrality with the polarisation density of the drift species d,
#
#   Σ_s q_s n_s + P φ = 0,     P = m_d ∇⊥·(n_d ∇⊥)/b0²,
#
# is imposed at t^{n+1}. The species are kicked by the stage field E^m = −∇φ^m with
# φ^m = θ φ^{n+1} + (1 − θ) φ^n, θ = 1/2 + κ dt. The charge density after the step, ρ^{n+1}(φ^m), is predicted at a φ^p (by a
# trial push, or for kinetic species from their moments, es_moment_predictor.jl) and continued linearly with a model
# operator A of the species responses:
#
#   (A + P/θ) φ^m = −ρ^{n+1}(φ^p) + A φ^p + (1 − θ)/θ P φ^n,
#
#   A = Σ_magnetised (dt²/2)(q²/m) ∇·(n ∇)                              kick, then half a free push
#     + Σ_drift G(k∥) [(dt²/2)(q²/m) ∂∥(n ∂∥) + q dt (b̂×∇n)·∇/b0]       parallel kick; implicit E×B
#
# G(k∥) = ⟨e^{−i k∥ v∥ dt/2}⟩ over the Maxwellian of the drift species on its v∥ grid: the kick and the E×B push perturb f by
# ∂_v F_M and F_M shapes, which the second X(dt/2) streams along b̂. Without it the corrections converge only slowly once
# k∥ v_t dt ~ 1. After the step φ^{n+1} solves quasineutrality of the new state. The E×B term is the 3/2-padded
# product, as in the push of FullDK.
#
# Geometry: b̂ = x̂3; all x axes periodic, or point-mirror walls along x1 (the boundaries of the grid). With walls,
# whatever couples x1 nodes (the transforms over all x axes, the x1 matrices, the E×B product) works on the doubled box
# (boundaries.jl); φ and the densities are even under the image, ∂1φ and ∂2φ odd. The operators with the densities n(x)
# are applied pseudo-spectrally and solved by GMRES, preconditioned with the operators of n̄(x1), the average over x2
# (and x3): one dense x1 matrix per (k2, k3), built on the host. The solve runs on the backend of `sol.phi`.

"""
    ESChargeForm(; background = nothing, adiabatic = nothing, rtol = 1e-6, ion_response = :moments,
                 ion_moment_order = 5, precondition_every = 50)

Electrostatic quasineutral charge-form solve with the polarisation density of the single drift species, for
[`step_es_charge_form!`](@ref). The defaults are the values of the nonlinear production runs.

The boundaries of φ are those of the grid: periodic, or `PointMirror()` along x1.

- `background`: a fixed charge density (array of the spatial shape), e.g. immobile ions with only a drift species.
- `adiabatic = (n = n0, T = T)` (vectors along x1): Boltzmann ions of charge 1 that are not a species, n_i = n0 (1 − φ/T) with
  the whole φ, the zonal and the k⊥ = 0 parts included (e.g. an ETG model).
- `rtol`: relative residual of the GMRES solves (Krylov.jl).
- `ion_response`: `:moments` predicts the density of the kinetic species from velocity moments up to `ion_moment_order`
  (one push per step), `:push` measures it by a trial push.
- `precondition_every`: the GMRES preconditioners are rebuilt every that many steps, and when Δt, θ or the x axes or boundaries of the grid change.
"""
struct ESChargeForm{BG,AD}
    background::BG
    adiabatic::AD
    rtol::Float64
    ion_response::Symbol
    ion_moment_order::Int
    precondition_every::Int
    cache::Dict{Any,Any}       # geometry, preconditioners, moment tables; :ahead, the X(dt/2) applied ahead (`merge_free`)
end

function ESChargeForm(;
    background = nothing,
    adiabatic = nothing,
    rtol::Real = 1e-6,
    ion_response::Symbol = :moments,
    ion_moment_order::Int = 5,
    precondition_every::Int = 50,
)
    ion_response in (:push, :moments) ||
        throw(ArgumentError("ion_response must be :push or :moments"))
    ion_moment_order >= 1 || throw(ArgumentError("ion_moment_order must be ≥ 1"))
    precondition_every >= 1 || throw(ArgumentError("precondition_every must be ≥ 1"))
    if adiabatic !== nothing
        n, T = Vector{Float64}(adiabatic.n), Vector{Float64}(adiabatic.T)
        length(n) == length(T) ||
            throw(ArgumentError("adiabatic: n and T must have the same length"))
        all(>(0), T) || throw(ArgumentError("adiabatic: T must be positive"))
        adiabatic = (; n, T)
    end
    return ESChargeForm(
        background,
        adiabatic,
        Float64(rtol),
        ion_response,
        ion_moment_order,
        precondition_every,
        Dict{Any,Any}(),
    )
end

_to_host(a::Array) = a
_to_host(a::AbstractArray) = Array(a)

# `a` (a host array) on the backend of `like`.
_on(like::Array, a::Array) = a
_on(like, a::AbstractArray) = copyto!(similar(like, eltype(a), size(a)), a)

# --- Geometry and Fourier operations ----------------------------------------------------------------------------------

# The solve is restricted to the modes `mask`: no Nyquist modes (null space of the even-N spectral derivatives), and no
# k1 = k2 = 0 modes, where the polarisation density does not fix φ, unless Boltzmann ions do (`fixed_kperp0`).
# With point-mirror walls all of it is the geometry of the doubled box (N1 ↦ 2N1 − 2 nodes).
struct _ESGeometry{B,WT,IK,MK,RP}
    boundary::B                      # of x1
    weight::WT                       # of the stored x1 nodes in inner products: 1/2 on walls, else 1 (backend)
    nx::Int
    ik::IK                           # i k_d along each x axis, Nyquist zero, shaped to broadcast (backend)
    mask::MK                         # 1 on the solved modes, 0 elsewhere (backend)
    D::Matrix{Float64}               # d/dx1 as a matrix (host)
    k::Array{NTuple{2,Float64}}      # (k2, k3) per Fourier index of x2 (and x3); k3 = 0 without an x3 axis (host)
    fixed_kperp0::Bool
    reps::Vector{Int}                # one index of k per pair ±(k2, k3), without Nyquist: n̄ operators have M(−k) = conj M(k)
    rep::RP                          # per index its position in reps, negative: conjugate, 0: Nyquist (backend)
end

"""
    _es_geometry(grid, like = zeros(…); fixed_kperp0 = false)

Geometry of the ES solve with the boundaries of the grid; its backend arrays live on the backend of `like`, an array of
the spatial shape.
"""
function _es_geometry(
    grid::Grid,
    like::AbstractArray = zeros(Tuple(length.(grid.xaxes)));
    fixed_kperp0::Bool = false,
)
    _check_boundaries(grid)
    boundary, walls = grid.boundary[1], has_walls(grid, 1)
    grid.Bdir == 3 || throw(ArgumentError("ESChargeForm needs b̂ = x̂3 (Bdir = 3)"))
    nx = ndims(like)
    2 <= nx <= 3 || throw(ArgumentError("ESChargeForm needs 2 or 3 spatial axes, got $nx"))
    weight = ones(size(like, 1))
    walls && (weight[[1, end]] .= 1 / 2)
    L1 = (walls ? 2 : 1) * (grid.max[1] - grid.min[1])
    like = similar(like, _x1_dims(like, boundary))
    N = size(like)
    iseven(N[1]) ||
        throw(ArgumentError("the x1 axis needs an even number of nodes, got $(N[1])"))
    kh = [_to_host(spectral_wavenumbers(like, grid.delta[d], d)) for d = 1:nx]
    ik =
        ntuple(d -> _on(like, reshape(im .* kh[d], ntuple(i -> i == d ? N[d] : 1, nx))), nx)
    nyquist(J, d) = iseven(N[d]) && J[d] == N[d] ÷ 2 + 1
    mask = map(CartesianIndices(N)) do J
        any(d -> nyquist(J, d), 1:nx) && return 0.0
        return Float64(fixed_kperp0 || J[1] > 1 || J[2] > 1)
    end
    I = CartesianIndices(N[2:nx])
    L = LinearIndices(I)
    reps, rep = Int[], zeros(Int32, length(I))
    for J in I
        any(d -> nyquist((1, Tuple(J)...), d), 2:nx) && continue
        minus = L[ntuple(d->mod(1-J[d], N[d+1])+1, nx-1)...]
        minus < L[J] ? (rep[L[J]] = -rep[minus]) :
        (push!(reps, L[J]); rep[L[J]] = length(reps))
    end
    return _ESGeometry(
        boundary,
        _on(like, weight),
        nx,
        ik,
        _on(like, mask),
        _spectral_diff_matrix(N[1], L1),
        map(J -> (kh[2][J[1]], nx == 3 ? kh[3][J[2]] : 0.0), I),
        fixed_kperp0,
        reps,
        _on(like, rep),
    )
end

# The geometry of a solver, kept in its cache.
function _es_geometry(grid::Grid, like::AbstractArray, solver::ESChargeForm)
    key = (
        :geometry,
        typeof(like),
        size(like),
        Tuple(grid.min),
        Tuple(grid.max),
        grid.boundary,
    )
    return get!(solver.cache, key) do
        _es_geometry(grid, like; fixed_kperp0 = solver.adiabatic !== nothing)
    end
end

# Periodic spectral differentiation matrix on N nodes (N even) of a period L.
function _spectral_diff_matrix(N::Int, L::Real)
    h = 2π / N
    return [
        i == j ? 0.0 : 0.5 * (-1)^(i - j) * cot((i - j) * h / 2) * (2π / L) for
        i = 1:N, j = 1:N
    ]
end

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

# Transforms of real arrays over all x axes (from and to the stored x1 nodes; `parity` of `a` under the point mirror),
# and over x2 (and x3) only (the index of the n̄ operators).
_es_fftx(a, g::_ESGeometry, parity = 1) =
    _planned_fft(complex(_extended(a, g.boundary, parity)), 1:g.nx)
_es_ifftx(a, g::_ESGeometry) = real.(_half(_planned_fft(a, 1:g.nx, true), g.boundary))
_es_fft(a, g::_ESGeometry) = _planned_fft(complex(a), 2:g.nx)
_es_ifft(a, g::_ESGeometry) = real(_planned_fft(a, 2:g.nx, true))
_es_mean_x(a, g::_ESGeometry) = vec(sum(a; dims = 2:g.nx)) ./ prod(size(a)[2:g.nx])

_es_project(a, g::_ESGeometry) = _es_ifftx(g.mask .* _es_fftx(a, g), g)

"""
    es_field(φ, grid)

E = −∇φ of an array `φ` of the spatial shape: three components, with the boundaries of the grid, on the backend of `φ`.
"""
function es_field(φ::AbstractArray, grid::Grid, g::_ESGeometry = _es_geometry(grid, φ))
    φ̂ = _es_fftx(φ, g)
    return VectorField([
        ScalarField(d <= g.nx ? _es_ifftx(-g.ik[d] .* φ̂, g) : zero(φ)) for d = 1:3
    ])
end

# Σ_d ∂_d(n ∂_d φ) over the axes `dims`: ∇⊥·(n ∇⊥φ) and ∂∥(n ∂∥φ).
function _es_div(n, φ, g::_ESGeometry, dims)
    φ̂ = _es_fftx(φ, g)
    flux(d) = _es_fftx(n .* _es_ifftx(g.ik[d] .* φ̂, g), g, d <= 2 ? -1 : 1)
    return _es_ifftx(sum(d -> g.ik[d] .* flux(d), dims), g)
end
_es_perp(n, φ, g::_ESGeometry) = _es_div(n, φ, g, 1:2)
_es_par(n, φ, g::_ESGeometry) = g.nx == 3 ? _es_div(n, φ, g, 3:3) : zero(φ)

# The E×B product ∂1n ∂2φ − ∂2n ∂1φ, 3/2-padded as the push of FullDK (exbBracketCart.jl; `P` is its block plan for arrays
# of the shape of n).
_es_exb(n, φ, P) = _exb_bracket_padded!(similar(n), n, _padded_gradient(φ, P), P)

# --- Species ----------------------------------------------------------------------------------------------------------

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

_drift_species(species) = (
    d = filter(is_drift, collect(species));
    length(d) == 1 ? only(d) :
    throw(
        ArgumentError(
            "the polarisation density needs exactly one drift species, got $(length(d))",
        ),
    )
)

# Charge density q n of a species (no currents), on its backend.
_charge_density(sp, grid) = moments_at(sp, grid, 0)[1]
_charge_density(sp::KineticSpecies, grid) = sp.q .* compute_density(sp.dist, grid).data
_charge_density(sp::FullDKSpecies, grid) =
    sp.q .* compute_density(sp.dist, _model_grid(sp, grid)).data

_species_density(sp, grid) = _charge_density(sp, grid) ./ sp.q

# The charge that is no species: `background` and the Boltzmann ions at φ = 0.
_fixed_charge(s::ESChargeForm, g) =
    (s.background === nothing ? 0 : _on(g.mask, _to_host(s.background))) .+
    (s.adiabatic === nothing ? 0 : _on(g.mask, reshape(s.adiabatic.n, :, 1)))

# --- n̄ operators (preconditioners) ----------------------------------

# (A, P) of the header with n̄(x1) at the indices g.reps, as host arrays (N1, N1, indices), N1 the nodes of g (the
# doubled box for a point mirror, with the vectors along x1 extended evenly).
function _es_operators(species, grid, solver::ESChargeForm, g::_ESGeometry, dt)
    drift = _drift_species(species)
    D, N1 = g.D, size(g.D, 1)
    ks = g.k[g.reps]
    A, P = zeros(ComplexF64, N1, N1, length(ks)), zeros(ComplexF64, N1, N1, length(ks))
    even(v) = _extended(v, g.boundary)
    a =
        solver.adiabatic === nothing ? zeros(N1) :
        even(solver.adiabatic.n ./ solver.adiabatic.T)
    for sp in species
        nh = _to_host(_es_mean_x(_species_density(sp, grid), g))
        n = even(nh)
        DnD, Dn = D * (n .* D), D * n
        c, cp = dt^2 / 2 * sp.q^2 / sp.m, sp.m / grid.b0^2
        G = Dict(
            k3 => even(_streaming_factor(sp, k3, dt) .* ones(length(nh))) for
            k3 in unique(last.(ks))
        )
        Threads.@threads for m in eachindex(ks)
            k2, k3 = ks[m]
            if sp === drift
                P[:, :, m] .= cp .* DnD
                for i = 1:N1
                    P[i, i, m] -= cp * k2^2 * n[i] + a[i]
                    A[i, i, m] +=
                        G[k3][i] * (im * k2 * sp.q * dt / grid.b0 * Dn[i] - c * k3^2 * n[i])
                end
            else
                A[:, :, m] .+= c .* DnD
                for i = 1:N1
                    A[i, i, m] -= c * (k2^2 + k3^2) * n[i]
                end
            end
        end
    end
    return (; A, P)
end

# Galerkin form of M x = r on the solved modes, with Π the projector on the x1 modes left out (the zigzag (−1)^j, and the
# constant at k2 = 0): (Π⊥ M Π⊥ + cΠ) x = Π⊥ r gives Π x = 0 and Π⊥(M x − r) = 0. (Regularising only M + cΠ, with r
# projected, leaves a Π component in x through M and makes the θ-step map non-neutral: |g| up to 1.46 at Δt = 0.5, θ = 1/2.)
function _es_galerkin(M, k2, g::_ESGeometry)
    N = size(M, 1)
    zigzag = [(-1.0)^j for j = 1:N] ./ sqrt(N)
    Z =
        iszero(k2) && !g.fixed_kperp0 ? hcat(zigzag, ones(N) ./ sqrt(N)) :
        reshape(zigzag, N, 1)
    MΠ⊥ = M .- (M * Z) * Z'
    return MΠ⊥ .- Z * (Z' * MΠ⊥) .+ maximum(abs, M) .* (Z * Z'), I - Z * Z'
end

# The solution operators W = (Π⊥ M Π⊥ + cΠ)⁻¹ Π⊥ of the host operators M at g.reps, by LAPACK on the host (one BLAS thread per
# index; on 8 cores faster than a batched Gauss–Jordan kernel on an H100), on the backend of the geometry. Only the rows
# of the stored x1 nodes are kept.
function _es_inverses(M::Array{<:Complex,3}, g::_ESGeometry)
    rows = axes(_half(view(M, :, 1, 1), g.boundary), 1)
    W = similar(M, length(rows), size(M, 2), size(M, 3))
    nb = BLAS.get_num_threads()
    BLAS.set_num_threads(1)
    try
        Threads.@threads for m in axes(M, 3)
            G, Q = _es_galerkin(M[:, :, m], g.k[g.reps[m]][1], g)
            W[:, :, m] .= view(G \ Q, rows, :)
        end
    finally
        BLAS.set_num_threads(nb)
    end
    return _on(g.mask, W)
end

@kernel function _es_matvec_kernel!(y, @Const(W), @Const(x), @Const(rep))
    i, m = @index(Global, NTuple)
    r = rep[m]
    acc = zero(eltype(y))
    if r != 0
        for j in axes(W, 2)
            w = W[i, j, abs(r)]
            acc += (r < 0 ? conj(w) : w) * x[j, m]
        end
    end
    y[i, m] = acc
end

# W applied to a real array: y[:, J] = W(J) x̂[:, J] for every Fourier index J, with the operators W at g.reps (0 at Nyquist).
function _es_apply(W, x, g::_ESGeometry)
    X = _es_fft(_extended(x, g.boundary), g)
    X2 = reshape(X, size(X, 1), :)
    Y = similar(X, size(x))
    Y2 = reshape(Y, size(Y, 1), :)
    be = get_backend(X)
    _es_matvec_kernel!(be)(Y2, W, X2, g.rep; ndrange = size(Y2))
    KernelAbstractions.synchronize(be)
    return _es_ifft(Y, g)
end

# `build()`, reused for `every` calls with the same key.
function _es_reuse!(build, solver, name, key, every)
    c = get(solver.cache, name, nothing)
    (c === nothing || c.key != key || c.age >= every) && (c = (; key, W = build(), age = 0))
    solver.cache[name] = (; key, c.W, age = c.age + 1)
    return c.W
end

# --- Operators with the densities n(x), and GMRES ----------------------------------------------------------------------

# A and P of the header as functions of real arrays. `A(φ, lin)`: `lin` per species nothing or a linear map δφ ↦ δn (the
# moment predictor's Jacobian) that replaces the model response of that species.
function _es_full_operators(species, grid, solver::ESChargeForm, g::_ESGeometry, dt)
    ns = [_species_density(sp, grid) for sp in species]
    N1 = size(ns[1], 1)
    G = map(species) do sp                             # G(k∥) of the drift species, shaped (x1, 1, k3)
        (g.nx == 3 && is_drift(sp)) || return nothing
        Gs = [_streaming_factor(sp, k3, dt) .* ones(N1) for (_, k3) in g.k[1, :]]
        _on(g.mask, reshape(reduce(hcat, Gs), N1, 1, :))
    end
    stream(y, G) = G === nothing ? y : _es_ifft(G .* _es_fft(y, g), g)
    pad = _pad_plan_block(ns[1], size(ns[1]), grid)
    function A(φ, lin)
        y = zero(φ)
        for (sp, n, G, J) in zip(species, ns, G, lin)
            c = dt^2 / 2 * sp.q^2 / sp.m
            if J !== nothing
                y .+= sp.q .* J(φ)
            elseif is_drift(sp)
                exb = _es_exb(n, φ, pad)
                y .+= stream(c .* _es_par(n, φ, g) .+ (sp.q * dt / grid.b0) .* exb, G)
            else
                y .+= c .* _es_div(n, φ, g, 1:g.nx)
            end
        end
        return y
    end
    P = _es_polarisation(
        ns[findfirst(is_drift, collect(species))],
        species,
        grid,
        solver,
        g,
    )
    return A, P
end

# φ ↦ P φ with the drift density n, and the Boltzmann response −(n0/T) φ of `adiabatic`.
function _es_polarisation(n, species, grid, solver::ESChargeForm, g::_ESGeometry)
    cp, ad = _drift_species(species).m / grid.b0^2, solver.adiabatic
    ad === nothing && return φ -> cp .* _es_perp(n, φ, g)
    a = _on(g.mask, reshape(ad.n ./ ad.T, :, 1))
    return φ -> cp .* _es_perp(n, φ, g) .- a .* φ
end

# A function y ← f(x) on vectors of length n as the matrix that Krylov.jl expects.
struct _ESOperator{T,F}
    f::F
    n::Int
end
Base.size(A::_ESOperator) = (A.n, A.n)
Base.size(A::_ESOperator, d::Integer) = d <= 2 ? A.n : 1
Base.eltype(::_ESOperator{T}) where {T} = T
mul!(y::AbstractVector, A::_ESOperator, x::AbstractVector) = copyto!(y, A.f(x))

# Solves M x = b on the solved modes: GMRES on Q M x = Q b (Q = _es_project), right-preconditioned with the solution
# operators W of the n̄ operator. Returns x and the number of iterations.
function _es_krylov(M, b, W, g::_ESGeometry; rtol, maxiter = 200)
    Qb = vec(_es_project(b, g))
    op(f) = (
        h = x -> vec(f(reshape(x, size(b))));
        _ESOperator{eltype(Qb),typeof(h)}(h, length(Qb))
    )
    x, st = Krylov.gmres(
        op(x -> _es_project(M(x), g)),
        Qb;
        N = op(r -> _es_apply(W, r, g)),
        rtol,
        atol = 0.0,
        itmax = maxiter,
        history = true,
    )
    st.solved ||
        @warn "ES charge form: GMRES not converged" iterations = st.niter relative_residual =
            st.residuals[end] / norm(Qb) rtol
    return reshape(x, size(b)), st.niter
end

"""
    es_quasineutral_phi!(sol, species, grid, solver::ESChargeForm; iters = nothing)

φ from quasineutrality of the current state, Σ q n + P φ = 0; writes `sol.phi` and `sol.E = −∇φ`. The GMRES iteration
count is pushed to `iters` (a vector) if given.
"""
function es_quasineutral_phi!(
    sol::FieldSolution,
    species,
    grid::Grid,
    solver::ESChargeForm;
    iters = nothing,
    charge = map(sp -> _charge_density(sp, grid), species),
)
    g = _es_geometry(grid, sol.phi.data, solver)
    rhs = .-(sum(charge) .+ _fixed_charge(solver, g))
    key = (size(rhs), Tuple(grid.delta), g.boundary)
    W = _es_reuse!(solver, :quasineutrality, key, solver.precondition_every) do
        _es_inverses(_es_operators(species, grid, solver, g, 0).P, g)
    end
    nd = _species_density(_drift_species(species), grid)
    P = _es_polarisation(nd, species, grid, solver, g)
    φ, it = _es_krylov(P, rhs, W, g; solver.rtol)
    iters === nothing || push!(iters, it)
    copyto!(sol.phi.data, φ)
    E = es_field(φ, grid, g)
    foreach(d -> sol.E[d].data .= E[d].data, 1:3)
    return sol
end

"""
    init_fields(species, grid, solver::ESChargeForm; B = background_field(grid)) -> FieldSolution
    init_fields(species, grid, solver; E = zero_vectorfield3(grid), B = background_field(grid)) -> FieldSolution

The fields at the start of a run, on the active backend. `ESChargeForm`: φ and E = −∇φ from quasineutrality of `species`
([`es_quasineutral_phi!`](@ref)); a solver used before is ready for the new state. Electromagnetic solvers (`EMSolverDKPol`,
`EMSolverDKNoPol`, `EMSolverVacuum`): the given initial `E` and `B`; the grid must be periodic, as these solvers are.

On a grid with walls the distributions must have the symmetry of the walls, f(x_w, x2, v⊥) = f(x_w, −x2, −v⊥); a violation
above 1e-10 of max f is an error. An initial perturbation is symmetric if it vanishes on the walls, and a kinetic
equilibrium if its profiles are continued evenly beyond them.
"""
function init_fields(species, grid::Grid, solver::ESChargeForm; B = background_field(grid))
    foreach(sp -> _check_model_grid(sp, grid), species)
    has_walls(grid, 1) && foreach(sp -> _check_wall_symmetry(sp, grid), species)
    delete!(solver.cache, :ahead)
    return es_quasineutral_phi!(
        FieldSolution(zero_vectorfield3(grid), B),
        species,
        grid,
        solver,
    )
end
function init_fields(
    species,
    grid::Grid,
    solver::Union{EMSolverDKPol,EMSolverDKNoPol,EMSolverVacuum};
    E = zero_vectorfield3(grid),
    B = background_field(grid),
)
    _check_periodic(grid, nameof(typeof(solver)))
    return FieldSolution(E, B)
end

# A wall is its own image: the check that f(x_w, x2, v⊥) = f(x_w, −x2, −v⊥) on both walls, on host copies of the two
# planes. Species without a distribution are not checked.
_check_wall_symmetry(sp, grid) = nothing
function _check_wall_symmetry(sp::DistSpecies, grid)
    f, NX = sp.data, length(grid.xaxes)
    perp = is_drift(sp) ? () : NX .+ Tuple(filter(_is_perp, 1:length(grid.vaxes)))
    asymmetry = maximum((1, size(f, 1))) do i
        p = Array(f[i:i, ntuple(_->Colon(), ndims(f)-1)...])
        image = reverse(circshift(reverse(p; dims = 2), (0, 1)); dims = perp)
        maximum(abs, p .- image)
    end
    top = maximum(abs, f)
    asymmetry <= 1e-10 * top || throw(
        ArgumentError(
            "f of the species with q = $(sp.q), m = $(sp.m) does not have the symmetry of the walls: f(x_w, x2, v⊥) and " *
            "f(x_w, −x2, −v⊥) differ by $(asymmetry / top) of max f",
        ),
    )
    return nothing
end

# --- Step ----------------------------------------------------------------------------------------------------------------

# C of one species at the stage field: the kick; for FullDK also the E×B push, with the parallel kick split in halves
# around the E×B push: the two do not commute for k_z ≠ 0 at finite amplitude (their commutator is the E×B
# advection of E∥), and kick-then-push is first order in it.
function _push_stage!(sp, E, φ, grid, simTime)
    advectV!(sp, grid, substep(simTime, grid, 0, 1), E)
end
function _push_stage!(sp::FullDKSpecies, E, φ, grid, simTime)
    advectV!(sp, grid, substep(simTime, grid, 0, 1 / 2), E)
    advectExB!(sp, grid, substep(simTime, grid, 0, 1), φ)
    advectV!(sp, grid, substep(simTime, grid, 1 / 2, 1), E)
end

# Charge density after the stage at φ, E: per species from its moment predictor in `pred`, or by a trial push from `saved`.
function _es_trial_rho(species, pred, saved, φ, E, grid, simTime)
    ρ = zero(φ)
    for (sp, p, s) in zip(species, pred, saved)
        if p !== nothing
            ρ .+= sp.q .* _predict_density(p, E)
            continue
        end
        _push_stage!(sp, E, ScalarField(φ), grid, simTime)
        advectX!(sp, grid, substep(simTime, grid, 1 / 2, 1))
        apply_filters!(sp, simTime.dt)
        ρ .+= _charge_density(sp, grid)
        restore_state!(sp, s)
    end
    return ρ
end

# Anderson acceleration of the corrections φ ↦ G(φ), over the last _ANDERSON_DEPTH + 1 of them: `Gs` and `Rs` collect G(φ) and
# the residuals r = G(φ) − φ. The next iterate is G(φ_k) − Σ_j γ_j ΔG_j with γ minimising ‖r_k − Σ_j γ_j ΔR_j‖ in the
# norm with the weights `w` (`weight` of the geometry; on a half box that is the norm of the doubled box).
const _ANDERSON_DEPTH = 3
function _anderson!(Gs, Rs, φ, Gφ, w)
    push!(Gs, Gφ)
    push!(Rs, Gφ .- φ)
    length(Gs) > _ANDERSON_DEPTH + 1 && (popfirst!(Gs); popfirst!(Rs))
    dG, dR = diff(Gs), diff(Rs)
    H = [sum(w .* a .* b) for a in dR, b in dR]
    (isempty(H) || iszero(H)) && return Gφ
    γ = (H + 1e-14 * maximum(abs, H) * I) \ [sum(w .* a .* Rs[end]) for a in dR]
    return Gφ .- sum(γ .* dG)
end

"""
    step_es_charge_form!(species, sol, grid, solver::ESChargeForm, simTime; damping_rate = 0,
                         corrections = 2, merge_free = false, iters = nothing)

One electrostatic X–C–X step over dt = `simTime.dt` from the reference gyro-phase `simTime.phase`; `simTime` is not
changed, advance it after the step with [`advance!(simTime, grid)`](@ref advance!). X(dt/2); stage potential
φ^m = θφ^{n+1} + (1 − θ)φ^n from quasineutrality at t^{n+1}, θ = 1/2 + κ dt (`damping_rate` κ; production runs use 0.5), by
`corrections` Anderson-accelerated corrections, the first at φ^p = φ^n; C with φ^m (kick, E×B; for FullDK half kick, E×B,
half kick); X(dt/2); then φ^{n+1} from quasineutrality of the new state (`sol.phi`, `sol.E`). `sol.phi` must hold φ^n on entry
([`init_fields`](@ref) before the first step). The GMRES iteration counts of the stage solves and of the final solve are
pushed to `iters` if given. Returns φ^m (on the backend of `sol.phi`).

`merge_free = true` saves time when f is not read after this step: the X(dt/2) at its end and the X(dt/2) at the start of
the next step are done as one fused free streaming (advectorFused.jl; kinetic species with the method `Fourier`), so f of
those species is left ahead by X(dt/2). `sol` and the other species are at t^{n+1} in any case. Leave it `false` on steps
followed by moments, output or a checkpoint. It has no effect on the last step of `simTime`. The next step must use the
same `solver`, which knows that f is ahead; if its dt or phase differ from the ones assumed, it undoes the advance first.
"""
function step_es_charge_form!(
    species,
    sol::FieldSolution,
    grid::Grid,
    solver::ESChargeForm,
    simTime::SimulationTime;
    damping_rate::Real = 0,
    corrections::Int = 2,
    merge_free::Bool = false,
    iters = nothing,
)
    dt = simTime.dt
    θ = 1 / 2 + damping_rate * dt
    1 / 2 <= θ <= 1 || throw(ArgumentError("θ = 1/2 + κ dt must lie in [1/2, 1], got $θ"))
    foreach(sp -> _check_model_grid(sp, grid), species)       # before any species is changed
    g = _es_geometry(grid, sol.phi.data, solver)
    ahead = pop!(solver.cache, :ahead, nothing)
    foreach(sp -> _free_start!(sp, grid, simTime, ahead), species)

    φn = copy(sol.phi.data)
    key = (dt, θ, size(φn), Tuple(grid.delta), g.boundary)
    W = _es_reuse!(solver, :stage, key, solver.precondition_every) do
        ops = _es_operators(species, grid, solver, g, dt)
        _es_inverses(ops.A .+ ops.P ./ θ, g)
    end
    pred = map(sp -> _moment_predictor(sp, grid, simTime, solver), species)
    saved = map((sp, p) -> p === nothing ? save_state(sp) : nothing, species, pred)
    A, P = _es_full_operators(species, grid, solver, g, dt)
    Pφn = P(φn)
    φm, Gs, Rs = φn, typeof(φn)[], typeof(φn)[]
    for _ = 1:corrections
        E = es_field(φm, grid, g)
        ρ =
            _es_trial_rho(species, pred, saved, φm, E, grid, simTime) .+
            _fixed_charge(solver, g)
        lin = map(pred) do p                 # a Newton step for the species with a moment predictor
            p === nothing && return nothing
            J = _predict_density_jacobian(p, E)
            return φ -> J(es_field(φ, grid, g))
        end
        rhs = A(φm, lin) .- ρ .+ (1 - θ) / θ .* Pφn
        Gφ, it = _es_krylov(φ -> A(φ, lin) .+ P(φ) ./ θ, rhs, W, g; solver.rtol)
        iters === nothing || push!(iters, it)
        φm = _anderson!(Gs, Rs, φm, Gφ, g.weight)
    end

    E = es_field(φm, grid, g)
    merge = merge_free && !_last_step(simTime)
    charge = map(species) do sp
        _push_stage!(sp, E, ScalarField(φm), grid, simTime)
        _free_end!(sp, grid, simTime, merge)
    end
    merge && (
        solver.cache[:ahead] =
            map(ab -> substep(simTime, grid, ab...), ((1, 3 / 2), (3 / 2, 1)))
    )
    es_quasineutral_phi!(sol, species, grid, solver; iters, charge)
    return φm
end

# --- Free streaming at the ends of the step, merged with the neighbouring step's (`merge_free`) -------------------------

# The fused streaming is the Fourier one, so only species that use that method are merged.
_can_merge(sp) = false
_can_merge(sp::KineticSpecies) = sp.method isa Fourier

# Whether `continue_advection` ends the run after this step.
_last_step(t::SimulationTime) = t.current_T + t.dt >= t.final_T || t.step + 1 >= t.nmax

# X(dt/2) at the start of a step. `ahead`: nothing, or this streaming as it was applied at the end of the last step, and its
# undo. If it was for another dt or phase, it is undone first.
function _free_start!(sp, grid, simTime, ahead)
    t = substep(simTime, grid, 0, 1 / 2)
    if ahead !== nothing && _can_merge(sp)
        done, undo = ahead
        done.dt == t.dt &&
            isapprox(done.phase, t.phase; rtol = 1e-12, atol = 1e-12) &&
            return nothing
        advectX!(sp, grid, undo)
    end
    return advectX!(sp, grid, t)
end

# X(dt/2) at the end of a step, with `merge` fused with the one at the start of the next (same dt). Returns the charge
# density at t^{n+1}.
function _free_end!(sp, grid, simTime, merge)
    t = substep(simTime, grid, 1 / 2, 1)
    if merge && _can_merge(sp)
        return sp.q .* _fused_advect_x!(sp, grid, (t, substep(simTime, grid, 1, 3 / 2)))
    end
    advectX!(sp, grid, t)
    apply_filters!(sp, simTime.dt)
    return _charge_density(sp, grid)
end
