# --- ExB drift: semi-discrete time derivative ---------------------------------
#
# Evaluates the right-hand side of the ExB drift advection as a Poisson bracket in
# the x1-x2 plane,
#
#   ∂f/∂t = {f, g} = ∂f/∂x1 ∂g/∂x2 − ∂g/∂x1 ∂f/∂x2 ,   g = φ / B_0 ,
#
# for B_0 = grid.b0 along x3. Derivatives are spectral (Nyquist wavenumber zero, as `differentiate!`
# from spectral_operators.jl), so the bracket is skew-symmetric by construction and no
# Arakawa-style averaging of finite-difference forms is needed. The bracket is batched
# over x3 (when NX == 3) and over all velocity dimensions purely by broadcasting. The FFTs run over
# the leading axes (x1, x2) together, which every FFT backend can batch (rocFFT cannot batch a 1D
# transform along x2 over axes on both sides of it).
#
# Time integration is left to the caller; `exb_euler!` provides a single fused explicit
# stage from which multi-stage schemes can be built.

struct ExBBracketPlan{FB,DGX,DG,CF,CX,PF,PX,K}
    df_buf1::FB  # ∂f/∂x1, phase-space sized
    df_buf2::FB  # ∂f/∂x2, phase-space sized
    dg_x::DGX    # (∂g/∂x1, ∂g/∂x2), x-shaped
    dg::DG       # same memory reshaped to full phase-space rank for broadcasting
    fhat::CF     # complex buffer, phase-space sized
    ghat::CX     # complex buffer, x-shaped
    plans_f::PF  # in-place (forward, inverse) FFT over x1, x2 of fhat
    plans_g::PX  # same for ghat
    k::K         # (k1, k2) on the backend, Nyquist zeroed
end

function ExBBracketPlan(
    f::DistributionGrid{Float64,NX,NV,NXNV,Cart},
    grid::CartGrid,
) where {NX,NV,NXNV}
    NX >= 2 || throw(
        ArgumentError("the ExB bracket requires at least two spatial dimensions, got $NX"),
    )
    xshape = ntuple(i -> length(grid.xaxes[i]), Val(NX))
    broadcast_shape = ntuple(i -> i <= NX ? xshape[i] : 1, Val(NXNV))
    dg_x = ntuple(_ -> similar(f.data, Float64, xshape), Val(2))
    dg = map(a -> reshape(a, broadcast_shape), dg_x)
    fhat = similar(f.data, ComplexF64)
    ghat = similar(f.data, ComplexF64, xshape)
    plans(a) = (plan_fft!(a, 1:2), plan_ifft!(a, 1:2))
    return ExBBracketPlan(
        similar(f.data, Float64),
        similar(f.data, Float64),
        dg_x,
        dg,
        fhat,
        ghat,
        plans(fhat),
        plans(ghat),
        ntuple(d -> spectral_wavenumbers(f.data, grid, d), 2),
    )
end

# out = ∂a/∂x_d (d = 1, 2) through the complex buffer `buf` and its FFT plans over x1, x2.
function _exb_derivative!(out, a, buf, (P, iP), k, d)
    buf .= a
    P * buf
    kd = reshape(k[d], ntuple(i -> i == d ? length(k[d]) : 1, ndims(buf)))
    buf .*= im .* kd
    iP * buf
    out .= real.(buf)
    return out
end

const _exb_plan_cache = IdDict{Any,Dict{Any,ExBBracketPlan}}()
const _exb_plan_cache_lock = ReentrantLock()

@inline _exb_plan_cache_key(grid::CartGrid) = (grid.xaxes, grid.vaxes, grid.Bdir)

function _get_exb_plan(
    f::DistributionGrid{Float64,NX,NV,NXNV,Cart},
    grid::CartGrid,
) where {NX,NV,NXNV}
    lock(_exb_plan_cache_lock) do
        plans_for_data = get!(() -> Dict{Any,ExBBracketPlan}(), _exb_plan_cache, f.data)
        get!(() -> ExBBracketPlan(f, grid), plans_for_data, _exb_plan_cache_key(grid))
    end
end

function _similar_distribution(
    f::DistributionGrid{DT,NX,NV,NXNV,ID},
) where {DT,NX,NV,NXNV,ID}
    new_raw = similar(f.data)
    new_sf = ScalarField(new_raw)
    return DistributionGridImpl{NX,NV,ID,typeof(new_sf)}(new_sf)
end

# Fill plan.dg with ∇_{x1,x2}(φ/B_0) and plan.df_buf{1,2} with ∂f/∂x{1,2}. All reads of
# `f` happen here, so callers may safely write their output over `f` afterwards.
function _exb_setup!(
    f::DistributionGrid{Float64,NX,NV,NXNV,Cart},
    phi::ScalarField,
    grid::CartGrid,
    plan::ExBBracketPlan,
) where {NX,NV,NXNV}
    NX >= 2 || throw(
        ArgumentError("the ExB bracket requires at least two spatial dimensions, got $NX"),
    )
    grid.Bdir == 3 || throw(
        ArgumentError("the ExB bracket assumes B along x3, got grid.Bdir = $(grid.Bdir)"),
    )
    size(phi.data) == size(plan.dg_x[1]) || throw(
        ArgumentError(
            "potential of size $(size(phi.data)) does not match the spatial grid $(size(plan.dg_x[1]))",
        ),
    )

    grid.b0 == 0.0 && error("ExB bracket requires nonzero b0")
    inv_b0 = inv(grid.b0)
    for d = 1:2
        _exb_derivative!(plan.dg_x[d], phi.data, plan.ghat, plan.plans_g, plan.k, d)
        plan.dg_x[d] .*= inv_b0
    end

    _exb_derivative!(plan.df_buf1, f.data, plan.fhat, plan.plans_f, plan.k, 1)
    _exb_derivative!(plan.df_buf2, f.data, plan.fhat, plan.plans_f, plan.k, 2)
    return nothing
end

# ∂f/∂t = {f, φ/B_0}, written into `df`.
function exb_bracket!(
    df::DistributionGrid{Float64,NX,NV,NXNV,Cart},
    f::DistributionGrid{Float64,NX,NV,NXNV,Cart},
    phi::ScalarField,
    grid::CartGrid,
    plan::ExBBracketPlan,
) where {NX,NV,NXNV}
    _exb_setup!(f, phi, grid, plan)
    @. df.data = plan.df_buf1 * plan.dg[2] - plan.dg[1] * plan.df_buf2
    return df
end

function exb_bracket!(
    df::DistributionGrid{Float64,NX,NV,NXNV,Cart},
    f::DistributionGrid{Float64,NX,NV,NXNV,Cart},
    phi::ScalarField,
    grid::CartGrid,
) where {NX,NV,NXNV}
    return exb_bracket!(df, f, phi, grid, _get_exb_plan(f, grid))
end

function exb_bracket(
    f::DistributionGrid{Float64,NX,NV,NXNV,Cart},
    phi::ScalarField,
    grid::CartGrid,
) where {NX,NV,NXNV}
    return exb_bracket!(_similar_distribution(f), f, phi, grid)
end

# One explicit Euler stage f_out = f_in + dt {f_in, φ/B_0}. Safe with f_out === f_in.
function exb_euler!(
    f_out::DistributionGrid{Float64,NX,NV,NXNV,Cart},
    f_in::DistributionGrid{Float64,NX,NV,NXNV,Cart},
    phi::ScalarField,
    grid::CartGrid,
    dt::Real,
    plan::ExBBracketPlan,
) where {NX,NV,NXNV}
    _exb_setup!(f_in, phi, grid, plan)
    @. f_out.data = f_in.data + dt * (plan.df_buf1 * plan.dg[2] - plan.dg[1] * plan.df_buf2)
    return f_out
end

function exb_euler!(
    f_out::DistributionGrid{Float64,NX,NV,NXNV,Cart},
    f_in::DistributionGrid{Float64,NX,NV,NXNV,Cart},
    phi::ScalarField,
    grid::CartGrid,
    dt::Real,
) where {NX,NV,NXNV}
    return exb_euler!(f_out, f_in, phi, grid, dt, _get_exb_plan(f_in, grid))
end

# --- 3/2-padded bracket ----------------------------------------------------------------------------------
# {f, g} with all retained modes of f and g and no aliasing: the spectral derivatives (Nyquist wavenumber zero) are
# zero-padded to M_d = ⌈3N_d/2⌉ along x1, x2, the products formed there, and the result truncated back to the modes
# |k_d| < N_d/2 (Nyquist of the result zero). Exact for band-limited f, g (the product of two N-mode fields has at most
# 2N − 1 modes, which M_d = 3N_d/2 holds without folding back onto the kept ones).

# Index blocks of the kept modes along an axis of N points (k = 0 … p−1 and −q … −1, Nyquist left out) and their
# places on an axis of M ≥ N points.
function _pad_blocks(N, M)
    p = isodd(N) ? (N + 1) ÷ 2 : N ÷ 2
    q = isodd(N) ? (N - 1) ÷ 2 : N ÷ 2 - 1
    return ((1:p, 1:p), ((N-q+1):N, (M-q+1):M))
end

function _pad12(â, M1, M2)
    N1, N2 = size(â, 1), size(â, 2)
    rest = ntuple(_ -> Colon(), ndims(â) - 2)
    Z = fill!(similar(â, (M1, M2, size(â)[3:end]...)), 0)
    for (s1, d1) in _pad_blocks(N1, M1), (s2, d2) in _pad_blocks(N2, M2)
        (isempty(s1) || isempty(s2)) && continue
        @views Z[d1, d2, rest...] .= â[s1, s2, rest...]
    end
    return Z
end

function _trunc12(Ẑ, N1, N2)
    M1, M2 = size(Ẑ, 1), size(Ẑ, 2)
    rest = ntuple(_ -> Colon(), ndims(Ẑ) - 2)
    a = fill!(similar(Ẑ, (N1, N2, size(Ẑ)[3:end]...)), 0)
    for (s1, d1) in _pad_blocks(N1, M1), (s2, d2) in _pad_blocks(N2, M2)
        (isempty(s1) || isempty(s2)) && continue
        @views a[s1, s2, rest...] .= Ẑ[d1, d2, rest...]
    end
    return a
end

"""
    exb_bracket_padded!(df, f, g, k1, k2)

df = {f, g} = ∂1f ∂2g − ∂1g ∂2f on the arrays `f` (x1, x2 leading) and `g` (x-shaped, broadcast against f), with the
wavenumbers `k1`, `k2` (Nyquist zero) of the first two axes, evaluated with 3/2 padding (no aliasing, all modes kept).
"""
function exb_bracket_padded!(df::AbstractArray, f::AbstractArray, g::AbstractArray, k1, k2)
    N1, N2 = size(f, 1), size(f, 2)
    M1, M2 = _pad_length(N1), _pad_length(N2)
    sc = (M1 * M2) / (N1 * N2)
    K1, K2 = reshape(k1, :, 1), reshape(k2, 1, :)
    fh, gh = fft(complex(f), 1:2), fft(complex(g), 1:2)
    up(â) = real(ifft(_pad12(â, M1, M2), 1:2)) .* sc
    h = up(im .* K1 .* fh) .* up(im .* K2 .* gh)
    h .-= up(im .* K1 .* gh) .* up(im .* K2 .* fh)
    df .= real(ifft(_trunc12(fft(complex(h), 1:2), N1, N2) ./ sc, 1:2))
    return df
end

# Buffers and in-place FFT plans of the padded bracket for one distribution array (cached per array, as the ExB plan):
# fh the spectrum of f (N1, N2, rest), d1/d2 the padded derivatives (M1, M2, rest).
struct PaddedBracketPlan{C,P,K}
    fh::C
    d1::C
    d2::C
    pf::P        # (forward, inverse) over x1, x2 of fh
    pd::P        # same for d1 (d2 has the same shape and uses the same plans)
    k::K         # (k1, k2) reshaped for broadcasting
    M::Tuple{Int,Int}
end

# Padded length for N modes: at least 3N/2 (no aliasing of the quadratic product), rounded up to an even 2^a 3^b 5^c, where
# FFTs are fast: on the MI300A (rocFFT) the case's walled (225, 114) padded grid took 15–18 ms per transform, (240, 120)
# 3–6 ms. Any M ≥ 3N/2 gives the same bracket to round-off.
function _pad_length(N)
    M = cld(3N, 2)
    while !(iseven(M) && _smooth235(M))
        M += 1
    end
    return M
end
_smooth235(n) = (for p in (2, 3, 5)
    while n % p == 0
        n ÷= p
    end
end; n == 1)

const _pad_plan_lock = ReentrantLock()

# Buffers and plans of the padded bracket for an array of shape `s` (a batch of f) on the backend of `fdata`.
function _pad_plan_block(fdata, s, grid)
    N1, N2 = s[1], s[2]
    M = (_pad_length(N1), _pad_length(N2))
    fh = similar(fdata, ComplexF64, s)
    d1 = similar(fdata, ComplexF64, (M..., s[3:end]...))
    d2 = similar(d1)
    k1, k2 = spectral_wavenumbers(fdata, grid, 1), spectral_wavenumbers(fdata, grid, 2)
    return PaddedBracketPlan(
        fh,
        d1,
        d2,
        (plan_fft!(fh, 1:2), plan_ifft!(fh, 1:2)),
        (plan_fft!(d1, 1:2), plan_ifft!(d1, 1:2)),
        (reshape(k1, :, 1), reshape(k2, 1, :)),
        M,
    )
end

# The padded bracket of f in batches of `nb` along its last axis: one block plan per batch length (the last batch can be
# shorter), built on first use. `k`, `M` as the block plans (for the padded gradient of g).
struct PaddedBracketBatches{K,F,G}
    nb::Int
    plans::Dict{Int,Any}
    k::K
    M::Tuple{Int,Int}
    fdata::F
    grid::G
end

# The padded bracket of f in `batches` batches along its last (velocity) axis: the spectrum and padded-derivative buffers
# of one batch (about 12 copies of f in all otherwise: 10 GiB for the case's electrons at N_z = 16). The bracket is
# pointwise in the batched axis, so the result is the same to round-off. `batches = 1`: all of f at once. The plan lives
# in the advection plan of `f` (released with it by `release_advection_buffers!`).
function _get_pad_plan(f::DistributionGrid, grid::CartGrid, batches::Int)
    fdata = f.data
    _buffer!(_get_plan(f, grid), (:padbracket, batches)) do
        n = size(fdata, ndims(fdata))
        nbat = ndims(fdata) > length(grid.xaxes) ? min(batches, n) : 1
        nbat <= 1 && return _pad_plan_block(fdata, size(fdata), grid)
        nb = cld(n, nbat)
        P = _pad_plan_block(fdata, (size(fdata)[1:(end-1)]..., nb), grid)
        PaddedBracketBatches(nb, Dict{Int,Any}(nb => P), P.k, P.M, fdata, grid)
    end
end

_pad_block_plan!(B::PaddedBracketBatches, len) = lock(_pad_plan_lock) do
    get!(
        () -> _pad_plan_block(B.fdata, (size(B.fdata)[1:(end-1)]..., len), B.grid),
        B.plans,
        len,
    )
end

_last_view(a, r) = view(a, ntuple(_ -> Colon(), ndims(a) - 1)..., r)

function _exb_bracket_padded!(df, f, g1, g2, B::PaddedBracketBatches)
    n = size(f, ndims(f))
    for a = 1:B.nb:n
        r = a:min(a+B.nb-1, n)
        _exb_bracket_padded!(
            _last_view(df, r),
            _last_view(f, r),
            g1,
            g2,
            _pad_block_plan!(B, length(r)),
        )
    end
    return df
end

# RK4 stage buffers (f0, k, acc) of exb_rk4! with dealias = :pad, kept in the advection plan of f (three copies of f per push
# otherwise allocated anew).
_rk4_buffers(f, grid) = _buffer!(_get_plan(f, grid), :rk4) do
    (similar(f.data), _similar_distribution(f), similar(f.data))
end

# z .= pad(â) without allocating (z zeroed first).
function _pad12!(Z, â)
    N1, N2 = size(â, 1), size(â, 2)
    M1, M2 = size(Z, 1), size(Z, 2)
    rest = ntuple(_ -> Colon(), ndims(â) - 2)
    fill!(Z, 0)
    for (s1, d1) in _pad_blocks(N1, M1), (s2, d2) in _pad_blocks(N2, M2)
        (isempty(s1) || isempty(s2)) && continue
        @views Z[d1, d2, rest...] .= â[s1, s2, rest...]
    end
    return Z
end

function _trunc12!(a, Ẑ)
    N1, N2 = size(a, 1), size(a, 2)
    M1, M2 = size(Ẑ, 1), size(Ẑ, 2)
    rest = ntuple(_ -> Colon(), ndims(Ẑ) - 2)
    fill!(a, 0)
    for (s1, d1) in _pad_blocks(N1, M1), (s2, d2) in _pad_blocks(N2, M2)
        (isempty(s1) || isempty(s2)) && continue
        @views a[s1, s2, rest...] .= Ẑ[d1, d2, rest...]
    end
    return a
end

# The padded derivatives (∂1 g, ∂2 g) of the x-shaped g, real, on the padded grid (once per push: φ is frozen).
function _padded_gradient(g, k1, k2, M)
    N1, N2 = size(g, 1), size(g, 2)
    sc = (M[1] * M[2]) / (N1 * N2)
    gh = fft(complex(g), 1:2)
    up(â) = real(ifft(_pad12(â, M...), 1:2)) .* sc
    return up(im .* reshape(k1, :, 1) .* gh), up(im .* reshape(k2, 1, :) .* gh)
end

# df = {f, g} with the plan's buffers and the precomputed padded gradient (g1, g2) of g; as exb_bracket_padded!.
function _exb_bracket_padded!(df, f, g1, g2, P::PaddedBracketPlan)
    N1, N2 = size(f, 1), size(f, 2)
    sc = (P.M[1] * P.M[2]) / (N1 * N2)
    K1, K2 = P.k
    P.fh .= f
    P.pf[1] * P.fh
    _pad12!(P.d1, P.fh)
    P.d1 .*= im .* K1_pad(K1, P, N1)
    _pad12!(P.d2, P.fh)
    P.d2 .*= im .* K2_pad(K2, P, N2)
    P.pd[2] * P.d1
    P.pd[2] * P.d2
    @. P.d1 = complex(sc * (real(P.d1) * g2 - g1 * real(P.d2)))
    P.pd[1] * P.d1
    _trunc12!(P.fh, P.d1)
    P.fh ./= sc
    P.pf[2] * P.fh
    df .= real.(P.fh)
    return df
end

# Wavenumbers of the kept modes placed on the padded axes (0 elsewhere), for multiplying padded spectra.
K1_pad(K1, P, N1) = _pad_k(vec(K1), N1, P.M[1], 1)
K2_pad(K2, P, N2) = _pad_k(vec(K2), N2, P.M[2], 2)
function _pad_k(k, N, M, d)
    kp = fill!(similar(k, M), 0)
    for (s, t) in _pad_blocks(N, M)
        isempty(s) || (@views kp[t] .= k[s])
    end
    return d == 1 ? reshape(kp, :, 1) : reshape(kp, 1, :)
end

_exb_mode(d::Bool) =
    d ?
    throw(ArgumentError("dealias must be false or :pad (the 2/3 truncation was dropped)")) :
    :none
_exb_mode(d::Symbol) = (
    d in (:none, :pad) ||
        throw(ArgumentError("dealias must be false, :none or :pad, got :$d"));
    d
)

# Classical RK4 over dt for ∂f/∂t = {f, φ/B_0} with φ frozen; overwrites f. `dealias`:
#   :none (false)     the collocation bracket;
#   :pad              the 3/2-padded bracket (exb_bracket_padded!): no aliasing, all modes of f and φ kept, evaluated in
#                     `batches` batches along the last velocity axis (see `_get_pad_plan`).
function exb_rk4!(
    f::DistributionGrid{Float64,NX,NV,NXNV,Cart},
    phi::ScalarField,
    grid::CartGrid,
    dt::Real;
    dealias::Union{Bool,Symbol} = false,
    batches::Int = 8,
) where {NX,NV,NXNV}
    mode = _exb_mode(dealias)
    f0, k, acc =
        mode === :pad ? _rk4_buffers(f, grid) :
        (similar(f.data), _similar_distribution(f), similar(f.data))
    f0 .= f.data
    if mode === :pad
        NX >= 2 || throw(
            ArgumentError(
                "the ExB bracket requires at least two spatial dimensions, got $NX",
            ),
        )
        grid.Bdir == 3 || throw(
            ArgumentError(
                "the ExB bracket assumes B along x3, got grid.Bdir = $(grid.Bdir)",
            ),
        )
        grid.b0 == 0.0 && error("ExB bracket requires nonzero b0")
        P = _get_pad_plan(f, grid, batches)
        g1, g2 = _padded_gradient(phi.data ./ grid.b0, vec(P.k[1]), vec(P.k[2]), P.M)
        rhs! = (k, f) -> _exb_bracket_padded!(k.data, f.data, g1, g2, P)
    else
        plan = _get_exb_plan(f, grid)
        rhs! = (k, f) -> exb_bracket!(k, f, phi, grid, plan)
    end
    rhs!(k, f)
    acc .= f0 .+ dt / 6 .* k.data
    for (c, w) in ((0.5, 1 / 3), (0.5, 1 / 3), (1.0, 1 / 6))
        f.data .= f0 .+ c * dt .* k.data
        rhs!(k, f)
        acc .+= w * dt .* k.data
    end
    f.data .= acc
    return f
end

# Species forwarding overloads
ExBBracketPlan(sp::DistSpecies, grid::CartGrid) = ExBBracketPlan(sp.dist, grid)
_get_exb_plan(sp::DistSpecies, grid::CartGrid) = _get_exb_plan(sp.dist, grid)
exb_bracket(sp::DistSpecies, phi::ScalarField, grid::CartGrid) =
    exb_bracket(sp.dist, phi, grid)
exb_bracket!(
    df::DistributionGrid,
    sp::DistSpecies,
    phi::ScalarField,
    grid::CartGrid,
    plan::ExBBracketPlan,
) = exb_bracket!(df, sp.dist, phi, grid, plan)
exb_bracket!(df::DistributionGrid, sp::DistSpecies, phi::ScalarField, grid::CartGrid) =
    exb_bracket!(df, sp.dist, phi, grid)
exb_bracket!(
    df::DistSpecies,
    f_in::DistSpecies,
    phi::ScalarField,
    grid::CartGrid,
    plan::ExBBracketPlan,
) = exb_bracket!(df.dist, f_in.dist, phi, grid, plan)
exb_bracket!(df::DistSpecies, f_in::DistSpecies, phi::ScalarField, grid::CartGrid) =
    exb_bracket!(df.dist, f_in.dist, phi, grid)
exb_euler!(
    f_out::DistributionGrid,
    sp::DistSpecies,
    phi::ScalarField,
    grid::CartGrid,
    dt::Real,
    plan::ExBBracketPlan,
) = exb_euler!(f_out, sp.dist, phi, grid, dt, plan)
exb_euler!(
    f_out::DistributionGrid,
    sp::DistSpecies,
    phi::ScalarField,
    grid::CartGrid,
    dt::Real,
) = exb_euler!(f_out, sp.dist, phi, grid, dt)
exb_euler!(
    f_out::DistSpecies,
    f_in::DistSpecies,
    phi::ScalarField,
    grid::CartGrid,
    dt::Real,
    plan::ExBBracketPlan,
) = exb_euler!(f_out.dist, f_in.dist, phi, grid, dt, plan)
exb_euler!(
    f_out::DistSpecies,
    f_in::DistSpecies,
    phi::ScalarField,
    grid::CartGrid,
    dt::Real,
) = exb_euler!(f_out.dist, f_in.dist, phi, grid, dt)
exb_rk4!(sp::DistSpecies, phi::ScalarField, grid::CartGrid, dt::Real; kw...) =
    (exb_rk4!(sp.dist, phi, grid, dt; kw...); sp)
