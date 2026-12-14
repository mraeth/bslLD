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
    _check_exb_grid(NX, grid)
    size(phi.data) == size(plan.dg_x[1]) || throw(
        ArgumentError(
            "potential of size $(size(phi.data)) does not match the spatial grid $(size(plan.dg_x[1]))",
        ),
    )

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

# Zero `dst` and copy the kept modes of `src` (x1, x2 leading) into it: padding if `dst` is the larger array in x1, x2,
# truncation if it is the smaller.
function _copy_kept!(dst, src)
    fill!(dst, 0)
    pad = size(dst, 1) >= size(src, 1)
    N1, N2 = size(pad ? src : dst)[1:2]
    M1, M2 = size(pad ? dst : src)[1:2]
    rest = ntuple(_ -> Colon(), ndims(dst) - 2)
    for (s1, d1) in _pad_blocks(N1, M1), (s2, d2) in _pad_blocks(N2, M2)
        (isempty(s1) || isempty(s2)) && continue
        if pad
            @views dst[d1, d2, rest...] .= src[s1, s2, rest...]
        else
            @views dst[s1, s2, rest...] .= src[d1, d2, rest...]
        end
    end
    return dst
end

# Padded length for N modes: at least 3N/2 (no aliasing of the quadratic product), rounded up to an even 2^a 3^b 5^c, where
# FFTs are fast. Any M ≥ 3N/2 gives the same bracket to round-off.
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

# Buffers and in-place FFT plans of the padded bracket for a block of f (x1, x2, rest): fh the spectrum of f, d1/d2 the
# padded derivatives (M1, M2, rest), and the wavenumbers of the kept modes placed on the padded axes (0 elsewhere).
struct PaddedBracketPlan{C,P,K}
    fh::C
    d1::C
    d2::C
    pf::P        # (forward, inverse) over x1, x2 of fh
    pd::P        # same for d1 (d2 has the same shape and uses the same plans)
    k::K         # (k1, k2) of the grid, reshaped for broadcasting
    kp::K        # the same on the padded axes
    M::Tuple{Int,Int}
end

function _pad_k(k, N, M, d)
    kp = fill!(similar(k, M), 0)
    for (s, t) in _pad_blocks(N, M)
        isempty(s) || (@views kp[t] .= k[s])
    end
    return d == 1 ? reshape(kp, :, 1) : reshape(kp, 1, :)
end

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
        (_pad_k(k1, N1, M[1], 1), _pad_k(k2, N2, M[2], 2)),
        M,
    )
end

# The block plan for batches of `nb` slices along the last (velocity) axis of f, kept in the advection plan of f (and freed
# with it by `release_advection_buffers!`). Without a velocity axis the block is all of f.
function _get_pad_plan(f::DistributionGrid, grid::CartGrid, nb::Int)
    fdata = f.data
    _buffer!(_get_plan(f, grid), (:padbracket, nb)) do
        _pad_plan_block(fdata, (size(fdata)[1:(end-1)]..., nb), grid)
    end
end

# Slices per batch: the bracket is pointwise along a velocity axis, so f can be processed in `batches` blocks of this length
# (about 12 copies of f are held at once otherwise). The last block overlaps the previous one and recomputes some slices.
_batch_length(f::DistributionGrid{DT,NX}, batches::Int) where {DT,NX} =
    ndims(f.data) > NX ?
    cld(size(f.data, ndims(f.data)), min(batches, size(f.data, ndims(f.data)))) :
    size(f.data, ndims(f.data))

_last_view(a, r) = view(a, ntuple(_ -> Colon(), ndims(a) - 1)..., r)

# The padded derivatives (∂1 g, ∂2 g) of the x-shaped g, real, on the padded grid (once per push: φ is frozen).
function _padded_gradient(g, k1, k2, M)
    N1, N2 = size(g, 1), size(g, 2)
    sc = (M[1] * M[2]) / (N1 * N2)
    gh = fft(complex(g), 1:2)
    up(â) = real(ifft(_copy_kept!(similar(â, (M..., size(â)[3:end]...)), â), 1:2)) .* sc
    return up(im .* reshape(k1, :, 1) .* gh), up(im .* reshape(k2, 1, :) .* gh)
end

# df = {f, g} on one block, with the plan's buffers and the precomputed padded gradient (g1, g2) of g.
function _exb_bracket_padded!(df, f, g1, g2, P::PaddedBracketPlan)
    N1, N2 = size(f, 1), size(f, 2)
    sc = (P.M[1] * P.M[2]) / (N1 * N2)
    P.fh .= f
    P.pf[1] * P.fh
    _copy_kept!(P.d1, P.fh)
    P.d1 .*= im .* P.kp[1]
    _copy_kept!(P.d2, P.fh)
    P.d2 .*= im .* P.kp[2]
    P.pd[2] * P.d1
    P.pd[2] * P.d2
    @. P.d1 = complex(sc * (real(P.d1) * g2 - g1 * real(P.d2)))
    P.pd[1] * P.d1
    _copy_kept!(P.fh, P.d1)
    P.fh ./= sc
    P.pf[2] * P.fh
    df .= real.(P.fh)
    return df
end

function _exb_bracket_padded!(df, f, g1, g2, P::PaddedBracketPlan, nb::Int)
    n = size(f, ndims(f))
    for a = 1:nb:n
        r = min(a, n-nb+1):(min(a, n-nb+1)+nb-1)       # the last window overlaps the previous one
        _exb_bracket_padded!(_last_view(df, r), _last_view(f, r), g1, g2, P)
    end
    return df
end

# --- RK4 --------------------------------------------------------------------------------------------------------------

"""
    Collocation()

Pseudo-spectral E×B bracket (`exb_bracket!`): the product is formed on the grid, so it aliases.
"""
struct Collocation end

"""
    Padded(; batches = 8)

3/2-padded E×B bracket without aliasing, all modes of f and φ kept. It runs on `batches` blocks along the last velocity
axis, with the buffers of one block (about 12 copies of f at once otherwise); the result is the same to round-off.
"""
struct Padded
    batches::Int
end
Padded(; batches::Int = 8) =
    batches >= 1 ? Padded(batches) :
    throw(ArgumentError("Padded: batches = $batches must be at least 1"))

function _check_exb_grid(NX, grid)
    NX >= 2 || throw(
        ArgumentError("the ExB bracket requires at least two spatial dimensions, got $NX"),
    )
    grid.Bdir == 3 || throw(
        ArgumentError("the ExB bracket assumes B along x3, got grid.Bdir = $(grid.Bdir)"),
    )
    grid.b0 == 0.0 && error("ExB bracket requires nonzero b0")
    return nothing
end

_exb_rhs(::Collocation, f, phi, grid) =
    (plan = _get_exb_plan(f, grid); (k, f) -> exb_bracket!(k, f, phi, grid, plan))

function _exb_rhs(d::Padded, f::DistributionGrid{Float64,NX}, phi, grid) where {NX}
    _check_exb_grid(NX, grid)
    nb = _batch_length(f, d.batches)
    P = _get_pad_plan(f, grid, nb)
    g1, g2 = _padded_gradient(phi.data ./ grid.b0, vec(P.k[1]), vec(P.k[2]), P.M)
    return (k, f) -> _exb_bracket_padded!(k.data, f.data, g1, g2, P, nb)
end

# RK4 stage buffers (f0, k, acc), kept in the advection plan of f (three copies of f per push otherwise allocated anew).
_rk4_buffers(f, grid) = _buffer!(_get_plan(f, grid), :rk4) do
    (similar(f.data), _similar_distribution(f), similar(f.data))
end

"""
    exb_rk4!(f, phi, grid, dt; dealias = Collocation())

Classical RK4 over `dt` for ∂f/∂t = {f, φ/B_0} with φ frozen; overwrites `f`. `dealias` selects the bracket:
[`Collocation`](@ref) (default) or [`Padded`](@ref)`(batches)`.
"""
function exb_rk4!(
    f::DistributionGrid{Float64,NX,NV,NXNV,Cart},
    phi::ScalarField,
    grid::CartGrid,
    dt::Real;
    dealias::Union{Collocation,Padded} = Collocation(),
) where {NX,NV,NXNV}
    f0, k, acc = _rk4_buffers(f, grid)
    f0 .= f.data
    rhs! = _exb_rhs(dealias, f, phi, grid)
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
