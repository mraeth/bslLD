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
# With point-mirror walls along x1 (`boundary = PointMirror()`, boundaries.jl) f and φ are extended to the doubled box, both even
# and with the velocity axes kept (a drift-kinetic f(x, v∥)), and the bracket is restricted to the stored nodes. The
# extension is done in the FFT buffers, so f and the RK4 stages stay on the half box.
#
# Time integration is left to the caller; `exb_euler!` provides a single fused explicit
# stage from which multi-stage schemes can be built.

struct ExBBracketPlan{CF,CX,DG,PF,PX,K,B}
    fhat::CF     # complex buffer, phase-space sized; holds ∂f/∂x1 + i ∂f/∂x2 after `_exb_setup!`
    ghat::CX     # complex buffer, x-shaped; holds ∂g/∂x1 + i ∂g/∂x2 after `_exb_setup!`
    dg::DG       # ghat reshaped to full phase-space rank for broadcasting
    plans_f::PF  # in-place (forward, inverse) FFT over x1, x2 of fhat
    plans_g::PX  # same for ghat
    K::K         # i k1 − k2 (`_gradient_multiplier`), Nyquist zeroed
    boundary::B  # of x1
end

# Both derivatives of a real field a come from one complex transform: ∂a/∂x1 + i ∂a/∂x2 = ifft((i k1 − k2) â).
_gradient_multiplier(k1, k2) = im .* reshape(k1, :, 1) .- reshape(k2, 1, :)

function ExBBracketPlan(
    f::DistributionGrid{Float64,NX,NV,NXNV,Cart},
    grid::CartGrid,
    boundary = Periodic(),
) where {NX,NV,NXNV}
    _check_exb_grid(NX, grid)
    _check_x1_grid(grid, boundary)
    fhat = similar(f.data, ComplexF64, _x1_dims(f.data, boundary))
    xshape = size(fhat)[1:NX]
    ghat = similar(f.data, ComplexF64, xshape)
    plans(a) = (plan_fft!(a, 1:2), plan_ifft!(a, 1:2))
    return ExBBracketPlan(
        fhat,
        ghat,
        reshape(ghat, ntuple(i -> i <= NX ? xshape[i] : 1, Val(NXNV))),
        plans(fhat),
        plans(ghat),
        _gradient_multiplier((spectral_wavenumbers(fhat, grid, d) for d = 1:2)...),
        boundary,
    )
end

# buf = ∂a/∂x1 + i ∂a/∂x2 for a real field a, with the FFT plans of `buf` over x1, x2.
function _exb_gradient!(buf, a, (P, iP), K, boundary)
    _extend!(buf, a, boundary)
    P * buf
    buf .*= K
    iP * buf
    return buf
end

# The plan is kept in the advection plan of f, and freed with it by `release_advection_buffers!`.
_get_exb_plan(f::DistributionGrid, grid::CartGrid, boundary = Periodic()) =
    _buffer!(() -> ExBBracketPlan(f, grid, boundary), _get_plan(f, grid), (:exb, boundary))

function _similar_distribution(
    f::DistributionGrid{DT,NX,NV,NXNV,ID},
) where {DT,NX,NV,NXNV,ID}
    new_raw = similar(f.data)
    new_sf = ScalarField(new_raw)
    return DistributionGridImpl{NX,NV,ID,typeof(new_sf)}(new_sf)
end

# Fill plan.dg with the gradient of φ/B_0 and plan.fhat with that of f, both as ∂1 + i ∂2. All reads of
# `f` happen here, so callers may safely write their output over `f` afterwards.
function _exb_setup!(
    f::DistributionGrid{Float64,NX,NV,NXNV,Cart},
    phi::ScalarField,
    grid::CartGrid,
    plan::ExBBracketPlan,
) where {NX,NV,NXNV}
    _check_exb_grid(NX, grid)
    xshape = Tuple(length.(grid.xaxes))
    size(phi.data) == xshape || throw(
        ArgumentError(
            "potential of size $(size(phi.data)) does not match the spatial grid $xshape",
        ),
    )
    _exb_gradient!(plan.ghat, phi.data, plan.plans_g, plan.K, plan.boundary)
    plan.ghat .*= inv(grid.b0)
    _exb_gradient!(plan.fhat, f.data, plan.plans_f, plan.K, plan.boundary)
    return nothing
end

# ∂1f ∂2g − ∂1g ∂2f from the gradients F = ∂1f + i ∂2f and G = ∂1g + i ∂2g.
@inline _bracket(F, G) = real(F) * imag(G) - real(G) * imag(F)

# The gradients of f and φ on the stored nodes, after `_exb_setup!`.
_exb_gradients(plan) = (_half(plan.fhat, plan.boundary), _half(plan.dg, plan.boundary))

# ∂f/∂t = {f, φ/B_0}, written into `df`.
function exb_bracket!(
    df::DistributionGrid{Float64,NX,NV,NXNV,Cart},
    f::DistributionGrid{Float64,NX,NV,NXNV,Cart},
    phi::ScalarField,
    grid::CartGrid,
    plan::ExBBracketPlan,
) where {NX,NV,NXNV}
    _exb_setup!(f, phi, grid, plan)
    df.data .= _bracket.(_exb_gradients(plan)...)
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
    f_out.data .= f_in.data .+ dt .* _bracket.(_exb_gradients(plan)...)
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
# zero-padded to M_d ≥ 3N_d/2 along x1, x2, the products formed there, and the result truncated back to the modes
# |k_d| < N_d/2 (Nyquist of the result zero). Exact for band-limited f, g (the product of two N-mode fields has at most
# 2N − 1 modes, which M_d ≥ 3N_d/2 holds without folding back onto the kept ones).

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
_pad_length(N) = 2nextprod((2, 3, 5), cld(3N, 4))

# Buffers and in-place FFT plans of the padded bracket for a block of f (x1, x2, rest).
struct PaddedBracketPlan{C,PF,PD,K,B}
    fh::C        # spectrum of f
    d::C         # padded gradient ∂1f + i ∂2f, then the padded product (M1, M2, rest)
    pf::PF       # (forward, inverse) over x1, x2 of fh
    pd::PD       # same for d
    K::K         # i k1 − k2 on the padded axes (their extra modes are zero, so no Nyquist treatment is needed)
    boundary::B  # of x1; with point-mirror walls all buffers are on the doubled box
end

# `size_block`: the size of a block of f as stored.
function _pad_plan_block(fdata, size_block, grid, boundary = Periodic())
    s = (_x1_nodes(size_block[1], boundary), Base.tail(size_block)...)
    M = _pad_length.(s[1:2])
    fh = similar(fdata, ComplexF64, s)
    d = similar(fdata, ComplexF64, (M..., s[3:end]...))
    # collect: a lazy range would be copied to a GPU element by element, which is an error there
    k(i) = copyto!(
        similar(fdata, Float64, M[i]),
        collect(2π / (s[i] * grid.delta[i]) .* fftfreq(M[i], M[i])),
    )
    plans(a) = (plan_fft!(a, 1:2), plan_ifft!(a, 1:2))
    K = _gradient_multiplier(k(1), k(2))
    return PaddedBracketPlan(fh, d, plans(fh), plans(d), K, boundary)
end

# The block plan for `nb` slices along the last (velocity) axis of f, kept in the advection plan of f (and freed
# with it by `release_advection_buffers!`).
_get_pad_plan(f::DistributionGrid, grid::CartGrid, nb::Int, boundary = Periodic()) =
    _buffer!(_get_plan(f, grid), (:padbracket, nb, boundary)) do
        _pad_plan_block(f.data, (size(f.data)[1:(end-1)]..., nb), grid, boundary)
    end

_last_view(a, r) = view(a, ntuple(_ -> Colon(), ndims(a) - 1)..., r)

# Ratio of padded to plain points in x1, x2: the scale between the spectra of the two grids.
_pad_scale(P::PaddedBracketPlan) = length(P.d) / length(P.fh)

# Padded gradient ∂1g + i ∂2g of the x-shaped real g (once per push: φ is frozen).
function _padded_gradient(g, P::PaddedBracketPlan)
    ĝ = fft(complex(_extended(g, P.boundary)), 1:2)
    G = _copy_kept!(similar(ĝ, (size(P.d)[1:2]..., size(ĝ)[3:end]...)), ĝ)
    return ifft(P.K .* G, 1:2) .* _pad_scale(P)
end

# df = {f, g} with G the padded gradient of g, in blocks of the plan's length along the last axis of f: the bracket is
# pointwise along a velocity axis. The last block overlaps the previous one and recomputes some slices.
function _exb_bracket_padded!(df, f, G, P::PaddedBracketPlan)
    n, nb = size(f)[end], size(P.fh)[end]
    for a = 1:nb:n
        w = min(a, n - nb + 1)
        r = w:(w+nb-1)
        _extend!(P.fh, _last_view(f, r), P.boundary)
        P.pf[1] * P.fh
        _copy_kept!(P.d, P.fh)
        P.d .*= P.K
        P.pd[2] * P.d
        P.d .= _bracket.(P.d, G)              # the scales of padding ∂f and of truncating the product cancel
        P.pd[1] * P.d
        _copy_kept!(P.fh, P.d)
        P.pf[2] * P.fh
        _last_view(df, r) .= real.(_half(P.fh, P.boundary))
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
    Padded(; chunks = 8)

3/2-padded E×B bracket without aliasing, all modes of f and φ kept. It runs on at most `chunks` chunks along the last
velocity axis, with the buffers of one chunk (about 6.5 copies of f at `chunks = 1`); the result is the same to round-off.
"""
struct Padded
    chunks::Int
    Padded(chunks::Integer) = new(_check_chunks(Padded, chunks))
end
Padded(; chunks::Integer = 8) = Padded(chunks)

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

_exb_rhs(::Collocation, f, phi, grid, boundary) =
    (plan = _get_exb_plan(f, grid, boundary); (k, f) -> exb_bracket!(k, f, phi, grid, plan))

function _exb_rhs(
    d::Padded,
    f::DistributionGrid{Float64,NX},
    phi,
    grid,
    boundary,
) where {NX}
    _check_exb_grid(NX, grid)
    _check_x1_grid(grid, boundary)
    P = _get_pad_plan(f, grid, cld(size(f.data)[end], d.chunks), boundary)
    G = _padded_gradient(phi.data ./ grid.b0, P)
    return (k, f) -> _exb_bracket_padded!(k.data, f.data, G, P)
end

# RK4 stage buffers (f0, k, acc), kept in the advection plan of f (three copies of f per push otherwise allocated anew).
_rk4_buffers(f, grid) = _buffer!(_get_plan(f, grid), :rk4) do
    (similar(f.data), _similar_distribution(f), similar(f.data))
end

"""
    exb_rk4!(f, phi, grid, dt; dealias = Padded(), boundary = Periodic())
    exb_rk4!(sp, phi, grid, dt; dealias = Padded())

Classical RK4 over `dt` for ∂f/∂t = {f, φ/B_0} with φ frozen; overwrites `f`. `dealias` selects the bracket:
[`Padded`](@ref) (default) or [`Collocation`](@ref). `boundary` of x1: `Periodic()` or, for a drift-kinetic f,
[`PointMirror()`](@ref PointMirror); a species brings its own.
"""
function exb_rk4!(
    f::DistributionGrid{Float64,NX,NV,NXNV,Cart},
    phi::ScalarField,
    grid::CartGrid,
    dt::Real;
    dealias::Union{Collocation,Padded} = Padded(),
    boundary::Union{Periodic,PointMirror} = Periodic(),
) where {NX,NV,NXNV}
    f0, k, acc = _rk4_buffers(f, grid)
    rhs! = _exb_rhs(dealias, f, phi, grid, boundary)
    f0 .= _fold_walls!(f.data, boundary)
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

# Species forwarding overloads, with the x1 boundary of the species. The bracket keeps the velocity axes under the image, so
# walls need a drift-kinetic species (FullDK).
function _exb_boundary(sp::DistSpecies)
    all(b -> b isa Periodic, sp.boundary) ||
        throw(ArgumentError("the E×B bracket of a kinetic species needs periodic x axes"))
    return Periodic()
end
ExBBracketPlan(sp::DistSpecies, grid::CartGrid) =
    ExBBracketPlan(sp.dist, grid, _exb_boundary(sp))
_get_exb_plan(sp::DistSpecies, grid::CartGrid) =
    _get_exb_plan(sp.dist, grid, _exb_boundary(sp))
exb_bracket(sp::DistSpecies, phi::ScalarField, grid::CartGrid) =
    exb_bracket!(_similar_distribution(sp.dist), sp, phi, grid)
exb_bracket!(
    df::DistributionGrid,
    sp::DistSpecies,
    phi::ScalarField,
    grid::CartGrid,
    plan::ExBBracketPlan,
) = exb_bracket!(df, sp.dist, phi, grid, plan)
exb_bracket!(df::DistributionGrid, sp::DistSpecies, phi::ScalarField, grid::CartGrid) =
    exb_bracket!(df, sp.dist, phi, grid, _get_exb_plan(sp, grid))
exb_bracket!(
    df::DistSpecies,
    f_in::DistSpecies,
    phi::ScalarField,
    grid::CartGrid,
    plan::ExBBracketPlan,
) = exb_bracket!(df.dist, f_in.dist, phi, grid, plan)
exb_bracket!(df::DistSpecies, f_in::DistSpecies, phi::ScalarField, grid::CartGrid) =
    exb_bracket!(df.dist, f_in, phi, grid)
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
) = exb_euler!(f_out, sp.dist, phi, grid, dt, _get_exb_plan(sp, grid))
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
) = exb_euler!(f_out.dist, f_in, phi, grid, dt)
exb_rk4!(sp::DistSpecies, phi::ScalarField, grid::CartGrid, dt::Real; kw...) =
    (exb_rk4!(sp.dist, phi, grid, dt; boundary = _exb_boundary(sp), kw...); sp)
