# Fused free streaming of a kinetic species along all x axes (Fourier; periodic x, or point-mirror walls along x1).
#
# The free streaming X(τ) shifts f along every x axis d by a displacement s_d(v) linear in v. The
# per-axis sweeps (`advectX!` with a direction) do one complex 1D FFT pair per x axis. Here all x axes go through one batched real-to-complex
# FFT over the leading NX dimensions (the other v axes are the batch), one multiply by Π_d exp(−i k_d s_d(v)), and one
# inverse, slice by slice along the last v axis (each slice is contiguous):
#   - fewer passes over f, no strided inner-axis plans (and no permuted-copy buffer for them);
#   - memory: a complex buffer and cuFFT work area of one slice (1/n_last of f), not of f (a plan over all of f needed a
#     work area the size of the data and ran out of memory at the case size, 450 × 56 × 4 × 33² × 17).
# Several shifts compose into one, with the summed displacement (shifts commute exactly). That merges the X(dt/2) at the end
# of a step with the X(dt/2) at the start of the next (`step_es_charge_form!(…; merge_free = true)`, es_charge_form.jl): one forward and
# one inverse FFT for both, and the density between them (needed by the quasineutrality solve at t^{n+1}) is reduced over v
# from the same forward transform, n̂(k) = Δv Σ_v f̂(k, v) Π_d exp(−i k_d s_d^{(1)}(v)), without writing f at t^{n+1}.
#
# Nyquist modes: the per-axis sweep takes the real part after each axis, which multiplies a Nyquist mode of that axis by
# cos(k s). The fused multiply uses the same real factors on the Nyquist index of each axis (keeping the spectrum
# Hermitian): Π over the composed shifts of cos(k_d s_d), so one shift and a merged pair equal the per-axis sweeps to
# round-off, Nyquist modes included. (The ion f does carry x-Nyquist content after a few steps, and the pointwise kick
# couples it back into the resolved modes, so this matters at the 1e-7 level.) The undo of a shift (negative fraction) is
# exact except on Nyquist modes, which get its cos factor once more.
#
# Point-mirror walls (`PointMirror()` along x1, boundaries.jl): the same on the doubled box, so this push equals the periodic
# one of the point-symmetric f there to round-off, with f stored on the half box. A slice holds the v⊥ nodes
# c = 1 … nv, and −v⊥ is c' = nv + 1 − c. The shift commutes with the point mirror, so the shifted line of c holds that of c'
# on its image half: only the representatives c ≤ ⌈nv/2⌉ are extended and transformed, and c' is read from half node h at the
# doubled node −x_h, −x2 of the line of c. (v⊥ = 0, for nv odd, is its own partner.)

# FFTW plans of the slices are made with UNALIGNED: the slices (views along the last axis) start at arbitrary offsets.
_fft_kw(::Array) = (flags = FFTW.ESTIMATE | FFTW.UNALIGNED,)
_fft_kw(_) = (;)

# Real-to-complex buffer and plans over the x axes for one slice, the spectrum of the density, and the wavenumbers and
# velocity axes of the phase tables. For `PointMirror()` also `line`: the representatives of a slice on the doubled box.
function _fused_buffers(
    plan::AdvectionPlan,
    f::DistributionGrid{DT,NX},
    grid::CartGrid,
    boundary,
) where {DT,NX}
    return _buffer!(plan, (:fused, boundary)) do
        s1, line, k1 = _last_view(f.data, 1), nothing, plan.kx[1]
        if boundary isa PointMirror
            sz = size(f.data)
            n1 = _x1_nodes(sz[1], boundary)
            line = similar(f.data, DT, (n1, sz[2:NX]..., (sz[NX+1] * sz[NX+2] + 1) ÷ 2))
            k1 = similar(f.data, DT, n1)
            copyto!(k1, DT.((2pi / (n1 * grid.delta[1])) .* fftfreq(n1, n1)))
            s1 = line
        end
        n1 = size(s1, 1)
        buf = similar(f.data, Complex{DT}, (n1 ÷ 2 + 1, size(s1)[2:end]...))
        fwd = plan_rfft(s1, 1:NX; _fft_kw(s1)...)
        inv = plan_brfft(buf, n1, 1:NX; _fft_kw(s1)...)
        nhat = similar(f.data, Complex{DT}, size(buf)[1:NX])
        dinv = plan_brfft(nhat, n1, 1:NX)
        axes = (; kx = (k1, Base.tail(plan.kx)...), plan.vaxes)
        (; line, buf, fwd, inv, nhat, dinv, axes)
    end
end

# Phase tables of one shift, one per x axis in `dirs`, shaped to broadcast against (k_1, …, k_NX, v): `_phase_table` of the
# sweep on the wavenumbers of the real-to-complex transform, its real part at the Nyquist index (the real factor of the sweep).
function _fused_tables(sp, grid, simTime, axes, n1, vdirs, dirs)
    NX = length(grid.xaxes)
    return map(Tuple(dirs)) do d
        T = _phase_table(_x_context(sp, grid, simTime, d, axes, vdirs))
        N = size(T, 1)
        iseven(N) && (q = view(T, (N÷2+1):(N÷2+1), :); q .= real.(q))
        d == 1 && (T = T[1:n1, :])
        reshape(T, ntuple(i -> i == d ? size(T, 1) : 1, NX)..., :)
    end
end

# The transforms of one slice of f (nz x3 nodes, nv v⊥ nodes): directly, or through the representatives on the doubled box.
_slice_fft!(fb, slice, ::Periodic, nv) = mul!(fb.buf, fb.fwd, slice)
_slice_fft!(fb, slice, b::PointMirror, nv) =
    mul!(fb.buf, fb.fwd, _extend!(fb.line, slice, b; nc = nv))
_slice_ifft!(slice, fb, ::Periodic, nv) = mul!(slice, fb.inv, fb.buf)
function _slice_ifft!(slice, fb, ::PointMirror, nv)
    mul!(fb.line, fb.inv, fb.buf)
    N1, N2 = size(slice, 1), size(slice, 2)
    h, d = reshape(slice, N1, N2, :, nv),
    reshape(fb.line, size(fb.line, 1), N2, :, size(fb.line)[end])
    _pm_restrict_pairs_kernel!(get_backend(fb.line))(h, d; ndrange = size(h))
    return slice
end

# c ≤ nr from the nodes 1 … N1 of its own line, c > nr from the image half of the line of nv + 1 − c.
@kernel function _pm_restrict_pairs_kernel!(h, @Const(d))
    i, j, k, c = @index(Global, NTuple)
    if c <= size(d, 4)
        @inbounds h[i, j, k, c] = d[i, j, k, c]
    else
        @inbounds h[i, j, k, c] =
            d[mod(1-i, size(d, 1))+1, mod(1-j, size(d, 2))+1, k, size(h, 4)+1-c]
    end
end

# The density from the sum n over the transformed v nodes: with a point mirror n_r + P n_r on the stored nodes, n_r the sum over the
# representatives.
_fused_density(n, ::Periodic) = n
function _fused_density(n, ::PointMirror)
    out = similar(_half(n, PointMirror()))
    n3, o3 =
        reshape(n, size(n, 1), size(n, 2), :), reshape(out, size(out, 1), size(n, 2), :)
    be = get_backend(n)
    _pm_pair_density_kernel!(be)(o3, n3; ndrange = size(o3))
    KernelAbstractions.synchronize(be)
    return out
end
@kernel function _pm_pair_density_kernel!(out, @Const(n))
    i, j, k = @index(Global, NTuple)
    @inbounds out[i, j, k] =
        n[i, j, k] + n[mod(1-i, size(n, 1))+1, mod(1-j, size(n, 2))+1, k]
end

"""
    _fused_advect_x!(sp, grid, shifts; vdirs, dirs = 1:NX) -> density or nothing

Free streaming of `sp` (x1 periodic or with point-mirror walls, the other x axes periodic) by one or two `shifts`
(`SimulationTime`s, see [`substep`](@ref)) with one forward and one inverse real-to-complex FFT over the x axes; along the axes
`dirs` only, if given. With two shifts, returns the density between them (an x array, as `compute_density`), reduced from the
same transform.
"""
function _fused_advect_x!(
    sp::DistSpecies,
    grid::CartGrid,
    shifts;
    vdirs = _default_vdirs(grid),
    dirs = 1:length(grid.xaxes),
)
    boundary = sp.boundary[1]
    boundary isa PointMirror && _check_point_mirror_fourier(grid, vdirs)
    f = sp.dist.data
    NX, ns = length(grid.xaxes), size(f)[end]
    plan = _get_plan(sp.dist, grid)
    fb = _fused_buffers(plan, sp.dist, grid, boundary)
    b = reshape(fb.buf, size(fb.nhat)..., :)              # (k_1, …, k_NX, transformed v nodes of the slice)
    nc, nv = size(b)[end], prod(size(f)[(NX+1):(end-1)])
    T = map(
        t -> _fused_tables(sp, grid, t, fb.axes, size(b, 1), vdirs, dirs),
        Tuple(shifts),
    )
    N1 = _x1_nodes(size(f, 1), boundary)
    scale = inv(eltype(f)(N1 * prod(size(f)[2:NX])))
    fill!(fb.nhat, 0)
    for i = 1:ns
        slice = _last_view(f, i)
        _slice_fft!(fb, slice, boundary, nv)
        for (m, tables) in enumerate(T)
            b .*= .*(map(t -> _last_view(t, ((i-1)*nv+1):((i-1)*nv+nc)), tables)...)
            m < length(T) || continue
            fb.nhat .+= dropdims(sum(b; dims = NX + 1); dims = NX + 1)
            2nc > nv && nc < nv && (fb.nhat .-= _last_view(b, nc) ./ 2)     # v⊥ = 0, its own partner
        end
        _slice_ifft!(slice, fb, boundary, nv)
        slice .*= scale
    end
    length(T) == 1 && return nothing
    return _fused_density(fb.dinv * fb.nhat, boundary) .* (scale * _dv(sp.dist, grid))
end

# The pairs (v⊥, −v⊥) of the point-mirror push lie in one slice: v∥ is the last v axis.
function _check_point_mirror_fourier(grid::CartGrid, vdirs)
    _check_x1_grid(grid, PointMirror())
    length(grid.vaxes) == 3 && vdirs[3] == 3 || throw(
        ArgumentError(
            "PointMirror() with Fourier() needs three velocity axes, the last one along b̂",
        ),
    )
    foreach(d -> _check_symmetric_axis(grid, d), 1:2)
    return nothing
end
