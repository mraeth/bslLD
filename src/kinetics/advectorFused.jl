# Fused free streaming of a kinetic species along all x axes (Fourier, periodic x).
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

# FFTW plans of the slices are made with UNALIGNED: the slices (views along the last axis) start at arbitrary offsets.
_fft_kw(::Array) = (flags = FFTW.ESTIMATE | FFTW.UNALIGNED,)
_fft_kw(_) = (;)

# Real-to-complex buffer and plans over the x axes for one slice; the spectrum of the density.
function _fused_buffers(plan::AdvectionPlan, f::DistributionGrid{DT,NX}) where {DT,NX}
    return _buffer!(plan, :fused) do
        sz = size(f.data)
        buf = similar(f.data, Complex{DT}, (sz[1] ÷ 2 + 1, sz[2:(end-1)]...))
        s1 = _last_view(f.data, 1)
        fwd = plan_rfft(s1, 1:NX; _fft_kw(s1)...)
        inv = plan_brfft(buf, sz[1], 1:NX; _fft_kw(s1)...)
        nhat = similar(f.data, Complex{DT}, size(buf)[1:NX])
        (; buf, fwd, inv, nhat, dinv = plan_brfft(nhat, sz[1], 1:NX))
    end
end

# Phase tables of one shift, one per x axis, shaped to broadcast against (k_1, …, k_NX, v): `_phase_table` of the sweep on
# the wavenumbers of the real-to-complex transform, its real part at the Nyquist index (the real factor of the sweep).
function _fused_tables(sp, grid, simTime, plan, n1, vdirs)
    NX = length(grid.xaxes)
    return ntuple(NX) do d
        T = _phase_table(_x_context(sp, grid, simTime, d, plan, vdirs))
        N = size(T, 1)
        iseven(N) && (q = view(T, (N÷2+1):(N÷2+1), :); q .= real.(q))
        d == 1 && (T = T[1:n1, :])
        reshape(T, ntuple(i -> i == d ? size(T, 1) : 1, NX)..., :)
    end
end

"""
    _fused_advect_x!(sp, grid, shifts; vdirs) -> density or nothing

Free streaming of `sp` (periodic x) by one or two `shifts` (`SimulationTime`s, see
[`substep`](@ref)) with one forward and one inverse real-to-complex FFT over the x axes. With two shifts, returns the density
between them (an x array, as `compute_density`), reduced from the same transform.
"""
function _fused_advect_x!(
    sp::DistSpecies,
    grid::CartGrid,
    shifts;
    vdirs = _default_vdirs(grid),
)
    f = sp.dist.data
    NX, ns = length(grid.xaxes), size(f)[end]
    plan = _get_plan(sp.dist, grid)
    fb = _fused_buffers(plan, sp.dist)
    b = reshape(fb.buf, size(fb.nhat)..., :)              # (k_1, …, k_NX, v nodes of the slice)
    nv = size(b)[end]
    T = map(t -> _fused_tables(sp, grid, t, plan, size(b, 1), vdirs), Tuple(shifts))
    scale = inv(eltype(f)(prod(size(f)[1:NX])))
    fill!(fb.nhat, 0)
    for i = 1:ns
        slice = _last_view(f, i)
        mul!(fb.buf, fb.fwd, slice)
        for (m, tables) in enumerate(T)
            b .*= .*(map(t -> _last_view(t, ((i-1)*nv+1):(i*nv)), tables)...)
            m < length(T) && (fb.nhat .+= dropdims(sum(b; dims = NX + 1); dims = NX + 1))
        end
        mul!(slice, fb.inv, fb.buf)
        slice .*= scale
    end
    length(T) == 1 && return nothing
    return (fb.dinv * fb.nhat) .* (scale * _dv(sp.dist, grid))
end
