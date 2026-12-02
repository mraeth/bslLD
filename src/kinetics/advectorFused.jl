# Fused free streaming of a kinetic species along all x axes (Fourier, periodic x).
#
# The free streaming X(τ) shifts f along every x axis d by a displacement linear in v, s_d(v) = Σ_dv C[d, dv] v_dv
# (C = τ v_th R(B̂, −φ_e), the rotating-frame velocity rotated to the lab frame at the phase of the half step). The
# per-axis sweeps (`advectX!`) do one complex 1D FFT pair per x axis. Here all x axes go through one batched real-to-complex
# FFT over the leading NX dimensions (the other v axes are the batch), one multiply by Π_d exp(−i k_d s_d(v)), and one
# inverse, slice by slice along the last v axis (each slice is contiguous):
#   - fewer passes over f, no strided inner-axis plans (and no permuted-copy buffer for them);
#   - memory: a complex buffer and cuFFT work area of one slice (1/n_last of f), not of f (a plan over all of f needed a
#     work area the size of the data and ran out of memory at the case size, 450 × 56 × 4 × 33² × 17).
# Several shifts compose into one, with the summed displacement (shifts commute exactly). That merges the X(dt/2) at the end
# of a step with the X(dt/2) at the start of the next (`ESChargeForm(merge_free = true)`, es_charge_form.jl): one forward and
# one inverse FFT for both, and the density between them (needed by the quasineutrality solve at t^{n+1}) is reduced over v
# from the same forward transform, n̂(k) = Δv Σ_v f̂(k, v) Π_d exp(−i k_d s_d^{(1)}(v)), without writing f at t^{n+1}.
#
# Nyquist modes: the per-axis sweep takes the real part after each axis, which multiplies a Nyquist mode of that axis by
# cos(k s). The fused multiply uses the same real factors on the Nyquist index of each axis (keeping the spectrum
# Hermitian): Π over the composed shifts of cos(k_d s_d), so one shift and a merged pair equal the per-axis sweeps to
# round-off, Nyquist modes included. (The ion f does carry x-Nyquist content after a few steps, and the pointwise kick
# couples it back into the resolved modes, so this matters at the 1e-7 level.) The undo of a shift (negative fraction) is
# exact except on Nyquist modes, which get its cos factor once more.

"""
    FREE_STREAMING

`Ref(:sweep)` (default: one Fourier sweep per x axis, `advectX!`) or `Ref(:fused)` (one batched real-to-complex FFT over
all x axes, advectorFused.jl) for the free streaming of kinetic species with periodic x (`push_free!`).
"""
const FREE_STREAMING = Ref(:sweep)

const _mul! = AbstractFFTs.LinearAlgebra.mul!    # LinearAlgebra is not a direct dependency; AbstractFFTs loads it

# Slice `i` of `a` along its last dimension, as an array of the backend's own type (contiguous; no copy). On the CPU an
# unsafe wrap (FFTW plans are made with UNALIGNED, as the slices start at arbitrary offsets); on a GPU a contiguous view is
# already a device array.
_last_slice(a::Array, i) = (m = prod(size(a)[1:end-1]); unsafe_wrap(Array, pointer(a, (i - 1) * m + 1), size(a)[1:end-1]))
_last_slice(a, i) = view(a, ntuple(_ -> Colon(), ndims(a) - 1)..., i)
_fft_kw(::Array) = (flags = FFTW.ESTIMATE | FFTW.UNALIGNED,)
_fft_kw(_) = (;)

# Real-to-complex buffer and plans over the x axes for one slice; the density transform of one x field.
function _fused_buffers(plan::AdvectionPlan, f::DistributionGrid{DT,NX}) where {DT,NX}
    return _buffer!(plan, :fused) do
        sz = size(f.data)
        ssz = sz[1:end-1]                                   # one slice along the last (v) axis
        csz = (sz[1] ÷ 2 + 1, Base.tail(ssz)...)
        buf = similar(f.data, Complex{DT}, csz)
        s1 = _last_slice(f.data, 1)
        fwd = plan_rfft(s1, 1:NX; _fft_kw(s1)...)
        inv = plan_brfft(buf, sz[1], 1:NX; _fft_kw(s1)...)
        nhat = similar(f.data, Complex{DT}, csz[1:NX])
        n = similar(f.data, DT, sz[1:NX])
        dinv = plan_brfft(nhat, sz[1], 1:NX)
        (; buf, fwd, inv, nhat, n, dinv, sz, csz = (csz..., sz[end]), nslice = sz[end])
    end
end

# C[d, dv] of one shift (`simTime`: phase and fraction of the step), as `_x_displacement` × dt × v_th.
function _shift_coefficients(sp, grid::CartGrid, simTime::SimulationTime, vdirs)
    NX, NV = length(grid.xaxes), length(grid.vaxes)
    rot = R(grid.Bdir, -electric_acceleration_scale(sp) * simTime.phase)
    τ = _effective_dt(simTime) * thermal_velocity(sp)
    return [τ * rot[d, vdirs[dv]] for d in 1:NX, dv in 1:NV]
end

# Phase tables of the composition of shifts with coefficients Cs (one C per shift): T_d[k, v] = exp(−i k_d Σ s_d(v)),
# and Π cos(k_d s_d(v)) at the Nyquist index of an even axis (the real factors of the per-axis sweeps); one (n_d, n_v) matrix
# per x axis (n_1 = the real-to-complex length); `scale` folded into the first. `plan` needs only `kx` and `vaxes`; `sz`
# is the size of the transformed array (another x extent than f for the point-mirror walls, point_mirror.jl).
function _shift_tables(plan, f::DistributionGrid{DT,NX,NV}, Cs, csz; scale = one(DT), sz = size(f.data)) where {DT,NX,NV}
    sv = sz[NX+1:end]
    nv = prod(sv)
    vshape(dv) = ntuple(i -> i == dv ? sv[dv] : 1, NV)
    return ntuple(Val(NX)) do d
        n = csz[d]
        k = reshape(d == 1 ? plan.kx[1][1:n] : plan.kx[d], n, 1)
        disp(C) = (s = fill!(similar(f.data, DT, sv), zero(DT));      # s_d(v) of one shift on the v grid
                   foreach(dv -> iszero(C[d, dv]) || (s .+= reshape(plan.vaxes[dv], vshape(dv)) .* DT(C[d, dv])), 1:NV);
                   reshape(s, 1, nv))
        ss = map(disp, Cs)
        T = cis.(-k .* sum(ss))
        N = sz[d]
        if iseven(N)
            iq = N ÷ 2 + 1
            kq = view(k, iq:iq, :)
            view(T, iq:iq, :) .= reduce((a, b) -> a .* b, map(s -> cos.(kq .* s), ss))
        end
        d == 1 && !isone(scale) && (T .*= scale)
        T
    end
end

_table_view(T, d, NX, nv) = reshape(T, ntuple(i -> i == d ? size(T, 1) : 1, NX)..., nv)

# f̂ .*= Π_d T_d (as one broadcast over the buffer reshaped to (k_1, …, k_NX, v)).
function _multiply_tables!(buf, tables, NX)
    nv = size(tables[1], 2)
    b = reshape(buf, size(buf)[1:NX]..., nv)
    b .*= .*(map(d -> _table_view(tables[d], d, NX, nv), ntuple(identity, NX))...)
    return buf
end

# n̂(k) += Σ_v f̂(k, v) Π_d T_d[k_d, v] over the v nodes of one slice (one thread per k, loop over v).
@kernel function _fused_density_kernel!(nhat, @Const(buf), T1, T2, T3, n1, n2, n3, nv)
    i = @index(Global, Linear)
    i1 = (i - 1) % n1 + 1
    i2 = ((i - 1) ÷ n1) % n2 + 1
    i3 = (i - 1) ÷ (n1 * n2) + 1
    m = n1 * n2 * n3
    acc = nhat[i]
    for v in 1:nv
        acc += buf[i+m*(v-1)] * T1[i1, v] * T2[i2, v] * T3[i3, v]
    end
    nhat[i] = acc
end

function _reduce_density!(nhat, buf, tables, NX)
    nv = size(tables[1], 2)
    one_table = fill!(similar(buf, eltype(tables[1]), 1, nv), one(eltype(tables[1])))
    T = ntuple(d -> d <= NX ? tables[d] : one_table, 3)
    n = ntuple(d -> size(T[d], 1), 3)
    _fused_density_kernel!(get_backend(buf))(nhat, vec(buf), T..., n..., nv; ndrange = length(nhat))
    return nhat
end

"""
    _fused_advect_x!(sp, grid, shifts; density_after = 0, vdirs) -> density or nothing

Free streaming of `sp` (periodic x) by the composition of `shifts` (`SimulationTime`s: phase and fraction of the step,
as for `advectX!`) with one forward and one inverse real-to-complex FFT over the x axes. With `density_after = m > 0`,
also returns the density after the first m shifts (an x array, as `compute_density`), reduced from the same transform.
"""
function _fused_advect_x!(sp::DistSpecies, grid::CartGrid, shifts; density_after::Int = 0,
                          vdirs = _default_vdirs(grid))
    f = sp.dist
    DT = eltype(f.data)
    NX = length(grid.xaxes)
    plan = _get_plan(f, grid)
    fb = _fused_buffers(plan, f)
    N = prod(fb.sz[1:NX])
    Cs = map(s -> _shift_coefficients(sp, grid, s, vdirs), Tuple(shifts))
    T = _shift_tables(plan, f, Cs, fb.csz; scale = DT(1 / N))
    D = density_after > 0 ? _shift_tables(plan, f, Cs[1:density_after], fb.csz; scale = DT(1 / N)) : nothing
    D === nothing || fill!(fb.nhat, zero(eltype(fb.nhat)))
    nvs = size(T[1], 2) ÷ fb.nslice                      # v nodes per slice (the slices are column blocks of the tables)
    for i in 1:fb.nslice
        sl = _last_slice(f.data, i)
        cols = (i-1)*nvs+1:i*nvs
        _mul!(fb.buf, fb.fwd, sl)
        D === nothing || _reduce_density!(fb.nhat, fb.buf, map(t -> view(t, :, cols), D), NX)
        _multiply_tables!(fb.buf, map(t -> view(t, :, cols), T), NX)
        _mul!(sl, fb.inv, fb.buf)
    end
    D === nothing && return nothing
    _mul!(fb.n, fb.dinv, fb.nhat)
    return fb.n .* DT(prod(grid.delta[NX+1:end]))
end
