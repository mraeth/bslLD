# Exact Fourier free streaming with `PointMirror()` walls along x1 (boundaries.jl): the species lives on the half box
# (N1 x1 nodes, walls on nodes 1 and N1); its point-symmetric continuation is periodic on the doubled box (Nd = 2N1 − 2
# nodes, x1 node i ↔ x = (i − 1)Δx), where free streaming is a spectral shift. Half node h ↔ doubled node h; the image node
# i > N1 holds half node 2N1 − i at −x2 with v⊥ reversed (the v⊥ grids are symmetric, so −v⊥ is the reversed index).
#
# Per slice along v∥: extend to the doubled x1 line, one forward real-to-complex FFT over (x1, x2, x3), the shift tables of
# the doubled box (advectorFused.jl, the same tables as the periodic fused push), one inverse, restrict to nodes 1 … N1.
# So this push equals the periodic Fourier push of the doubled box to round-off, at half the memory of f.
#
# v⊥ pairs (`PM_PAIR_VPERP[]`, default true). With the v⊥ nodes of a slice flattened to c = a + n1 (b − 1) (nv = n1 n2 of
# them), −v⊥ is c' = nv + 1 − c. The doubled-box state is point-symmetric, F(x, y, v⊥) = F(−x, −y, −v⊥), and the shift commutes
# with P, so the shifted line of c already holds the shifted line of c' on its image half: half node h at c' is doubled node
# −x_h (index mod(1 − h, Nd) + 1) at −y on the line of c. Only the representatives c ≤ nr = ⌈nv/2⌉ are transformed (half
# the FFT and table work, and half the buffer); the self-paired c = (nv + 1)/2 (v⊥ = 0, nv odd) is its own image.
const PM_PAIR_VPERP = Ref(true)

@kernel function _pm_extend_slice_kernel!(sd, @Const(hs), N1, N2, n1, n2)
    i, j, k, a, b = @index(Global, NTuple)
    if i <= N1
        @inbounds sd[i, j, k, a, b] = hs[i, j, k, a, b]
    else
        @inbounds sd[i, j, k, a, b] = hs[2N1 - i, mod(1 - j, N2) + 1, k, n1 + 1 - a, n2 + 1 - b]
    end
end

# The representatives c ≤ nr of one slice (hs: (N1, N2, N3, nv)) on the doubled line (sd: (Nd, N2, N3, nr)).
@kernel function _pm_extend_pairs_kernel!(sd, @Const(hs), N1, N2, nv)
    i, j, k, c = @index(Global, NTuple)
    if i <= N1
        @inbounds sd[i, j, k, c] = hs[i, j, k, c]
    else
        @inbounds sd[i, j, k, c] = hs[2N1 - i, mod(1 - j, N2) + 1, k, nv + 1 - c]
    end
end

# Back to the half box: c ≤ nr from nodes 1 … N1 of its own line, c > nr from the image half of the line of nv + 1 − c.
@kernel function _pm_restrict_pairs_kernel!(hs, @Const(sd), Nd, N2, nv, nr)
    h, j, k, c = @index(Global, NTuple)
    if c <= nr
        @inbounds hs[h, j, k, c] = sd[h, j, k, c]
    else
        @inbounds hs[h, j, k, c] = sd[mod(1 - h, Nd) + 1, mod(1 - j, N2) + 1, k, nv + 1 - c]
    end
end

# The half-box density from the doubled-box density of the representatives n_r: n = n_r + P n_r on nodes 1 … N1.
@kernel function _pm_pair_density_kernel!(nh, @Const(n), Nd, N2)
    h, j, k = @index(Global, NTuple)
    @inbounds nh[h, j, k] = n[h, j, k] + n[mod(1 - h, Nd) + 1, mod(1 - j, N2) + 1, k]
end

function _check_point_mirror_fourier(f, grid::CartGrid)
    (length(grid.xaxes) == 3 && length(grid.vaxes) == 3 && grid.Bdir == 3) ||
        throw(ArgumentError("PointMirror() with Fourier() needs three x and v axes and b̂ = x̂3"))
    first(grid.xaxes[2]) == 0 || throw(ArgumentError("PointMirror() needs an x2 node at 0 (the mirror lines)"))
    all(ax -> isapprox(ax[1], -ax[end]; atol = 1e-12 * maximum(abs, ax)), grid.vaxes[1:2]) ||
        throw(ArgumentError("PointMirror() with Fourier() needs v⊥ grids symmetric about 0 (the image reverses them)"))
    return nothing
end

# The extended slice, its real-to-complex buffer and plans, the density transform on the doubled x grid, and the
# wavenumbers of the doubled box (x1) and of the half box (x2, x3) for the shift tables; cached in the advection plan of f
# (one set per `PM_PAIR_VPERP` setting). With v⊥ pairs the slice buffers hold the nr representatives only.
function _pm_fused_buffers(plan::AdvectionPlan, f::DistributionGrid, grid::CartGrid)
    pair = PM_PAIR_VPERP[]
    return _buffer!(plan, (:point_mirror, pair)) do
        _check_point_mirror_fourier(f, grid)
        DT = eltype(f.data)
        sz = size(f.data)
        Nd = 2sz[1] - 2
        dsz = (Nd, sz[2:end]...)                                 # the extended f (never allocated whole)
        nv = sz[4] * sz[5]
        nr = (nv + 1) ÷ 2
        ssz = pair ? (dsz[1:3]..., nr) : dsz[1:end-1]            # one extended slice (its representatives with pairs)
        csz = (Nd ÷ 2 + 1, Base.tail(ssz)...)
        sd = similar(f.data, DT, ssz)
        buf = similar(f.data, Complex{DT}, csz)
        fwd = plan_rfft(sd, 1:3; _fft_kw(sd)...)
        inv = plan_brfft(buf, Nd, 1:3; _fft_kw(sd)...)
        nhat = similar(f.data, Complex{DT}, csz[1:3])
        n = similar(f.data, DT, dsz[1:3])
        nh = similar(f.data, DT, sz[1:3])
        dinv = plan_brfft(nhat, Nd, 1:3)
        k1 = similar(f.data, DT, Nd)
        copyto!(k1, DT.((2pi / (Nd * grid.delta[1])) .* fftfreq(Nd, Nd)))
        tplan = (kx = (k1, plan.kx[2], plan.kx[3]), vaxes = plan.vaxes)
        (; sd, buf, fwd, inv, nhat, n, nh, dinv, plan = tplan, dsz, csz = (csz[1:3]..., sz[4:end]...), nslice = sz[end],
         pair, nv, nr)
    end
end

"""
    _pm_fused_advect_x!(sp, grid, shifts; density_after = 0, vdirs) -> half-box density or nothing

Free streaming of `sp` on the half box `grid` with `PointMirror()` walls along x1 by the composition of `shifts` (as
`_fused_advect_x!`): per slice along v∥, extend to the doubled x line, one forward real-to-complex FFT over (x1, x2, x3),
the doubled-box shift tables, one inverse, restrict to nodes 1 … N1 (with v⊥ pairs: the representatives only, both halves
written back). With `density_after = m > 0`, returns the density on the half box after the first m shifts (with pairs:
reduced over the representatives, the self-paired one at weight ½, then n = n_r + P n_r).
"""
function _pm_fused_advect_x!(sp::DistSpecies, grid::CartGrid, shifts; density_after::Int = 0,
                             vdirs = _default_vdirs(grid))
    f = sp.dist
    DT = eltype(f.data)
    plan = _get_plan(f, grid)
    fb = _pm_fused_buffers(plan, f, grid)
    N1, N2, N3 = size(f.data, 1), size(f.data, 2), size(f.data, 3)
    n1, n2 = size(f.data, 4), size(f.data, 5)
    Nd = fb.dsz[1]
    N = prod(fb.dsz[1:3])
    Cs = map(s -> _shift_coefficients(sp, grid, s, vdirs), Tuple(shifts))
    T = _shift_tables(fb.plan, f, Cs, fb.csz; scale = DT(1 / N), sz = fb.dsz)
    D = density_after > 0 ? _shift_tables(fb.plan, f, Cs[1:density_after], fb.csz; scale = DT(1 / N), sz = fb.dsz) : nothing
    D === nothing || fill!(fb.nhat, zero(eltype(fb.nhat)))
    nvs = size(T[1], 2) ÷ fb.nslice
    be = get_backend(f.data)
    if fb.pair
        nv, nr = fb.nv, fb.nr
        nv == nvs || error("point mirror: v⊥ nodes per slice $nvs ≠ n1 n2 = $nv")
        D === nothing || isodd(nv) && (view(D[1], :, nr:nv:size(D[1], 2)) .*= DT(1 / 2))   # the self-paired v⊥ = 0
        ext! = _pm_extend_pairs_kernel!(be)
        res! = _pm_restrict_pairs_kernel!(be)
        for i in 1:fb.nslice
            hs = reshape(_last_slice(f.data, i), N1, N2, N3, nv)
            cols = (i-1)*nvs+1:(i-1)*nvs+nr
            ext!(fb.sd, hs, N1, N2, nv; ndrange = size(fb.sd))
            _mul!(fb.buf, fb.fwd, fb.sd)
            D === nothing || _reduce_density!(fb.nhat, fb.buf, map(t -> view(t, :, cols), D), 3)
            _multiply_tables!(fb.buf, map(t -> view(t, :, cols), T), 3)
            _mul!(fb.sd, fb.inv, fb.buf)
            res!(hs, fb.sd, Nd, N2, nv, nr; ndrange = size(hs))
        end
    else
        ext! = _pm_extend_slice_kernel!(be)
        for i in 1:fb.nslice
            hs = _last_slice(f.data, i)
            cols = (i-1)*nvs+1:i*nvs
            ext!(fb.sd, hs, N1, N2, n1, n2; ndrange = size(fb.sd))
            _mul!(fb.buf, fb.fwd, fb.sd)
            D === nothing || _reduce_density!(fb.nhat, fb.buf, map(t -> view(t, :, cols), D), 3)
            _multiply_tables!(fb.buf, map(t -> view(t, :, cols), T), 3)
            _mul!(fb.sd, fb.inv, fb.buf)
            hs .= view(fb.sd, 1:N1, :, :, :, :)
        end
    end
    KernelAbstractions.synchronize(be)
    D === nothing && return nothing
    _mul!(fb.n, fb.dinv, fb.nhat)
    if fb.pair
        _pm_pair_density_kernel!(be)(fb.nh, fb.n, Nd, N2; ndrange = size(fb.nh))
        KernelAbstractions.synchronize(be)
    else
        fb.nh .= view(fb.n, 1:N1, :, :)
    end
    return fb.nh .* DT(prod(grid.delta[4:6]))
end

# advectX! with PointMirror(): x2, x3 are periodic; x1 is the extended spectral push (all axes at once) or the Lagrange
# Mirror() sweep with the halo from the line at −x2.
function _advect_x!(sp::DistSpecies, grid::CartGrid, simTime::SimulationTime, dirs, method, ::PointMirror,
                    vdirs = _default_vdirs(grid), yflip::Bool = false)
    NX = length(grid.xaxes)
    all(in(1:NX), dirs) || throw(ArgumentError("advectX! direction $dirs out of 1:$NX"))
    NX >= 2 || throw(ArgumentError("PointMirror() needs an x2 axis"))
    1 in dirs || return _advect_x!(sp, grid, simTime, dirs, method, Periodic(), vdirs)
    if method isa Fourier
        collect(dirs) == 1:NX || throw(ArgumentError("PointMirror() with Fourier() advects all x axes at once " *
                                                     "(advectX! without a direction), not x1 alone"))
        vdirs == _default_vdirs(grid) || throw(ArgumentError("PointMirror() with Fourier() needs the default vdirs"))
        _pm_fused_advect_x!(sp, grid, (simTime,))
        return nothing
    end
    _advect_x!(sp, grid, simTime, 1:1, method, Mirror(), vdirs, true)
    rest = filter(!=(1), collect(dirs))
    isempty(rest) || _advect_x!(sp, grid, simTime, rest, method, Periodic(), vdirs)
    return nothing
end
