# Boundary conditions of the x axes. The grid carries one per x direction (`grid.boundary[dir]`), and every operation
# along x takes it from there. `Periodic()` is PlasmaCore's.
#
# With `PointMirror()` along x1 all arrays hold the half box [x_1, x_N1] (walls on the first and last node). The spectral
# operations that couple x1 nodes (Fourier push, E×B bracket, field solve) extend their input to the doubled periodic box
# (2N1 − 2 nodes), work there and restrict the result to the nodes 1 … N1: `_extended`/`_extend!` and `_half` below,
# which do nothing for a periodic x1. The Lagrange push works on the half box, with the few image nodes its stencils
# reach (`mirror_halo_kernel!`, advectorCart.jl). Pointwise operations, velocity moments and transforms along x2, x3 need
# no extension. On the doubled box node i ≤ N1 is half node i, node i > N1 the image of half node 2N1 − i.

"""
    PointMirror()

Walls on the first and last x1 node with the point-mirror image: beyond a wall x_w the box continues as
(x1, x2, v⊥) → (2x_w − x1, −x2, −v⊥), with x3 and v∥ kept: the rotation by π about the wall line around b̂ = x̂3.
It is a symmetry of the magnetised dynamics, so the states of this half box are the point-symmetric states of the
periodic box of twice the length: density and potential are even under the image, the perpendicular electric field and
currents odd.

For x1 only, with all other directions periodic: `Grid(…; boundary = (PointMirror(), Periodic(), Periodic()))`, which
puts the walls on `etaMin[1]` and `etaMax[1]`. It needs b̂ = x̂3, and v⊥ axes symmetric about zero. x2 is reflected about
its first node (−x2 on an axis that starts at 0 or at −L2/2). The two wall nodes are their own images, so in sums over
x1 they have weight 1/2, and an initial f must have this symmetry there ([`init_fields`](@ref) checks it). Profiles along
x1 need zero slope at the walls, otherwise their continuation has a kink.
Free streaming is exact with `Fourier()` (three velocity axes, the last one along b̂); `Lagrange(W)` interpolates.

The x1 transforms have the length 2(N1 − 1), so choose N1 − 1 with small prime factors only: N1 = 449 or 451, not 450
(898 = 2 · 449: 1.3 times slower on an H100, 2.7 times on a CPU). Large prime factors have also given wrong transforms
with rocFFT (AMD).
"""
struct PointMirror <: AbstractBoundary end
has_walls(::PointMirror) = true

# The boundaries this package supports.
function _check_boundaries(grid)
    b = grid.boundary
    all(a -> a isa Periodic, b) && return nothing
    length(b) >= 2 && b[1] isa PointMirror && all(a -> a isa Periodic, b[2:end]) || throw(
        ArgumentError(
            "the grid has the boundaries $b: supported are Periodic(), and PointMirror() along x1 only with all " *
            "other directions periodic (at least x2)",
        ),
    )
    return nothing
end

# For operations without walls.
_check_periodic(grid, what) =
    all(b -> b isa Periodic, grid.boundary) ||
    throw(ArgumentError("$what is periodic, the grid has the boundaries $(grid.boundary)"))

# Whether a velocity axis of physical direction `vdir` is a v⊥ axis, which the image reverses (b̂ = x̂3).
@inline _is_perp(vdir) = vdir != 3

# The checks of the boundaries of the grid, and of the grid and the method for its walls, for free streaming along the x
# axes `dirs` with the velocity directions `vdirs`: at the construction of a model on a grid, and before a push changes f.
function _check_walls(
    grid,
    method,
    dirs = 1:length(grid.xaxes),
    vdirs = ntuple(identity, length(grid.vaxes)),
)
    _check_boundaries(grid)
    has_walls(grid, 1) || return nothing
    grid isa CartGrid || throw(ArgumentError("walls need a Cartesian grid"))
    grid.Bdir == 3 || throw(ArgumentError("PointMirror() needs b̂ = x̂3 (Bdir = 3)"))
    length(grid.xaxes[1]) >= 3 ||
        throw(ArgumentError("PointMirror() needs at least 3 x1 nodes"))
    1 in dirs || return nothing
    if method isa Fourier                           # the pairs (v⊥, −v⊥) lie in one slice of the fused push
        length(vdirs) == 3 && vdirs[3] == 3 || throw(
            ArgumentError(
                "PointMirror() with Fourier() needs three velocity axes, the last one along b̂",
            ),
        )
    else
        _check_stencil(grid, stencil_order(method))
    end
    foreach(d -> _is_perp(vdirs[d]) && _check_symmetric_axis(grid, d), eachindex(vdirs))
    return nothing
end

function _check_stencil(grid, ::Val{W}) where {W}
    n = length(grid.xaxes[1])
    W ÷ 2 < n || throw(
        ArgumentError("Lagrange half-stencil $(W ÷ 2) does not fit in x1 of length $n"),
    )
end

# A wall pairs v with −v by index, which is the physical reflection only on an axis symmetric about zero.
function _check_symmetric_axis(grid, d)
    ax = grid.vaxes[d]
    isapprox(first(ax) + last(ax), 0, atol = 1e-12 * max(abs(first(ax)), 1)) || throw(
        ArgumentError(
            "PointMirror() needs velocity axis $d symmetric about zero, " *
            "got [$(first(ax)), $(last(ax))]",
        ),
    )
end

# Number of x1 nodes on which the operations along x1 work, for N stored ones.
_x1_nodes(N, ::Periodic) = N
_x1_nodes(N, ::PointMirror) = 2N - 2
_x1_dims(a, b) = (_x1_nodes(size(a, 1), b), Base.tail(size(a))...)

# Image of node j on a periodic axis of N nodes, about node 1.
@inline _image_node(j, N) = j == 1 ? 1 : N + 2 - j

_sign(s::Number, k) = s
_sign(s, k) = @inbounds s[k]

# Threads per workgroup, along x1, of the kernels with one thread per point of f: on an H100 up to 1.7 times faster than
# the default.
const _POINT_WG = 64

# Arrays as (x1, x2, k, c): the image reverses c, the v⊥ nodes of an ion slice (−v⊥ is the reversed index); one c for
# everything else. `s`: parity of the array, one sign or one per k. The wall nodes, their own images, are averaged.
@kernel function _pm_extend_kernel!(d, @Const(h), s, N1)
    i, j, k, c = @index(Global, NTuple)
    @inbounds if 1 < i < N1
        d[i, j, k, c] = h[i, j, k, c]
    else
        i2 = i > N1 ? 2N1 - i : i
        image = _sign(s, k) * h[i2, _image_node(j, size(h, 2)), k, size(h, 4)+1-c]
        d[i, j, k, c] = i > N1 ? image : (h[i, j, k, c] + image) / 2
    end
end

# d (doubled x1) ← the extension of h (stored x1 nodes) with parity s. With `nv` v⊥ nodes c in h, d may hold only the
# first of them.
_extend!(d, h, ::Periodic, s = 1) = (d .= h; d)
function _extend!(d, h, ::PointMirror, s = 1, nv = 1)
    N1, N2 = size(h, 1), size(h, 2)
    h4 = reshape(h, N1, N2, :, nv)
    d4 = reshape(d, size(d, 1), N2, size(h4, 3), :)
    be = get_backend(d)
    _pm_extend_kernel!(be, _POINT_WG)(d4, h4, s, N1; ndrange = size(d4))
    KernelAbstractions.synchronize(be)
    return d
end

# The extension as a new array (`a` itself for a periodic x1).
_extended(a, ::Periodic, s = 1) = a
_extended(a, b::PointMirror, s = 1) = _extend!(similar(a, _x1_dims(a, b)), a, b, s)

# The stored x1 nodes of an array on the doubled box.
_half(a, ::Periodic) = a
_half(a, ::PointMirror) = view(a, 1:(size(a, 1)÷2+1), ntuple(_ -> Colon(), ndims(a) - 1)...)
