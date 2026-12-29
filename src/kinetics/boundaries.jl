# Boundary conditions of the x axes. A model carries one per x direction (`sp.boundary[dir]`), and every operation along
# x takes it from there. `Periodic()` and `Mirror()` are PlasmaCore's (documented in advectorCart.jl).
#
# With `PointMirror()` along x1 all arrays hold the half box [x_1, x_N1] (walls on the first and last node). An
# operation that couples x1 nodes extends its input to the doubled periodic box (2N1 − 2 nodes), works there and
# restricts its result to the nodes 1 … N1: `_extended`/`_extend!` and `_half` below, which do nothing for a periodic
# x1. On the doubled box node i ≤ N1 is half node i, node i > N1 the image of half node 2N1 − i. Pointwise operations,
# velocity moments and transforms along x2, x3 need no extension.

"""
    PointMirror()

Walls on the first and last x1 node with the point-mirror image: beyond a wall x_w the box continues as
(x1, x2, v⊥) → (2x_w − x1, −x2, −v⊥), with x3 and v∥ kept: the rotation by π about the wall line around b̂ = x̂3.
It is a symmetry of the magnetised dynamics, so the states of this half box are the point-symmetric states of the
periodic box of twice the length: density and potential are even under the image, the perpendicular electric field and
currents odd.

For x1 only, with all other directions periodic: `boundary = (PointMirror(), Periodic(), Periodic())` of
[`Kinetic`](@ref) and [`FullDK`](@ref). The grid has the walls on its end nodes (`etaMax = L + Δx`, as for `Mirror()`),
b̂ = x̂3, and v⊥ axes symmetric about zero. x2 is reflected about its first node (−x2 on an axis that starts at 0 or at
−L2/2). The two wall nodes are their own images, so in sums over x1 they have weight 1/2.
Free streaming is exact with `Fourier()` (three velocity axes, the last one along b̂); `Lagrange(W)` interpolates.
"""
struct PointMirror <: AbstractBoundary end

# The boundaries of NX x directions as a tuple, from one boundary (for every direction) or one per direction.
function _x_boundaries(boundary, NX)
    b =
        boundary isa Union{Tuple,AbstractVector} ? Tuple(boundary) :
        ntuple(_ -> boundary, NX)
    length(b) == NX && all(a -> a isa Union{Periodic,Mirror,PointMirror}, b) || throw(
        ArgumentError(
            "boundary = $boundary: need Periodic(), Mirror() or PointMirror() for each of the $NX x directions",
        ),
    )
    if any(a -> a isa PointMirror, b)
        NX >= 2 && b[1] isa PointMirror && all(a -> a isa Periodic, b[2:end]) || throw(
            ArgumentError(
                "boundary = $b: PointMirror() is supported along x1 only, with all other directions " *
                "periodic (at least x2)",
            ),
        )
    end
    return b
end

_check_mirror_method(boundary, method) =
    any(b -> b isa Mirror, boundary) &&
    method isa Fourier &&
    throw(ArgumentError("Mirror() boundaries need method = Lagrange(W)"))

# The checks of the walls in `boundary` against the grid and the method, for free streaming along the x axes `dirs` with
# the velocity directions `vdirs`: at the construction of a model on a grid, and before a push changes f.
function _check_walls(
    grid,
    boundary,
    method,
    dirs = 1:length(grid.xaxes),
    vdirs = ntuple(identity, length(grid.vaxes)),
)
    all(b -> b isa Periodic, boundary) && return nothing
    grid isa CartGrid || throw(ArgumentError("walls need a Cartesian grid"))
    if boundary[1] isa PointMirror
        grid.Bdir == 3 || throw(ArgumentError("PointMirror() needs b̂ = x̂3 (Bdir = 3)"))
        length(grid.xaxes[1]) >= 3 ||
            throw(ArgumentError("PointMirror() needs at least 3 x1 nodes"))
    end
    for dir in dirs
        boundary[dir] isa Periodic && continue
        _check_mirror_method(boundary[dir:dir], method)
        if method isa Fourier                       # the pairs (v⊥, −v⊥) lie in one slice of the fused push
            length(vdirs) == 3 && vdirs[3] == 3 || throw(
                ArgumentError(
                    "PointMirror() with Fourier() needs three velocity axes, the last one along b̂",
                ),
            )
        else
            _check_stencil(grid, dir, stencil_order(method))
        end
        flip = _mirror_flip(grid.Bdir, dir, Val(length(vdirs)), vdirs)
        foreach(d -> flip[d] && _check_symmetric_axis(grid, d), eachindex(flip))
    end
    return nothing
end

function _check_stencil(grid, dir, ::Val{W}) where {W}
    n = length(grid.xaxes[dir])
    W ÷ 2 < n || throw(
        ArgumentError(
            "Lagrange half-stencil $(W ÷ 2) does not fit in axis $dir of length $n",
        ),
    )
end

# A wall pairs v with −v by index, which is the physical reflection only on an axis symmetric about zero.
function _check_symmetric_axis(grid, d)
    ax = grid.vaxes[d]
    isapprox(first(ax) + last(ax), 0, atol = 1e-12 * max(abs(first(ax)), 1)) || throw(
        ArgumentError(
            "mirror boundaries need velocity axis $d symmetric about zero, " *
            "got [$(first(ax)), $(last(ax))]",
        ),
    )
end

# Number of x1 nodes on which the operations along x1 work, for N stored ones.
_x1_nodes(N, ::Periodic) = N
_x1_nodes(N, ::PointMirror) = 2N - 2
_x1_dims(a, b) = (_x1_nodes(size(a, 1), b), Base.tail(size(a))...)

# Image of node j on a periodic axis of N nodes, about node 1.
@inline _image_node(j, N) = mod(1 - j, N) + 1

_sign(s::Number, k) = s
_sign(s, k) = @inbounds s[k]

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
    _pm_extend_kernel!(be)(d4, h4, s, N1; ndrange = size(d4))
    KernelAbstractions.synchronize(be)
    return d
end

# The extension as a new array (`a` itself for a periodic x1).
_extended(a, ::Periodic, s = 1) = a
_extended(a, b::PointMirror, s = 1) = _extend!(similar(a, _x1_dims(a, b)), a, b, s)

# The stored x1 nodes of an array on the doubled box.
_half(a, ::Periodic) = a
_half(a, ::PointMirror) = view(a, 1:(size(a, 1)÷2+1), ntuple(_ -> Colon(), ndims(a) - 1)...)
