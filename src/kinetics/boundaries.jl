# Boundary conditions of the x axes. A model carries one per x direction (`sp.boundary[dir]`), and every operation along x
# takes it from there. `Periodic()` and `Mirror()` are PlasmaCore's (documented in advectorCart.jl).
#
# With `PointMirror()` along x1 all arrays hold the half box [x_1, x_N1] (N1 nodes, walls on the first and last). An operation
# that couples x1 nodes extends its input to the doubled periodic box (Nd = 2N1 − 2 nodes, period 2L), works there and
# restricts its result to the nodes 1 … N1: `_extended`/`_extend!` and `_half` below, which do nothing for a periodic x1.
# On the doubled box node i ≤ N1 is half node i, node i > N1 is the image of half node 2N1 − i at −x2. Pointwise operations,
# velocity moments and transforms along x2, x3 need no extension.

"""
    PointMirror()

Walls on the first and last x1 node with the point-mirror image: beyond a wall x_w the half box continues as
(x1, x2, v⊥) → (2x_w − x1, −x2, −v⊥), with x3 and v∥ kept: the rotation by π about the wall line around b̂ = x̂3. It is a
symmetry of the magnetised dynamics, so the states of the half box are the point-symmetric states of the doubled periodic box:
density and potential are even under the image, the perpendicular electric field and currents odd.

For x1 only, with all other directions periodic: `boundary = (PointMirror(), Periodic(), Periodic())` of [`Kinetic`](@ref) and
[`FullDK`](@ref). The grid has the walls on its end nodes (`etaMax = L + Δx`, as for `Mirror()`), an x2 node at 0, b̂ = x̂3, and
v⊥ axes symmetric about zero. The two wall nodes are their own images, so in sums over x1 they have weight 1/2.
Free streaming is exact with `Fourier()`; `Lagrange(W)` interpolates.
"""
struct PointMirror <: AbstractBoundary end

# The boundaries of NX x directions as a tuple, from one boundary (for every direction) or one per direction.
function _x_boundaries(boundary, NX)
    b = boundary isa AbstractBoundary ? ntuple(_ -> boundary, NX) : Tuple(boundary)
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

# What the image needs from the grid (the v⊥ axes are checked by the free streaming).
_check_x1_grid(grid, ::AbstractBoundary) = nothing
function _check_x1_grid(grid::Grid, ::PointMirror)
    grid isa CartGrid && grid.Bdir == 3 ||
        throw(ArgumentError("PointMirror() needs a Cartesian grid with b̂ = x̂3 (Bdir = 3)"))
    length(grid.xaxes[1]) >= 3 ||
        throw(ArgumentError("PointMirror() needs at least 3 x1 nodes"))
    first(grid.xaxes[2]) == 0 ||
        throw(ArgumentError("PointMirror() needs an x2 node at 0 (the wall lines)"))
    return nothing
end

# Number of x1 nodes on which the operations along x1 work, for N stored ones.
_x1_nodes(N, ::Periodic) = N
_x1_nodes(N, ::PointMirror) = 2N - 2
_x1_dims(a, b) = (_x1_nodes(size(a, 1), b), Base.tail(size(a))...)

_sign(s::Number, k) = s
_sign(s, k) = @inbounds s[k]

# Arrays as (x1, x2, rest): rest runs over (x3, c), and the image reverses c = 1 … nc (nz: the number of x3 nodes). The
# v⊥ nodes of an ion slice are such a c (the grids are symmetric, −v⊥ is the reversed index); nc = 1 for everything else.
# `s`: parity of the array, one sign or one per index of rest. The wall nodes, which are their own images, are averaged.
@kernel function _pm_extend_kernel!(d, @Const(h), s, N1, N2, nz, nc)
    i, j, k = @index(Global, NTuple)
    @inbounds if 1 < i < N1
        d[i, j, k] = h[i, j, k]
    else
        c = (k - 1) ÷ nz
        image = _sign(s, k) * h[i > N1 ? 2N1 - i : i, mod(1-j, N2)+1, k+nz*(nc-1-2c)]
        d[i, j, k] = i > N1 ? image : (h[i, j, k] + image) / 2
    end
end

# d (doubled x1) ← the extension of h (stored x1 nodes) with parity s. d may hold only the first of the `nc` columns.
_extend!(d, h, ::Periodic, s = 1) = (d .= h; d)
function _extend!(d, h, ::PointMirror, s = 1; nc = 1)
    N1, N2 = size(h, 1), size(h, 2)
    h3, d3 = reshape(h, N1, N2, :), reshape(d, size(d, 1), N2, :)
    be = get_backend(d)
    _pm_extend_kernel!(be)(d3, h3, s, N1, N2, size(h3, 3) ÷ nc, nc; ndrange = size(d3))
    KernelAbstractions.synchronize(be)
    return d
end

# The extension as a new array (`a` itself for a periodic x1); a vector along x1 is even.
_extended(a, ::Periodic, s = 1) = a
_extended(a, b::PointMirror, s = 1) = _extend!(similar(a, _x1_dims(a, b)), a, b, s)
_extended(v::Vector, ::PointMirror, s = 1) = [v; v[(end-1):-1:2]]

# The stored x1 nodes of an array on the doubled box.
_half(a, ::Periodic) = a
_half(a, ::PointMirror) = view(a, 1:(size(a, 1)÷2+1), ntuple(_ -> Colon(), ndims(a) - 1)...)

# Average the wall nodes of `a` (even) with their images, in place.
@kernel function _pm_fold_kernel!(a, N1, N2)
    j, k = @index(Global, NTuple)
    jr = mod(1 - j, N2) + 1
    if j < jr
        @inbounds for i in (1, N1)
            m = (a[i, j, k] + a[i, jr, k]) / 2
            a[i, j, k] = m
            a[i, jr, k] = m
        end
    end
end
_fold_walls!(a, ::Periodic) = a
function _fold_walls!(a, ::PointMirror)
    N1, N2 = size(a, 1), size(a, 2)
    a3 = reshape(a, N1, N2, :)
    be = get_backend(a)
    _pm_fold_kernel!(be)(a3, N1, N2; ndrange = (N2, size(a3, 3)))
    KernelAbstractions.synchronize(be)
    return a
end
