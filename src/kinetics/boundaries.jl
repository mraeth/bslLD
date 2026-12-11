# Boundary conditions of the x advection along x1 (the `boundary` keyword of `advectX!`, the `boundary` of `Kinetic`).
# `Periodic()` and `Mirror()` are PlasmaCore's (documented in advectorCart.jl); PlasmaCore gives them no common supertype,
# so the set of x boundaries is a Union here.

"""
    PointMirror()

Walls on the first and last x1 node with the point-mirror image: a line of the half box [x1_1, x1_N] continues beyond a
wall x_w as (x1, x2, v⊥) → (2x_w − x1, −x2, −v⊥), z and v∥ kept (the rotation by π about the wall line around b̂ = x̂3).
The point-symmetric states of the doubled periodic box [x1_1, 2x1_N − x1_1) are the states of the half box with these walls;
x2 and x3 stay periodic. Grid as for `Mirror()` (walls on the end nodes, `etaMax = L + Δx`), an x2 node at 0, and v⊥ grids
symmetric about 0.

Methods of `advectX!`:
  - `Fourier()`: exact. All x axes at once (`advectX!(sp, grid, t; boundary = PointMirror())`): each slice along v∥ is
    extended by the image to the doubled x1 line, shifted spectrally on the doubled box and restricted (advectorPointMirror.jl).
    It needs three x and v axes and b̂ = x̂3. A single-axis call works for x2 and x3 (periodic) but not for x1 alone.
  - `Lagrange(W)`: the `Mirror()` sweep along x1 whose halo and wall nodes come from the line at −x2; x2, x3 periodic.
"""
struct PointMirror end

const XBoundary = Union{Periodic,Mirror,PointMirror}

# Method of the x advection a kinetic species uses with a boundary, unless it is given (`Kinetic(dist; boundary, method)`):
# spectral where it is exact (periodic, point mirror), Lagrange(8) for `Mirror()` (no spectral push for the plain mirror).
default_x_method(::Periodic) = Fourier()
default_x_method(::PointMirror) = Fourier()
default_x_method(::Mirror) = Lagrange(8)
