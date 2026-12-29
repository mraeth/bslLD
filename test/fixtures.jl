# Shared kinetic test setup, on the active backend: periodic grids with B along x3, a full-band f, and E and φ with
# structure in x.
kinetic_grid(N, nx; kw...) = bslLD.Grid(
    [zeros(nx); fill(-4.0, length(N) - nx)],
    [[2π, 3.0, 5.0][1:nx]; fill(4.0, length(N) - nx)],
    N,
    nx,
    1.0,
    3;
    kw...,
)
kinetic_grids() = (kinetic_grid([12, 6, 9, 8, 7], 2), kinetic_grid([8, 6, 5, 9, 8, 7], 3))

function kinetic_species(grid; seed = 1)
    sp = bslLD.Distribution(grid, 0.01)
    dims = size(sp.dist.data)
    r = [sin(0.37i + 0.11seed) for i = 1:prod(dims)]
    sp.dist.data .= bslLD.backend_array(reshape(1 .+ 0.3 .* r, dims))
    return sp
end

# Scalar field a(x1, x2, x3) on the grid (x3 = 0 in 2D).
function kinetic_field(a, grid)
    x = collect.(grid.xaxes)
    return bslLD.ScalarField(
        bslLD.backend_array([
            a(x[1][I[1]], x[2][I[2]], length(x) == 3 ? x[3][I[3]] : 0.0) for
            I in CartesianIndices(Tuple(length.(x)))
        ]),
    )
end
kinetic_E(grid) = bslLD.VectorField([
    kinetic_field((x, y, z) -> 0.15i + 0.1sin(x) + 0.05cos(2π * y / 3) + 0.01z, grid)
    for i = 1:3
])
kinetic_φ(grid) =
    kinetic_field((x, y, z) -> 0.1sin(x + 0.3z) * cos(2π * y / 3) + 0.05cos(2x), grid)

function kinetic_time()
    t = bslLD.SimulationTime(0.05, 0.05)
    t.phase = 0.7
    return t
end

# The part a … b of one step dt that starts at the reference phase `phase` (`substep`).
step_part(grid, dt, a, b; phase = 0.0) =
    bslLD.substep(bslLD.SimulationTime(dt, dt; phase), grid, a, b)
