using Pkg;
Pkg.activate(@__DIR__)
include("../scripts/select_backend.jl")

using HDF5

function stepStrang!(f, grid, simTime)

    # K–V half-step at phase(t)
    rho = bslLD.compute_density(f, grid)
    sol = bslLD.solve_fields(bslLD.Moments(rho), grid, bslLD.AdiabaticSolver())
    bslLD.add_kappaT!(f, grid, simTime.dt * 0.5, 0.1, sol.E)
    bslLD.advectV!(f, grid, bslLD.substep(simTime, grid, 0, 1 / 2; at = 0), sol.E)

    # X full-step at phase(t + dt/2)
    bslLD.advectX!(f, grid, bslLD.substep(simTime, grid, 0, 1))

    # V–K half-step at phase(t + dt)
    rho = bslLD.compute_density(f, grid)
    sol = bslLD.solve_fields(bslLD.Moments(rho), grid, bslLD.AdiabaticSolver())
    bslLD.advectV!(f, grid, bslLD.substep(simTime, grid, 1 / 2, 1; at = 1), sol.E)
    bslLD.add_kappaT!(f, grid, simTime.dt * 0.5, 0.1, sol.E)


    diags!(bslLD.compute_density(f, grid), simTime)
end

function write_scalarfield(
    sf::bslLD.ScalarField,
    filename::AbstractString,
    field::AbstractString,
)
    # Ensure parent directory exists
    dir = dirname(filename)
    if !isempty(dir) && !isdir(dir)
        mkpath(dir)
    end

    data = Array(sf.data)
    h5open(filename, "cw") do file
        if haskey(file, field)
            delete_object(file, field)
        end
        write(file, field, data)
    end
    return nothing
end

Lx = 2pi/0.8
Ly = Lx
Lz = 240*pi

vmax = 4.0

Nx = 64
Ny = 64
Nz = 8
Nv = 16

nDiag = 20

grid = bslLD.Grid(
    [0.0, 0.0, 0.0, -vmax, -vmax, -vmax],
    [Lx, Ly, Lz, vmax, vmax, vmax],
    [Nx, Ny, Nz, Nv, Nv, Nv],
    3,
    1.0,
    3,
)
initFuncx(x) = 1 + 0.0001 * randn()

if abspath(PROGRAM_FILE) == @__FILE__
    println("Running Simulation")

    f = bslLD.Distribution(grid, 0.0, initFuncx = initFuncx)
    simTime = bslLD.SimulationTime(0.1, 10000.0)

    function diags!(rho, simTime)
        simTime.step % nDiag == 0 || return
        write_scalarfield(rho, "output/rho.h5", "rho_$(simTime.step)")
    end

    while bslLD.continue_advection(simTime, true)
        stepStrang!(f, grid, simTime)
        bslLD.advance!(simTime, grid)
    end

end
