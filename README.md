# bslLD

Low-dimensional Backward Semi-Lagrangian (BSL) solver for testing numerical methods for plasma physics.

This package is a testing ground for numerical methods intended for [BSL6D](https://gitlab.mpcdf.mpg.de/bsl6d/bsl6d), providing 1D/2D configuration space with 2D velocity space at reduced computational cost.

## Features

- **Grid systems**: Cartesian and polar coordinate support
- **Distribution functions**: 1D1v, 1D2v, and 2D2v phase-space configurations
- **Advection**: Fourier (default) or arbitrary-order Lagrange interpolation, selected per call via `method = Lagrange(W)`, with periodic, mirror (specular wall) or point-mirror boundaries; polar advection uses splines (Dierckx)
- **Field solvers**: electrostatic (Poisson), Darwin/hybrid-kinetic (DK), and vacuum Maxwell — see [Field Solvers](#field-solvers) below
- **Optional GPU acceleration**: KernelAbstractions-based kernels, switchable at runtime via a CUDA weak dependency

## Installation

bslLD and its PlasmaCore.jl dependency are distributed through the [BSLRegistry](https://gitlab.mpcdf.mpg.de/bsl6d/BSLRegistry)
(neither is in Julia's General registry). Add the registry once per machine / cluster account:

```julia
pkg> registry add https://gitlab.mpcdf.mpg.de/bsl6d/BSLRegistry.git
```

then install it like any registered package:

```julia
pkg> add bslLD
julia> using bslLD
```

Alternatively, type `using bslLD` directly in the REPL: if the package isn't installed in the
active environment yet, Julia offers to install it.

Pick up new releases with `pkg> registry up` followed by `pkg> up`.

**Development:** clone this repository and run `julia --project=.` in it (`pkg> instantiate` on first
use), or `pkg> dev /path/to/bslLD` into another environment. To test against a local PlasmaCore.jl
checkout, `pkg> dev /path/to/PlasmaCore.jl` in the bslLD environment; this only changes the
(gitignored) `Manifest.toml`, and `pkg> free PlasmaCore` returns to the registered release.

To enable GPU execution, load CUDA before using the package:

```julia
using CUDA, bslLD
bslLD.use_cuda!()
```

## Quick Start

```julia
using bslLD

# 1D2v phase space: x ∈ [0, 4π], vx,vy ∈ [-6, 6], background B along z
grid    = bslLD.Grid([0.0, -6.0, -6.0], [4π, 6.0, 6.0], [128, 32, 32], 1, 1.0, 3)
simTime = bslLD.SimulationTime(0.01, 10.0)

initFuncv(v) = exp(-v^2 / 2) / sqrt(2π)
f = bslLD.Distribution(grid, 1e-4; initFuncv = initFuncv)

while bslLD.continue_advection(simTime, true)
    bslLD.advectX!(f, grid, bslLD.substep(simTime, grid, 0, 1 / 2))
    rho = bslLD.compute_density(f, grid)
    sol = bslLD.solve_fields(bslLD.Moments(rho), grid, bslLD.PoissonSolver())
    bslLD.advectV!(f, grid, bslLD.substep(simTime, grid, 0, 1), sol.E)
    bslLD.advectX!(f, grid, bslLD.substep(simTime, grid, 1 / 2, 1))
    bslLD.advance!(simTime, grid)
end
```

`substep(simTime, grid, a, b; at = (a + b) / 2)` is the part from a·dt to b·dt of the step, with the reference gyro-phase at
`at`·dt (default: the middle). Any splitting is written with it, for every species on a Cartesian grid: the X–V–X step above
uses the defaults; a V–X–V step that kicks with the fields at its ends takes `at = 0` and `at = 1` for the kicks. A `FullDK`
species also needs `advectExB!` for its E×B push and `apply_filters!(sp, dt)` after the last streaming. `simTime` itself is not changed until
`advance!`; passed directly to an advector it is the whole step at the phase of its start (first order with gyration).

### Interpolation method

`advectX!`/`advectV!` take a `method` keyword, by default the `method` of the species (`Kinetic(grid; method)`). `advectX!`
without a direction advects all x axes; with `Fourier` and two or more x axes that is one FFT over all of them, equal
to the sweeps along each axis to round-off, faster, and with a buffer of one slice of `f` (`chunks` has no effect there).

- `Fourier(; chunks = 1)` (default): spectral shift, exact for periodic data. `chunks = n` runs each sweep on at most `n`
  chunks along the longest other axis of the same kind, with a complex work buffer of one chunk instead of the size of `f` (two copies of
  `f` less at `n = 8`, somewhat slower on small arrays); the result is the same to round-off.
- `Lagrange(W)`: centred Lagrange stencil of even width `W ≥ 2`; required for `Mirror()` boundaries.

```julia
bslLD.advectX!(f, grid, simTime; method = bslLD.Lagrange(24))
bslLD.advectV!(f, grid, simTime, sol.E; method = bslLD.Lagrange(24))
```

Wider stencils damp short wavelengths less: over 200 steps the amplitude retained at `kh = 0.5π` is
0.03 for `W = 8`, 0.85 for `W = 16` and 0.99 for `W = 24`.

### E×B push

`exb_rk4!(f, phi, grid, dt; dealias = Padded())` advances ∂f/∂t = {f, φ/B₀} (φ frozen) by classical RK4.
`Padded(; chunks = 8)` uses the 3/2-padded bracket, which has no aliasing and keeps all modes, in at most `chunks` chunks along
the last velocity axis (the buffers of one chunk, about 6.5 copies of `f` at `chunks = 1`; same result to round-off).
`Collocation()` forms the bracket on the grid, which aliases.

The advection runs on the active backend (see [Backend Selection](#backend-selection)) and does not
synchronise the device; synchronise before timing it. Buffers are cached per distribution;
`bslLD.release_advection_buffers!(f)` frees them once `f` is no longer advected.

### Velocity-axis directions

`advectX!`/`advectV!` take `vdirs`, a tuple with the physical direction (1–3) of each velocity axis; the
default is `(1, …, NV)`. A drift-kinetic grid with one velocity axis along B (`Bdir = 2`) streams with
`vdirs = (2,)`:

```julia
bslLD.advectX!(f, grid, simTime, 2; vdirs = (2,))
```

`vdirs` must hold `NV` distinct directions in 1:3 (a tuple, so that it reaches the GPU kernels); anything
else raises an `ArgumentError`. It combines with `method` and the boundaries of the species.

### Boundary conditions

The boundaries belong to the model: `Kinetic` and `FullDK` take `boundary`, one per x direction (or one for all directions;
default `Periodic()`), and every operation takes them from the species. Velocity axes are periodic.

```julia
P, lag = bslLD.Periodic(), bslLD.Lagrange(8)
ions = bslLD.Species(bslLD.Kinetic(grid; boundary = (bslLD.Mirror(), P), method = lag); q = 1.0, m = 1.0)   # 2 x axes
ions = bslLD.Species(bslLD.Kinetic(grid; boundary = (bslLD.PointMirror(), P, P)); q = 1.0, m = 1.0)         # 3 x axes
bslLD.advectX!(ions, grid, simTime)      # all directions, each with its boundary
bslLD.advectX!(ions, grid, simTime, 1)   # one direction
```

`Mirror()`: a specular wall at the first and last grid node of the axis.

- At the wall, particles are reflected with the velocity components the reflection reverses: with
  `B` along `grid.Bdir`, a wall perpendicular to `B` reverses both gyration-plane velocities, a wall
  along `B` the field-aligned one. The wall nodes are symmetrised, `f(x_b, v) == f(x_b, R v)`.
- Mass is conserved to roundoff in the reflecting-domain norm (half weight on the two wall nodes);
  the plain sum over grid points drifts at `O(Δx²)`.
- `Mirror()` needs a `Lagrange` method, velocity axes symmetric about zero (those that the wall reverses), and shifts that
  do not reach beyond the opposite wall. All three are checked.

`PointMirror()`: walls at the first and last x1 node with the image `(x1, x2, v⊥) → (2x_w − x1, −x2, −v⊥)`, the rotation by
π about the wall line around `b̂ = x̂3`.

- It is a symmetry of the magnetised dynamics: this half box has the point-symmetric states of the periodic box of twice
  the length. All arrays (f, moments, φ, E, profiles) are on the half box; the doubled box is internal.
- On x1 only, with all other directions periodic (at least x2), `b̂ = x̂3`, and v⊥ axes symmetric about zero. x2 is
  reflected about its first node.
- Free streaming is exact with `Fourier()` (three velocity axes). `Lagrange(W)` interpolates.
- Supported by the charge-form step (below) and by `FullDK`. The other field solvers are periodic: `init_fields` refuses
  species with walls, but `solve_fields` sees only the moments, not the boundaries, and takes a half box as periodic.
- Sums over x1 (particle numbers, energies) need weight 1/2 on the two wall nodes.

Since 0.6.0 `advectX!` and `advectV!` have no `boundary` keyword: replace `advectX!(f, …; boundary = Mirror())` by the
`boundary` of the model (`Kinetic(…; boundary)`, or `Distribution(…; boundary, method)`).

#### Grid for a mirror domain

`Grid` excludes the upper bound `etaMax` from x-axes (the periodic convention) and includes it in
v-axes. For walls (`Mirror()` or `PointMirror()`) at `0` and `Lx` on the `N` nodes `0, Δx, …, Lx`, pass `etaMax = Lx + Δx` with
`Δx = Lx/(N-1)`:

```julia
Lx, N = 2pi, 65                         # N nodes including both walls
dx    = Lx / (N - 1)
grid  = bslLD.Grid([0.0, -vmax, -vmax], [Lx + dx, vmax, vmax], [N, Nv, Nv], 1)
# grid.xaxes[1] == 0:dx:Lx; velocity axes have Nv + 1 nodes, symmetric about 0
```

#### Field solve on a mirror domain

The spectral field solvers assume periodic `x`. `AdiabaticSolver` takes a boundary per spatial axis:
`Mirror()` axes are differentiated by a centred finite difference of even `order` with ghosts
mirrored about the walls (so `E = 0` there), `Periodic()` axes spectrally.

```julia
solver = bslLD.AdiabaticSolver((bslLD.Mirror(), bslLD.Periodic()); order = 8)   # x mirror, y periodic
sol = bslLD.solve_fields(bslLD.Moments(rho), grid, solver)
```

## Field Solvers

All solvers implement the `AbstractFieldSolver` interface via `solve_fields` / `solve_fields!`, which takes a `Moments` struct and returns a `FieldSolution` holding the updated `E` and `B` vector fields.

### Electrostatic solvers

| Solver | Equation solved | Required moments |
|--------|----------------|-----------------|
| `PoissonSolver(factor=1.0)` | $-\nabla^2\phi = \text{factor}\cdot\rho$, $\mathbf{E}=-\nabla\phi$ | `rho` |
| `AdiabaticSolver(boundaries = (); order = 8)` | $\mathbf{E} = -\nabla\rho$ (adiabatic electrons, no Poisson inversion); `Mirror()` axes by finite differences of `order` | `rho` |

Both are FFT-based and support arbitrary 1D/2D periodic domains. A 2/3-rule dealiasing filter is applied.

```julia
sol = bslLD.solve_fields(bslLD.Moments(rho), grid, bslLD.PoissonSolver())
Ex  = sol.E[1]   # ScalarField
```

### Electrostatic charge form (implicit E×B)

`step_es_charge_form!(species, sol, grid, solver, simTime; damping_rate, corrections)` advances kinetic species and one
drift-kinetic species by an X–C–X step with quasineutrality, including the polarisation density of the drift species,
imposed at t^{n+1}. The E×B response of the drift species is in the stage operator (implicit), which removes the
fast-wave limit on Δt. x1 may carry an arbitrary profile n₀(x1). The fields are periodic, or have point-mirror walls along x1:
the solver takes the boundaries from the species, which must agree (`Mirror()` is refused).

```julia
el   = bslLD.Species(bslLD.FullDK(grid, ne; T_e = 1.0, Nv = 64); q = -1.0, m = 1 / 3670)   # RK4 E×B push, 3/2-padded
ions = bslLD.Species(bslLD.Kinetic(grid; method = bslLD.Fourier(; chunks = 8)); q = 1.0, m = 1.0)   # f = 0; chunked sweeps: less memory
ions.data .= bslLD.backend_array(f0)
solver = bslLD.ESChargeForm()                                     # defaults: production values (see below)
sol = bslLD.init_fields((ions, el), grid, solver)                 # φ, E from quasineutrality; B = b0 b̂
simTime = bslLD.SimulationTime(dt, T)
while bslLD.continue_advection(simTime)
    bslLD.step_es_charge_form!((ions, el), sol, grid, solver, simTime; damping_rate = 0.5)   # θ = 1/2 + κΔt
    bslLD.advance!(simTime, grid)                                 # t and the reference gyro-phase
end
```

`init_fields(species, grid, solver; E, B)` also starts the electromagnetic solvers, from the given initial `E` and `B`.

- `FullDK`: full-f drift-kinetic species on its own 1V grid (v∥ in units of 1/√m), x-dependent T_e, optional v∥ and k_y filters.
- `ESChargeForm`, defaults = production values: the stage operator with n(x1, x2, x3) is solved by GMRES (Krylov.jl) on the
  device to `rtol = 1e-6`, preconditioned with the x1-averaged operators, rebuilt every `precondition_every = 50` steps;
  `ion_response = :moments` with `ion_moment_order = 5` (the ion density from velocity moments; `:push`: trial push),
  `adiabatic = (n, T)` (Boltzmann ions), `background` (fixed charge).
- `step_es_charge_form!(…; merge_free = true)` fuses the free streamings of this step and the next (faster) and leaves the ion f
  half a free step ahead: use it only on steps after which f is not read (`merge_free = !output`). φ, E and the electrons are at
  t^{n+1} in any case, and the last step of `simTime` is never merged. Only ions with the method `Fourier` are merged.
- Walls: `boundary = (PointMirror(), Periodic(), Periodic())` on both `Kinetic` and `FullDK` (see Boundary conditions).
- Runs on the backend of the field arrays (CPU, CUDA, AMDGPU).

### Darwin / hybrid-kinetic (EM, low-frequency)

The Darwin model retains electromagnetic effects while filtering out light waves by neglecting the transverse displacement current. Two variants are provided for kinetic-ion / fluid-electron plasmas, parametrised by $\beta_i$ (ion plasma beta) and $\mu = m_e/m_i$ (mass ratio).

| Solver | Description | Required moments |
|--------|-------------|-----------------|
| `EMSolverDKPol(β_i, μ)` | Darwin-Kinetic **with** polarisation-drift correction. Implicit $\mathbf{E}_\perp$ update via a $2\times2$ linear system per Fourier mode; Helmholtz solve for $E_\parallel$. Staggered Faraday for $\mathbf{B}$. | `rho`, `J` (⊥ current), `Pi_diff` (anisotropic pressure) |
| `EMSolverDKNoPol(β_i, μ)` | Darwin-Kinetic **without** polarisation drift. Fully spectral $3\times3$ Cramer solve per Fourier mode; simultaneous Faraday update. | `rho`, `J`, `Pi_diff` |

Both solvers use `solve_fields!(sol, moments, grid, solver, dt)` (in-place, stores result in `sol.Enew`):

```julia
solver  = bslLD.EMSolverDKPol(beta_i, mu)
sol     = bslLD.FieldSolution(E0, B0)
moments = bslLD.Moments(rho, J_perp, Pi_diff)

bslLD.solve_fields!(sol, moments, grid, solver, dt)
sol.E .= sol.Enew   # commit the update
```

The moments `J` and `Pi_diff` are computed from the kinetic distribution:

```julia
rho    = bslLD.compute_density(f, grid)           # the moments stay on the device of f
J_perp = bslLD.compute_current(f, grid, phase)
Pi     = bslLD.compute_momentum_tensor(f, grid, phase)
```

`phase` is the reference gyro-phase φ = b0 t of a particle with m = q = 1, one for all species: `simTime.phase`, advanced by
`advance!(simTime, grid)`. A species of mass m and charge q rotates by (q/m) φ.

A cold-ion fluid alternative (`ColdIonFluid`) is also provided for linear benchmarking without a kinetic distribution.

### Vacuum Maxwell

| Solver | Description | Moments |
|--------|-------------|---------|
| `EMSolverVacuum(; c, ϵ0, μ0)` | Full Maxwell equations in vacuum, Crank–Nicolson time stepping (unconditionally stable, no CFL constraint on $\Delta t$). Supports 1D/2D domains with 2 or 3 field components. | ignored |

```julia
params = bslLD.VacuumMaxwellParams(c=1.0, ϵ0=1.0, μ0=1.0)
solver = bslLD.EMSolverVacuum(; c=params.c, ϵ0=params.ϵ0, μ0=params.μ0)
bslLD.solve_fields!(sol, moments, grid, solver, dt)
```

Diagnostic helpers: `bslLD.electromagnetic_energy(E, B; params)` and `bslLD.maxwell_constraints(E, B, grid)` ($\nabla\cdot\mathbf{E}$, $\nabla\cdot\mathbf{B}$).

## Physical Models

| Model | Configuration | Field solver | Example notebook |
|-------|--------------|-------------|-----------------|
| Vlasov–Poisson (electrostatic) | 1D1v or 1D2v | `PoissonSolver` | `landau_damping`, `ibw` |
| Ion Bernstein Waves | 1D2v + background $B_0$ | `PoissonSolver` (with gyration) | `ibw` |
| Darwin hybrid-kinetic | 1D2v + background $B_0$ | `EMSolverDKPol` / `EMSolverDKNoPol` | `em_cases` |
| E×B drift verification | 1D2v + external $E$, $B$ | none (imposed fields) | `exb_test` |
| Vacuum EM wave propagation | 1D or 2D | `EMSolverVacuum` | `solve_maxwell` |

## Project Structure

```
bslLD/
├── src/
│   ├── bslLD.jl                       # module entry point, backend management
│   ├── core/
│   │   ├── grid.jl                    # Grid (Cart/Polar), axes
│   │   ├── time.jl                    # SimulationTime, advance!, continue_advection
│   │   ├── indexing.jl                # multi-dim index helpers
│   │   └── fields.jl                  # ScalarField, VectorField, MatrixField
│   ├── kinetics/
│   │   ├── initialization.jl          # Distribution(...) initial conditions
│   │   ├── moments.jl                 # compute_density/current/momentum tensor, moments_at
│   │   ├── moment_response.jl         # moment responses of a distribution
│   │   ├── exbBracketCart.jl          # E×B bracket (Cartesian)
│   │   ├── interpolation.jl           # arbitrary-order Lagrange weights (uniform grid)
│   │   ├── boundaries.jl              # PointMirror, boundaries of a model, extension to the doubled box
│   │   ├── species.jl                 # Species (mass, charge, model), Kinetic
│   │   ├── advectorCart.jl            # BSL advection (Cartesian, KernelAbstractions)
│   │   ├── advectorFused.jl           # streaming over all x axes in one FFT (advectX! without a direction, merge_free)
│   │   └── advectorPolar.jl           # BSL advection (polar coordinates)
│   ├── maxwell/
│   │   ├── differential_operators.jl  # spectral grad, curl, div
│   │   ├── spectral.jl                # FFT helpers, wavenumbers
│   │   ├── field_solver.jl            # AbstractFieldSolver, Moments, FieldSolution
│   │   ├── solvers_electrostatic.jl   # PoissonSolver, AdiabaticSolver
│   │   ├── solvers_vacuum.jl          # EMSolverVacuum, VacuumMaxwellParams
│   │   ├── solvers_hybrid.jl          # EMSolverDKPol, EMSolverDKNoPol
│   │   ├── cold_plasma.jl             # ColdIonFluid for linear EM benchmarks
│   │   ├── dk_full.jl                 # FullDK: full-f drift-kinetic species
│   │   ├── es_charge_form.jl          # ESChargeForm, step_es_charge_form!
│   │   ├── es_moment_predictor.jl     # ion density from velocity moments (ion_response = :moments)
│   │   └── species_coupling.jl        # response classes (Magnetised, Drift) of a species
│   ├── time_stepping.jl               # substep, advance!, save_state/restore_state!
│   └── execution.jl                   # use_cpu!, use_cuda!, backend switching
├── examples/                          # Jupyter notebooks (landau_damping, ibw, em_cases, …)
└── test/                              # Unit tests
```

## Dependencies

**Required** (declared in `src/`):

| Package | Purpose |
|---------|---------|
| `FFTW.jl` | Fast Fourier transforms for spectral field solves and advection |
| `AbstractFFTs.jl` | GPU-portable FFT interface |
| `KernelAbstractions.jl` | CPU/GPU kernel abstraction for advection loops |
| `Adapt.jl` | Array transfer between CPU and GPU |
| `Dierckx.jl` | Spline interpolation for BSL back-tracing |
| `StaticArrays.jl` | Fixed-size arrays in hot loops |
| `ProgressMeter.jl` | Progress bars for long simulations |
| `Krylov.jl` | GMRES of the charge-form stage solves (on the device) |

**Optional / weak dependency:**

| Package | Purpose |
|---------|---------|
| `CUDA.jl` | GPU execution via KernelAbstractions CUDA backend |

**Examples only** (not required by the package itself):

| Package | Purpose |
|---------|---------|
| `CairoMakie.jl` | Plotting in example notebooks |
| `FFTW.jl` | Spectral diagnostics in notebooks (already a core dep) |
| `DSP.jl` | Window functions (Kaiser) for ω–k spectra |

**PlasmaCore.jl status:** this package depends on `PlasmaCore.jl` via a remote git URL declared in `Project.toml`/`Manifest.toml`, not a local vendored copy, even though `PlasmaCore.jl` sits right next to this repo on disk. If full separation between development streams is later required, the recommended approach is to vendor a copy into `vendor/PlasmaCore.jl` within this project and repoint the dependency to that local path.

## Backend Selection

The package defaults to CPU execution. Switch at runtime after loading CUDA:

```julia
using CUDA, bslLD
bslLD.use_cuda!()   # move execution to GPU
bslLD.use_cpu!()    # switch back to CPU
```

The CUDA extension is loaded automatically by Julia's extension mechanism when `CUDA` is in scope; no manual activation is needed.

## Related Projects

- **BSL6D** — full 6D Boltzmann solver this package feeds into

## License

ISC, see [LICENSE](LICENSE). Part of the [BSL6D](https://gitlab.mpcdf.mpg.de/bsl6d/bsl6d) project; authors in [AUTHORS.md](AUTHORS.md).
