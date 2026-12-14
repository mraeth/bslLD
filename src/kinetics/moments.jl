function compute_density(
    f::DistributionGrid{DT,NX,NV,NXNV,Cart},
    grid::CartGrid,
) where {DT,NX,NV,NXNV}
    dim = ntuple(i -> NX + i, Val(NV))
    dv = DT(prod(grid.delta[(1+NX):(NX+NV)]))
    return ScalarField(
        reshape(sum(f.data, dims = dim) * dv, ntuple(i -> length(grid.xaxes[i]), Val(NX))),
    )
end

@inline function _moment_setup(
    f::DistributionGrid{DT,NX,NV,NXNV},
    grid::CartGrid,
) where {DT,NX,NV,NXNV}
    vdims = ntuple(i -> NX + i, Val(NV))
    dv = DT(prod(grid.delta[(NX+1):(NX+NV)]))
    xsize = ntuple(i -> length(grid.xaxes[i]), Val(NX))
    return vdims, dv, xsize
end

# Moments Σ_v f w(v) Δv for weight vectors w as one matrix product of f, viewed as (x points) × (v points), with the
# weights (v points) × (moments): no temporary the size of f (`sum(f .* v; dims)` made one per moment). Equal to the
# broadcast sums to round-off (summation order).
_v_weight(v::AbstractVector, d, sv) =
    vec(reshape(v, ntuple(k -> k == d ? length(v) : 1, length(sv))) .* ones(eltype(v), sv))

function _v_moments(f::AbstractArray, NX, W::AbstractMatrix, dv)
    xsize = size(f)[1:NX]
    out = reshape(f, prod(xsize), :) * copyto!(similar(f, eltype(f), size(W)), W)
    out .*= dv
    return [reshape(out[:, j], xsize) for j in axes(W, 2)]
end

function _current_arrays(
    f::DistributionGrid{DT,NX,NV,NXNV,Cart},
    grid::CartGrid,
) where {DT,NX,NV,NXNV}
    dv = _moment_setup(f, grid)[2]
    sv = size(f.data)[(NX+1):end]
    W = reduce(hcat, [_v_weight(collect(DT, grid.vaxes[a]), a, sv) for a = 1:NV])
    return Tuple(_v_moments(f.data, NX, W, dv))
end

function compute_current(
    f::DistributionGrid{DT,NX,NV,NXNV,Cart},
    grid::CartGrid,
) where {DT,NX,NV,NXNV}
    return VectorField(collect(_current_arrays(f, grid)))
end

function compute_current(sp::DistSpecies, grid::CartGrid, phase::Real)
    f = sp.dist
    DT = eltype(f.data)
    J = compute_current(f, grid)
    NV = length(J)
    1 <= NV <= 3 || error("This function expects 1 <= NV <= 3.")
    phi = -electric_acceleration_scale(sp) * phase
    Rot = R(grid.Bdir, phi)
    # Component-wise on the arrays (a host matrix times a VectorField indexes the device arrays by scalar).
    return VectorField([sum(DT(Rot[a, b]) .* J[b].data for b = 1:NV) for a = 1:NV])
end

function _momentum_tensor_arrays(
    f::DistributionGrid{DT,NX,NV,NXNV,Cart},
    grid::CartGrid,
) where {DT,NX,NV,NXNV}
    dv = _moment_setup(f, grid)[2]
    sv = size(f.data)[(NX+1):end]
    w = [_v_weight(collect(DT, grid.vaxes[a]), a, sv) for a = 1:NV]
    pairs = [(a, b) for a = 1:NV for b = a:NV]                 # the tensor is symmetric
    m = _v_moments(f.data, NX, reduce(hcat, [w[a] .* w[b] for (a, b) in pairs]), dv)
    index = Dict(pairs .=> eachindex(pairs))
    return [a <= b ? m[index[(a, b)]] : copy(m[index[(b, a)]]) for a = 1:NV, b = 1:NV]
end

function compute_momentum_tensor(
    f::DistributionGrid{DT,NX,NV,NXNV,Cart},
    grid::CartGrid,
) where {DT,NX,NV,NXNV}
    return MatrixField(_momentum_tensor_arrays(f, grid))
end

function compute_momentum_tensor(sp::DistSpecies, grid::CartGrid, phase::Real)
    f = sp.dist
    DT = eltype(f.data)
    Pi = compute_momentum_tensor(f, grid)
    NV = size(Pi, 1)
    1 <= NV <= 3 || error("This function expects 1 <= NV <= 3.")
    phi = -electric_acceleration_scale(sp) * phase
    Rot = R(grid.Bdir, phi)
    # Rot Pi Rotᵀ component-wise on the arrays (host matrices times fields index device arrays by scalar).
    return MatrixField([
        sum(DT(Rot[a, c] * Rot[b, d]) .* Pi[c, d].data for c = 1:NV, d = 1:NV) for
        a = 1:NV, b = 1:NV
    ])
end

function compute_density(f::DistributionGrid, grid::PolarGrid)
    dim = Tuple(i for i = (length(grid.xaxes)+1):(length(grid.xaxes)+length(grid.vaxes)))
    dv = prod(grid.delta[(1+length(grid.xaxes)):end])
    return ScalarField(
        reshape(
            sum(f.data .* reshape(grid.vaxes[1], 1, :, 1), dims = dim) * dv,
            Tuple([length(axes) for axes in grid.xaxes]),
        ),
    )
end

# Species forwarding — pass through to underlying distribution
compute_density(sp::DistSpecies, grid) = compute_density(sp.dist, grid)
compute_current(sp::DistSpecies, grid) = compute_current(sp.dist, grid)
compute_momentum_tensor(sp::DistSpecies, grid) = compute_momentum_tensor(sp.dist, grid)

# Charge density q n and field-indexed current J (3 components, zero where there is no velocity axis) of a
# kinetic species at gyro-phase `phase`: the physical current is q/√m times the velocity moment of f (velocities
# in units of 1/√m), rotated by the phase. The arrays stay where the distribution is (device arrays on a GPU);
# collect them for host use.
function moments_at(sp::KineticSpecies, grid::CartGrid, phase::Real)
    J = _current_arrays(sp.dist, grid)
    NV = length(J)
    NV <= 3 || error("This function expects 1 <= NV <= 3.")
    Rot = R(grid.Bdir, -electric_acceleration_scale(sp) * phase)
    s = sp.q * thermal_velocity(sp)
    ρ = sp.q .* compute_density(sp.dist, grid).data
    z = zero(ρ)
    T = eltype(ρ)
    return ρ,
    ntuple(d -> d <= NV ? s .* mapreduce(e -> T(Rot[d, e]) .* J[e], +, 1:NV) : z, 3)
end
