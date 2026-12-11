using Test
using bslLD

@testset "bslLD" begin
    include("basics_test.jl")
    include("interpolation_test.jl")
    include("advection_test.jl")
    include("phase_table_test.jl")
    include("memory_chunks_test.jl")
    include("lagrange_sweep_test.jl")
    include("index_test.jl")
    include("differential_operators_test.jl")
    include("solvers_test.jl")
    include("maxwell_test.jl")
    include("exb_bracket_test.jl")
    include("exb_pad_test.jl")
    include("es_charge_form_test.jl")
    include("es_walls_test.jl")
    include("es_moment_predictor_test.jl")
    include("fused_free_test.jl")
    include("point_mirror_test.jl")
    include("point_mirror_fourier_test.jl")
    include("point_mirror_boundary_test.jl")
    include("adiabatic_ions_test.jl")
    include("gpu_test.jl")
    include("backend_test.jl")
end
