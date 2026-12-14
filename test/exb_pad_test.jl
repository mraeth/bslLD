# 3/2-padded E×B bracket (exb_bracket_padded!, exb_rk4!(…; dealias = :pad)).
using LinearAlgebra: norm

@testset "3/2-padded E×B bracket" begin
    L1, L2, N1, N2 = 100.0, 60.0, 16, 12
    x = collect(range(0, L1; length = N1 + 1))[1:N1]
    y = collect(range(0, L2; length = N2 + 1))[1:N2]
    kn(N, L) = (k = collect(2π .* bslLD.fftfreq(N, N / L)); iseven(N) && (k[N÷2+1] = 0); k)
    k1, k2 = kn(N1, L1), kn(N2, L2)
    # fields with modes up to |m| < N/2 (no Nyquist): their product reaches 2N/2 − 2 > N/2, so collocation aliases
    modes(N) = 1:(N÷2-1)
    function field(c, s)
        a = zeros(N1, N2)
        for (i, m1) in enumerate(modes(N1)), (j, m2) in enumerate(modes(N2))
            a .+=
                c * cos(i + s * j) / (1 + i + j) .*
                cos.(2π * m1 .* x ./ L1 .+ s * i .+ 2π * m2 .* y' ./ L2 .+ 0.7j)
        end
        return a
    end
    f, g = field(1.0, 0.3), field(0.5, 1.1)

    @testset "exact for the kept modes (4× oversampled reference)" begin
        # reference: the same derivatives on a 4× finer grid (no aliasing), product there, truncated to |m| < N/2
        M1, M2 = 4N1, 4N2
        up(a) =
            real(bslLD.ifft(bslLD._pad12(bslLD.fft(complex(a)), M1, M2))) .*
            (M1 * M2 / (N1 * N2))
        d(a, K) = real(bslLD.ifft(im .* K .* bslLD.fft(complex(a))))
        K1, K2 = reshape(k1, :, 1), reshape(k2, 1, :)
        h = up(d(f, K1)) .* up(d(g, K2)) .- up(d(g, K1)) .* up(d(f, K2))
        ref = real(
            bslLD.ifft(
                bslLD._trunc12(bslLD.fft(complex(h)), N1, N2) ./ (M1 * M2 / (N1 * N2)),
            ),
        )
        out = bslLD.exb_bracket_padded!(similar(f), f, g, k1, k2)
        @test norm(out .- ref) / norm(ref) < 1e-12
        col = d(f, K1) .* d(g, K2) .- d(g, K1) .* d(f, K2)          # collocation: aliased
        @test norm(col .- ref) / norm(ref) > 1e-3
    end

    @testset "skew-symmetry" begin
        out = bslLD.exb_bracket_padded!(similar(f), f, g, k1, k2)
        @test abs(sum(f .* out)) / (norm(f) * norm(out)) < 1e-13
        @test abs(sum(out)) / norm(out) < 1e-13
    end

    @testset "plan-held buffers = exb_bracket_padded! (with a velocity axis), whole and in batches" begin
        grid = bslLD.Grid([0.0, 0.0, -1.0], [L1, L2, 1.0], [N1, N2, 6], 2, 1.0, 3)
        sp = bslLD.Distribution(grid, 0.01)
        nv = size(sp.dist.data, 3)                       # N + 1 velocity nodes
        fv =
            cat((c .* f for c = 1:nv)...; dims = 3) .+
            reshape(collect(1:nv) .* 0.1, 1, 1, :) .* g
        sp.dist.data .= bslLD.backend_array(fv)
        b = bslLD.exb_bracket_padded!(similar(fv), fv, g, k1, k2)
        for batches in (1, 4)
            P = bslLD._get_pad_plan(sp.dist, grid, batches)
            g1, g2 = bslLD._padded_gradient(g, k1, k2, P.M)
            a = bslLD._exb_bracket_padded!(similar(fv), fv, g1, g2, P)
            @test norm(a .- b) / norm(b) < 1e-13
        end
        bslLD.release_advection_buffers!(sp.dist)
    end

    @testset "padded RK4 push conserves mass; dealias accepts false and :pad only" begin
        grid = bslLD.Grid([0.0, 0.0, -1.0], [L1, L2, 1.0], [N1, N2, 4], 2, 1.0, 3)
        sp = bslLD.Distribution(grid, 0.01)
        sp.dist.data .= bslLD.backend_array(
            1 .+ 0.3 .* cat((c .* f for c = 1:size(sp.dist.data, 3))...; dims = 3),
        )
        φ = bslLD.ScalarField(0.05 .* g)
        m0, f0 = sum(sp.dist.data), copy(sp.dist.data)
        foreach(_ -> bslLD.exb_rk4!(sp.dist, φ, grid, 20.0; dealias = :pad), 1:5)
        @test norm(sp.dist.data .- f0) / norm(f0) > 1e-3
        @test abs(sum(sp.dist.data) - m0) / m0 < 1e-13
        @test_throws ArgumentError bslLD.exb_rk4!(sp.dist, φ, grid, 1.0; dealias = true)
        @test_throws ArgumentError bslLD.exb_rk4!(
            sp.dist,
            φ,
            grid,
            1.0;
            dealias = :truncate,
        )
        bslLD.release_advection_buffers!(sp.dist)
    end
end
