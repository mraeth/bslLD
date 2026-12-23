# 3/2-padded E×B bracket (`Padded`, `exb_rk4!(…; dealias = Padded())`) against an independent reference.
using LinearAlgebra: norm

@testset "3/2-padded E×B bracket" begin
    L1, L2, N1, N2 = 100.0, 60.0, 16, 12
    grid = bslLD.Grid([0.0, 0.0, -1.0], [L1, L2, 1.0], [N1, N2, 6], 2, 1.0, 3)
    sp = bslLD.Distribution(grid, 0.01)
    nv = size(sp.dist.data, 3)
    x = collect(range(0, L1; length = N1 + 1))[1:N1]
    y = collect(range(0, L2; length = N2 + 1))[1:N2]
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
    fv =
        cat((c .* f for c = 1:nv)...; dims = 3) .+
        reshape(collect(1:nv) .* 0.1, 1, 1, :) .* g
    sp.dist.data .= bslLD.backend_array(fv)

    # Reference, written from the definition with explicit mode numbers (no helper of the code): the derivatives of f and g
    # (Nyquist wavenumber zero) are placed on a 4× finer grid at their own mode numbers, the products formed there, and the
    # result is projected on the modes |m| < N/2.
    mode(i, N) = i - 1 <= N ÷ 2 ? i - 1 : i - 1 - N
    kept(m, N) = 2abs(m) < N
    wavenumbers(N, L) = [kept(mode(i, N), N) ? 2π * mode(i, N) / L : 0.0 for i = 1:N]
    K1, K2 = reshape(wavenumbers(N1, L1), :, 1), reshape(wavenumbers(N2, L2), 1, :)
    function onto(â, M1, M2)
        Z = zeros(ComplexF64, M1, M2)
        for j = 1:N2, i = 1:N1
            m1, m2 = mode(i, N1), mode(j, N2)
            kept(m1, N1) && kept(m2, N2) && (Z[mod(m1, M1)+1, mod(m2, M2)+1] = â[i, j])
        end
        return Z
    end
    function ref_bracket(f, g)
        M1, M2 = 4N1, 4N2
        sc = M1 * M2 / (N1 * N2)
        up(a, K) = real(bslLD.ifft(onto(im .* K .* bslLD.fft(complex(a)), M1, M2))) .* sc
        h = up(f, K1) .* up(g, K2) .- up(g, K1) .* up(f, K2)
        ĥ = bslLD.fft(complex(h)) ./ sc
        out = zeros(ComplexF64, N1, N2)
        for j = 1:N2, i = 1:N1
            m1, m2 = mode(i, N1), mode(j, N2)
            kept(m1, N1) && kept(m2, N2) && (out[i, j] = ĥ[mod(m1, M1)+1, mod(m2, M2)+1])
        end
        return real(bslLD.ifft(out))
    end

    @testset "plan bracket = reference, whole and in chunks (the last chunk overlaps)" begin
        refs = [ref_bracket(fv[:, :, s], g) for s = 1:nv]
        for nb in (nv, 3, 4)
            P = bslLD._get_pad_plan(sp.dist, grid, nb)
            out =
                bslLD._exb_bracket_padded!(similar(fv), fv, bslLD._padded_gradient(g, P), P)
            @test maximum(norm(out[:, :, s] .- refs[s]) / norm(refs[s]) for s = 1:nv) <
                  1e-12
        end
        # collocation aliases
        d(a, K) = real(bslLD.ifft(im .* K .* bslLD.fft(complex(a))))
        col = d(f, K1) .* d(g, K2) .- d(g, K1) .* d(f, K2)
        @test norm(col .- ref_bracket(f, g)) / norm(ref_bracket(f, g)) > 1e-3
    end

    @testset "skew-symmetry" begin
        P = bslLD._get_pad_plan(sp.dist, grid, nv)
        out = bslLD._exb_bracket_padded!(similar(fv), fv, bslLD._padded_gradient(g, P), P)
        for s = 1:nv
            @test abs(sum(fv[:, :, s] .* out[:, :, s])) /
                  (norm(fv[:, :, s]) * norm(out[:, :, s])) < 1e-13
            @test abs(sum(out[:, :, s])) / norm(out[:, :, s]) < 1e-13
        end
    end

    @testset "padded RK4 push conserves mass; dealias is Collocation or Padded" begin
        sp.dist.data .= bslLD.backend_array(1 .+ 0.3 .* fv)
        φ = bslLD.ScalarField(0.05 .* g)
        m0, f0 = sum(sp.dist.data), copy(sp.dist.data)
        foreach(
            _ -> bslLD.exb_rk4!(sp.dist, φ, grid, 20.0; dealias = bslLD.Padded(chunks = 3)),
            1:5,
        )
        @test norm(sp.dist.data .- f0) / norm(f0) > 1e-3
        @test abs(sum(sp.dist.data) - m0) / m0 < 1e-13
        @test_throws TypeError bslLD.exb_rk4!(sp.dist, φ, grid, 1.0; dealias = :pad)
        @test_throws ArgumentError bslLD.Padded(chunks = 0)
        bslLD.release_advection_buffers!(sp.dist)
    end
end
