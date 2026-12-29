# `update!` only visits the observations that can follow each state and action. It must give exactly
# the same bound as the definition of FIB, which sums over all of them.

# One iteration, written directly from the definition. Uses `tabular` from bounds.jl.
function reference_fib_update!(m, Γ)
    ns, na = size(m.R)
    no = size(first(m.O), 2)
    for a in 1:na
        T, O = Matrix(m.T[a]), Matrix(m.O[a])
        Γ[a] = map(1:ns) do s
            isinf(m.R[s, a]) && return -Inf
            m.isterminal[s] && return 0.0
            total = 0.0
            for o in 1:no
                total += maximum(1:na) do a′
                    v = 0.0
                    for sp in 1:ns
                        p = O[sp, o] * T[sp, s]
                        iszero(p) || (v += p * Γ[a′][sp])
                    end
                    v
                end
            end
            m.R[s, a] + m.discount * total
        end
    end
    return Γ
end

function reference_fib(m, iters; kwargs...)
    Γ = JSOP.initial_alphas(JSOP.FastInformedBound(; max_time=Inf, kwargs...), m)
    foreach(_ -> reference_fib_update!(m, Γ), 1:iters)
    return Γ
end

function fib_alphas(m, iters; kwargs...)
    sol = JSOP.FastInformedBound(; max_time=Inf, max_iter=iters, bel_res=0.0, kwargs...)
    return solve(sol, m).alphas
end

# Rows sum to 1, and each has `n_nonzero` nonzero entries
function random_rows(rng, n_rows, n_cols, n_nonzero)
    P = zeros(n_rows, n_cols)
    for row in eachrow(P)
        row[randperm(rng, n_cols)[1:n_nonzero]] .= rand(rng, n_nonzero) .+ 0.01
        row ./= sum(row)
    end
    return P
end

function random_tabular(rng; ns=12, na=3, no=8, n_next=4, n_obs=2, terminal=Int[], inf_rewards=0)
    T = [random_rows(rng, ns, ns, n_next) for _ in 1:na]
    O = [random_rows(rng, ns, no, n_obs) for _ in 1:na]
    R = 10 .* randn(rng, ns, na)
    R[randperm(rng, length(R))[1:inf_rewards]] .= -Inf
    R[terminal, :] .= 0.0
    return tabular(T, R; O, terminal)
end

@testset "FIB update matches its definition" begin
    @testset "random problems: $name" for (name, kwargs) in [
        "one observation per state" => (; n_obs=1),
        "a few observations per state" => (; n_obs=3),
        "every observation possible" => (; n_obs=8),
        "observations that never occur" => (; no=40, n_obs=1),
        "deterministic transitions" => (; n_next=1),
        "terminal states" => (; terminal=[3, 7]),
        "-Inf rewards" => (; inf_rewards=2),
    ]
        rng = MersenneTwister(1)
        for _ in 1:10
            m = random_tabular(rng; kwargs...)
            for init_value in (:mdp, Inf), iters in (1, 2, 10)
                @test fib_alphas(m, iters; init_value) == reference_fib(m, iters; init_value)
            end
        end
    end

    # A probability of 0 can be stored explicitly. It must not turn a value of -Inf into NaN.
    @testset "stored zeros" begin
        m = tabular([[0 1 0; 0 1 0; 0 0 1]], [1; 1; -Inf;;]; O=[[1 0; 1 0; 0 1]])
        T = sparse([2, 3, 2, 3], [1, 1, 2, 3], [1.0, 0.0, 1.0, 1.0], 3, 3) # T[sp, s]
        O = sparse([1, 1, 2, 3], [1, 2, 1, 2], [1.0, 0.0, 1.0, 1.0], 3, 2)
        stored = JSOP.ModifiedSparseTabular([T], m.R, [O], m.isterminal, m.initialstate, m.discount)
        @test nnz(stored.T[1]) > nnz(m.T[1]) && nnz(stored.O[1]) > nnz(m.O[1])
        @test only(fib_alphas(stored, 5)) == only(fib_alphas(m, 5)) == only(reference_fib(m, 5))
        @test only(fib_alphas(stored, 5))[1:2] ≈ [20, 20]
    end

    @testset "$(nameof(typeof(pomdp)))" for pomdp in [TigerPOMDP(), BabyPOMDP(), RockSamplePOMDP(3, 2)]
        m = JSOP.ModifiedSparseTabular(pomdp)
        for iters in (1, 5)
            @test fib_alphas(m, iters) == reference_fib(m, iters)
        end
    end
end
