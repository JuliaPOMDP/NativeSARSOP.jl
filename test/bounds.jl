# The initial bounds must be valid no matter when their solvers stop. Stopping early is
# simulated with `max_iter` or `max_time=0` so results do not depend on machine speed.

const BOUND_ITERS = (0, 1, 2, 3, 5, 10)
const BOUND_ATOL = 1e-6

# T[a][s, sp], R[s, a], O[a][sp, o]. By default there is a single, uninformative observation.
function tabular(T, R; terminal=Int[], γ=0.95, O=[ones(size(R, 1), 1) for _ in T])
    ns = size(R, 1)
    return JSOP.ModifiedSparseTabular(
        [sparse(permutedims(float.(Ta))) for Ta in T], float.(R), [sparse(float.(Oa)) for Oa in O],
        sparsevec(terminal, trues(length(terminal)), ns), sparsevec([1], [1.0], ns), γ
    )
end

# exact value of always taking action a, from (I - γT)V = R
function blind_value(m, a)
    ns = size(m.R, 1)
    return (sparse(1:ns, 1:ns, 1.0) - m.discount * permutedims(m.T[a])) \ m.R[:, a]
end

# value when the state is fully observable: no POMDP policy can do better
function mdp_value(m)
    V = zeros(size(m.R, 1))
    while true
        Q = reduce(hcat, [m.R[:, a] .+ m.discount .* (permutedims(m.T[a]) * V) for a in eachindex(m.T)])
        V′ = vec(maximum(Q, dims=2))
        maximum(abs, V′ - V) < 1e-10 && return V′
        V = V′
    end
end

corner_values(policy) = reduce((x, y) -> max.(x, y), policy.alphas)
is_upper(U, V) = all(U .>= V .- BOUND_ATOL)
is_lower(L, V) = all(L .<= V .+ BOUND_ATOL)

fib(m; kwargs...) = corner_values(solve(JSOP.FastInformedBound(; max_time=Inf, kwargs...), m))
blind(m; kwargs...) = corner_values(solve(JSOP.BlindLowerBound(; max_time=Inf, kwargs...), m))

# With one action and exact solutions, both bounds must bracket the value in every state.
const SINGLE_ACTION_PROBLEMS = [
    # reward of 1 forever
    "positive reward" => tabular([[1;;]], [1;;]),
    # a one-time reward for exiting, two steps away
    "exit reward" => tabular([[0 1 0; 0 0 1; 0 0 1]], [0; 10; 0;;]; terminal=[3]),
    # a penalty that is further away than one step
    "distant hazard" => tabular([[0 1 0 0; 0 0 1 0; 0 0 0 1; 0 0 0 1]], [0; 0; 0; -10;;]),
    # both successors are equally bad, each with probability 0.5
    "split hazard" => tabular([[0 0.5 0.5; 0 1 0; 0 0 1]], [0; -10; -10;;]),
    # reaches the hazard slowly, so bounds converge geometrically
    "slow hazard" => tabular([[0.9 0.1 0; 0 0 1; 0 0 1]], [0; 0; -10;;]),
    # only negative rewards, but the terminal state is worth 0
    "negative reward, terminal" => tabular([[0 1; 0 1]], [-1; 0;;]; terminal=[2]),
]

bounds_rocksample() = RockSamplePOMDP(
    map_size=(5, 5), rocks_positions=[(1, 1), (3, 3), (4, 4), (2, 4), (5, 2)]
)

@testset "Initial Bounds" begin
    @testset "upper bound valid when stopped early: $name" for (name, m) in SINGLE_ACTION_PROBLEMS
        V = blind_value(m, 1)
        @testset "max_iter=$k" for k in BOUND_ITERS
            @test is_upper(fib(m; max_iter=k), V)
        end
        @testset "bel_res=1e-2" begin
            @test is_upper(fib(m; bel_res=1e-2), V)
        end
    end

    @testset "lower bound valid when stopped early: $name" for (name, m) in SINGLE_ACTION_PROBLEMS
        V = blind_value(m, 1)
        @testset "max_iter=$k" for k in BOUND_ITERS
            @test is_lower(blind(m; max_iter=k), V)
        end
        @testset "bel_res=1e-2" begin
            @test is_lower(blind(m; bel_res=1e-2), V)
        end
    end

    @testset "$name" for (name, pomdp) in [
        "Tiger" => TigerPOMDP(), "Baby" => BabyPOMDP(), "RockSample" => bounds_rocksample()
    ]
        m = JSOP.ModifiedSparseTabular(pomdp)
        achievable = reduce((x, y) -> max.(x, y), [blind_value(m, a) for a in eachindex(m.T)])
        unbeatable = mdp_value(m)
        @testset "max_iter=$k" for k in BOUND_ITERS
            @test is_upper(fib(m; max_iter=k), achievable)
            @test is_lower(blind(m; max_iter=k), unbeatable)
        end
        # tight tolerances still converge to the same place
        @test isapprox(blind(m; bel_res=1e-9), achievable; atol=1e-6)
        @test all(fib(m; bel_res=1e-9) .<= unbeatable .+ BOUND_ATOL)
    end

    # https://github.com/JuliaPOMDP/NativeSARSOP.jl/issues/26
    @testset "one state, reward 1, value 20" begin
        m = tabular([[1;;]], [1;;])
        # starting from 0 approaches 20 from below, so any finite stop is too low
        @test only(fib(m; init_value=0.0, max_iter=1)) ≈ 1.0
        @test only(fib(m; init_value=0.0, max_iter=10)) < 8.1
        @test only(fib(m; init_value=0.0, bel_res=1e-2)) < 19.9
        # the default must not
        @test only(fib(m; max_iter=1)) >= 20 - BOUND_ATOL
        @test only(fib(m; max_iter=10)) >= 20 - BOUND_ATOL
        @test only(fib(m; bel_res=1e-2)) >= 20 - BOUND_ATOL
        # a finite start that is an upper bound is also safe
        @test only(fib(m; init_value=25.0, max_iter=10)) >= 20 - BOUND_ATOL
    end

    @testset "init_value options" begin
        for (_, m) in SINGLE_ACTION_PROBLEMS, init_value in (:mdp, Inf), k in BOUND_ITERS
            @test is_upper(fib(m; init_value, max_iter=k), blind_value(m, 1))
        end

        m = JSOP.ModifiedSparseTabular(bounds_rocksample())
        r_max = maximum(m.R)
        @test JSOP.FastInformedBound().init_value === :mdp
        @test isapprox(fib(m; init_value=:mdp, max_iter=0), mdp_value(m); atol=1e-6)
        @test all(fib(m; init_value=Inf, max_iter=0) .≈ r_max / (1 - m.discount))
        @test all(==(7), fib(m; init_value=7, max_iter=0))
        # every valid start converges to the same bound
        @test isapprox(fib(m; init_value=Inf, bel_res=1e-9), fib(m; bel_res=1e-9); atol=1e-6)
        @test_throws ArgumentError fib(m; init_value=:unknown)
    end

    @testset "-Inf rewards" begin
        # Action 2 is best in state 1 but not allowed in state 2. The state is observed, so
        # the POMDP value is the MDP value: [10.5, 9.5].
        T = [0.5 0.5; 0.5 0.5]
        m = tabular([T, T], [0 1; 0 -Inf]; O=[[1 0; 0 1], [1 0; 0 1]])
        @testset "upper, max_iter=$k" for k in (BOUND_ITERS..., 1000)
            @test is_upper(fib(m; max_iter=k), [10.5, 9.5])
        end

        # Each action is disallowed somewhere, so no action has a finite worst case.
        T = [1 0; 0 1]
        m = tabular([T, T], [1 -Inf; -Inf 1])
        for k in BOUND_ITERS
            L = blind(m; max_iter=k)
            @test all(isfinite, L)
            @test is_lower(L, [20.0, 20.0])
        end

        # State 1 only reaches the disallowed state 3 after two steps.
        m = tabular([[0 1 0; 0 0 1; 0 0 1]], [1; 1; -Inf;;])
        for k in BOUND_ITERS
            @test all(==(-Inf), blind(m; max_iter=k))
        end
    end

    # A slow machine fits fewer iterations into the time limit. That may loosen the starting
    # bounds but must not make them wrong. `max_time=0` is the slowest possible machine.
    # https://github.com/JuliaPOMDP/NativeSARSOP.jl/issues/27
    @testset "starting bounds valid on slow machines" begin
        pomdp = RockSamplePOMDP(
            map_size=(7, 7),
            rocks_positions=[(1, 1), (3, 3), (4, 4), (2, 4), (5, 2), (6, 6), (7, 3), (1, 6)]
        )
        m = JSOP.ModifiedSparseTabular(pomdp)
        U = fib(m; init_value=Inf, bel_res=1e-2) # from r_max/(1-γ), run to convergence
        limits = [(; max_time=0.0), (; max_time=Inf, max_iter=1), (; max_time=Inf, max_iter=10)]
        @testset "$limit" for limit in limits
            # FIB only tightens, so stopping sooner can't give a smaller value (up to bel_res)
            upper = JSOP.FastInformedBound(; bel_res=1e-2, limit...)
            lower = JSOP.BlindLowerBound(; bel_res=1e-2, limit...)
            @test all(corner_values(solve(upper, m)) .>= U .- 0.2)
            tree = JSOP.SARSOPTree(SARSOPSolver(init_lower=lower, init_upper=upper), pomdp)
            @test JSOP.root_diff(tree) >= -BOUND_ATOL
        end
    end

    @testset "solvers can be reused" begin
        ms = [last(SINGLE_ACTION_PROBLEMS[i]) for i in (1, 5, 3)]
        lower = JSOP.BlindLowerBound(max_time=Inf, bel_res=1e-9)
        upper = JSOP.FastInformedBound(max_time=Inf, bel_res=1e-9)
        for m in [ms; ms]
            @test isapprox(corner_values(solve(lower, m)), blind_value(m, 1); atol=1e-6)
            @test isapprox(corner_values(solve(upper, m)), blind_value(m, 1); atol=1e-6)
        end
    end

    # https://github.com/JuliaPOMDP/NativeSARSOP.jl/issues/27
    @testset "SARSOP bounds never cross" begin
        pomdp = bounds_rocksample()
        for k in (2, 3, 5)
            solver = SARSOPSolver(
                max_steps=20, max_time=Inf, verbose=false,
                init_lower=JSOP.BlindLowerBound(max_iter=k, max_time=Inf),
                init_upper=JSOP.FastInformedBound(max_iter=k, max_time=Inf)
            )
            _, info = solve_info(solver, pomdp)
            @test JSOP.root_diff(info.tree) >= -BOUND_ATOL
            # the optimal value from the initial belief is between 20.59 and 21.81
            @test info.tree.V_lower[1] <= 21.81
            @test info.tree.V_upper[1] >= 20.59
        end
    end
end
