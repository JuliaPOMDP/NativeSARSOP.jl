# The initial bounds must be valid no matter when their solvers stop. Stopping early is
# simulated with `max_iter` or `max_time=0` so results do not depend on machine speed.

const BOUND_ITERS = (0, 1, 3, 10)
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

# value of following a policy when the state is fully observable
function followed_value(m, policy)
    ns = size(m.R, 1)
    acts = [action(policy, sparsevec([s], [1.0], ns)) for s in 1:ns]
    T = reduce(hcat, [m.T[acts[s]][:, s] for s in 1:ns])
    R = [m.R[s, acts[s]] for s in 1:ns]
    return (sparse(1:ns, 1:ns, 1.0) - m.discount * permutedims(T)) \ R
end

corner_values(policy) = reduce((x, y) -> max.(x, y), policy.alphas)
is_upper(U, V) = all(U .>= V .- BOUND_ATOL)
is_lower(L, V) = all(L .<= V .+ BOUND_ATOL)

fib(m; kwargs...) = corner_values(solve(JSOP.FastInformedBound(; max_time=Inf, kwargs...), m))
blind(m; kwargs...) = corner_values(solve(JSOP.BlindLowerBound(; max_time=Inf, kwargs...), m))

# Single-action problems, where the exact value of every state is known. An upper bound can only
# start too low if there are positive rewards, and a lower bound too high if there are penalties
# (or rewards) that are not collected forever.
const EXIT_REWARD = tabular([[0 1 0; 0 0 1; 0 0 1]], [0; 10; 0;;]; terminal=[3])
const UPPER_PROBLEMS = [
    "reward forever" => tabular([[1;;]], [1;;]),
    "one-time reward" => EXIT_REWARD,
]
const LOWER_PROBLEMS = [
    "one-time reward" => EXIT_REWARD,
    # a penalty that is further away than one step
    "distant hazard" => tabular([[0 1 0 0; 0 0 1 0; 0 0 0 1; 0 0 0 1]], [0; 0; 0; -10;;]),
    # both successors are equally bad, each with probability 0.5
    "split hazard" => tabular([[0 0.5 0.5; 0 1 0; 0 0 1]], [0; -10; -10;;]),
    # reaches the hazard slowly, so bounds converge geometrically
    "slow hazard" => tabular([[0.9 0.1 0; 0 0 1; 0 0 1]], [0; 0; -10;;]),
]

@testset "Initial Bounds" begin
    # https://github.com/JuliaPOMDP/NativeSARSOP.jl/issues/26
    @testset "upper bound valid when stopped early: $name, $init_value" for
            (name, m) in UPPER_PROBLEMS, init_value in (:mdp, Inf)
        V = blind_value(m, 1)
        for k in BOUND_ITERS
            @test is_upper(fib(m; init_value, max_iter=k), V)
        end
        @test is_upper(fib(m; init_value, bel_res=1e-2), V)
    end

    @testset "lower bound valid when stopped early: $name" for (name, m) in LOWER_PROBLEMS
        V = blind_value(m, 1)
        for k in BOUND_ITERS
            @test is_lower(blind(m; max_iter=k), V)
        end
        @test is_lower(blind(m; bel_res=1e-2), V)
    end

    @testset "$name" for (name, pomdp) in [
        "Baby" => BabyPOMDP(),
        "RockSample" => RockSamplePOMDP(
            map_size=(5, 5), rocks_positions=[(1, 1), (3, 3), (4, 4), (2, 4), (5, 2)]
        )
    ]
        m = JSOP.ModifiedSparseTabular(pomdp)
        achievable = reduce((x, y) -> max.(x, y), [blind_value(m, a) for a in eachindex(m.T)])
        unbeatable = mdp_value(m)
        for k in BOUND_ITERS
            @test is_upper(fib(m; max_iter=k), achievable)
            @test is_lower(blind(m; max_iter=k), unbeatable)
        end
        # run to convergence, the bounds are also tight
        @test isapprox(blind(m; bel_res=1e-9), achievable; atol=1e-6)
        U = fib(m; bel_res=1e-9)
        @test all(U .<= unbeatable .+ BOUND_ATOL)
        @test isapprox(U, fib(m; init_value=Inf, bel_res=1e-9); atol=1e-6)

        @test isapprox(fib(m; init_value=:mdp, max_iter=0), unbeatable; atol=1e-6)
        @test all(fib(m; init_value=Inf, max_iter=0) .≈ maximum(m.R) / (1 - m.discount))
    end

    @testset "init_value arguments" begin
        m = last(first(UPPER_PROBLEMS))
        @test JSOP.FastInformedBound().init_value === :mdp
        @test only(fib(m; init_value=25, max_iter=0)) == 25
        @test_throws ArgumentError fib(m; init_value=:unknown)
    end

    # The bound must be earned by the actions attached to its alpha vectors, not only by some policy.
    @testset "lower bound is achieved by its own policy: $name" for (name, m) in [
        "bad first action" => tabular([[1;;], [1;;]], [-100 1]),
        # Action 1 pays off once, one step before a hazard that only shows up in later iterations.
        # Action 2 always avoids it.
        "reward before hazard" => tabular(
            [[0 1 0; 0 0 1; 0 0 1], [1 0 0; 0 1 0; 0 0 1]], [0 -1; 10 -1; -100 -1];
            O=[[1 0 0; 0 1 0; 0 0 1], [1 0 0; 0 1 0; 0 0 1]]
        ),
    ]
        for k in (0, 1, 2, 3, 10)
            policy = solve(JSOP.BlindLowerBound(; max_time=Inf, max_iter=k), m)
            @test is_lower(corner_values(policy), followed_value(m, policy))
        end
    end

    # The bounds already meet at the start, so the initial policy is returned as is
    @testset "SARSOP returns a policy that achieves its bound" begin
        pomdp = TabularPOMDP(ones(1, 2, 1), [-100.0 1.0], ones(1, 2, 1), 0.95)
        for limit in [(; max_time=0.0), (; max_iter=0)]
            lower = JSOP.BlindLowerBound(; limit...)
            policy = solve(SARSOPSolver(; verbose=false, init_lower=lower), pomdp)
            b = initialstate(pomdp)
            @test action(policy, b) == 2
            @test value(policy, b) ≈ 1 / (1 - 0.95)
        end
    end

    # Validity alone would allow needlessly loose starting values.
    @testset "lower bound starting values" begin
        # the safer action's worst case, not the worst reward overall
        m = tabular([[1;;], [1;;]], [-1 -5])
        @test only(blind(m; max_iter=0)) ≈ -1 / (1 - 0.95)
        # terminal states are worth 0, not the worst case
        m = tabular([[0 1; 0 1]], [-1; 0;;]; terminal=[2])
        @test blind(m; max_iter=0) ≈ [-1 / (1 - 0.95), 0]
    end

    # `max_time=0` stops the MDP solve after a single backup
    @testset "MDP solve out of time" begin
        # after one backup the value is 1, and the remaining error is exactly 19
        @test only(fib(last(first(UPPER_PROBLEMS)); max_time=0.0)) ≈ 20
        # the solve must continue until -Inf has reached every state that leads to it
        m = tabular([[0 1 0; 0 0 1; 0 0 1]], [1; 1; -Inf;;])
        @test all(==(-Inf), fib(m; max_time=0.0))
    end

    @testset "-Inf rewards" begin
        # Action 2 is best in state 1 but not allowed in state 2. The state is observed, so
        # the POMDP value is the MDP value: [10.5, 9.5].
        T = [0.5 0.5; 0.5 0.5]
        m = tabular([T, T], [0 1; 0 -Inf]; O=[[1 0; 0 1], [1 0; 0 1]])
        for k in BOUND_ITERS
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
        @test all(==(-Inf), blind(m; max_iter=0))
    end

    # converged actions are skipped, which must not carry over to the next problem
    @testset "BlindLowerBound can be reused" begin
        lower = JSOP.BlindLowerBound(max_time=Inf, bel_res=1e-9)
        for (_, m) in LOWER_PROBLEMS
            @test isapprox(corner_values(solve(lower, m)), blind_value(m, 1); atol=1e-6)
        end
    end

    # A slow machine fits fewer iterations into the time limits. That may loosen the starting
    # bounds but must not make them wrong or let them cross, which looks like convergence.
    # `max_time=0` is the slowest possible machine.
    # https://github.com/JuliaPOMDP/NativeSARSOP.jl/issues/27
    @testset "SARSOP on a slow machine" begin
        pomdp = RockSamplePOMDP(
            map_size=(7, 7),
            rocks_positions=[(1, 1), (3, 3), (4, 4), (2, 4), (5, 2), (6, 6), (7, 3), (1, 6)]
        )
        U = fib(JSOP.ModifiedSparseTabular(pomdp); bel_res=1e-2)
        @testset "$limit" for limit in [(; max_time=0.0), (; max_time=Inf, max_iter=2)]
            upper = JSOP.FastInformedBound(; bel_res=1e-2, limit...)
            lower = JSOP.BlindLowerBound(; bel_res=1e-2, limit...)
            # FIB only tightens, so stopping sooner can't give a smaller value (up to bel_res)
            @test all(corner_values(solve(upper, JSOP.ModifiedSparseTabular(pomdp))) .>= U .- 0.2)

            solver = SARSOPSolver(
                max_steps=20, max_time=Inf, verbose=false, init_lower=lower, init_upper=upper
            )
            _, info = solve_info(solver, pomdp)
            @test info.iter == 21 # did not stop early
            @test JSOP.root_diff(info.tree) > 0
        end
    end
end
