# The C++ solver always starts from `initialstate`, so this changes where a POMDP starts
struct StartsAt{S,A,O,P<:POMDP{S,A,O},B} <: POMDP{S,A,O}
    pomdp::P
    b0::B
end
POMDPs.initialstate(p::StartsAt) = p.b0
for f in (:states, :actions, :observations, :discount, :transition, :observation, :reward,
          :isterminal, :stateindex, :actionindex, :obsindex)
    @eval POMDPs.$f(p::StartsAt, args...) = POMDPs.$f(p.pomdp, args...)
end

# State 1 is terminal, and the other states pay `r` per step. There is no `initialstate`.
struct NoInitialState <: POMDP{Int,Int,Int}
    r::Float64
end
POMDPs.states(::NoInitialState) = 1:3
POMDPs.actions(::NoInitialState) = 1:2
POMDPs.observations(::NoInitialState) = 1:2
POMDPs.stateindex(::NoInitialState, s::Int) = s
POMDPs.actionindex(::NoInitialState, a::Int) = a
POMDPs.obsindex(::NoInitialState, o::Int) = o
POMDPs.discount(::NoInitialState) = 0.9
POMDPs.isterminal(::NoInitialState, s::Int) = s == 1
POMDPs.transition(::NoInitialState, s::Int, a::Int) = SparseCat([s, 5 - s], [0.8, 0.2])
POMDPs.observation(::NoInitialState, a::Int, sp::Int) =
    SparseCat([1, 2], sp == 2 ? [0.8, 0.2] : [0.3, 0.7])
POMDPs.reward(p::NoInitialState, s::Int, a::Int) = a + 1 == s ? p.r : p.r / 2

@testset "root beliefs" begin
    # Solves here should stop on `precision`. The time limit is only a backstop, because CI can be
    # more than 10 times slower than a local run.
    quiet(; kwargs...) = SARSOPSolver(; verbose=false, max_time=300.0, kwargs...)
    root_vectors(tree) = [Vector(tree.b[r]) for r in tree.roots]

    tiger = TigerPOMDP()
    S = ordered_states(tiger)
    dist(p) = SparseCat(S, [p, 1 - p])

    @testset "accepted forms" begin
        roots(root_belief) = root_vectors(SARSOPTree(quiet(; root_belief), tiger))
        b = [0.2, 0.8]

        @test root_vectors(SARSOPTree(quiet(), tiger)) == [[0.5, 0.5]]
        @test roots(dist(0.2)) == [b]
        @test roots(b) == [b]
        @test roots(sparse(b)) == [b]
        @test roots(DiscreteBelief(tiger, b)) == [b]
        @test roots(pomdp -> dist(0.2)) == [b]

        both = [b, [0.7, 0.3]]
        @test roots([dist(0.2), dist(0.7)]) ≈ both
        @test roots((dist(0.2), dist(0.7))) ≈ both
        @test roots(both) == both
        @test roots(pomdp -> [dist(0.2), [0.7, 0.3]]) ≈ both
    end

    @testset "invalid beliefs" begin
        for bad in ([0.5, 0.4], [1.5, -0.5], [NaN, 1.0], [1.0], [0.2, 0.3, 0.5],
                    SparseCat(S, [0.5, 0.4]), [], [[0.5, 0.5], [0.5, 0.4]])
            @test_throws ArgumentError SARSOPTree(quiet(; root_belief=bad), tiger)
        end
    end

    @testset "initialstate is not needed with explicit roots" begin
        pomdp = NoInitialState(1.0)
        for root_belief in ([0.0, 0.5, 0.5], [[0.0, 0.5, 0.5], [0.0, 1.0, 0.0]], p -> [0.0, 0.5, 0.5])
            _, info = solve_info(quiet(; root_belief, precision=0.1), pomdp)
            @test JSOP.root_diff(info.tree) <= 0.1
        end
    end

    @testset "beliefs are normalized" begin
        tree = SARSOPTree(quiet(root_belief=[1.0, 0.00025, 0.00025]), NoInitialState(1.0))
        @test sum(tree.b[1]) ≈ 1 atol=1e-12
        @test JSOP.root_diff(tree) >= 0
    end

    @testset "nearly terminal roots" begin
        for r in (1e9, -1e9), p in (5e-9, 5e-13), use_binning in (true, false)
            pomdp = NoInitialState(r)
            root_belief = [1 - 2p, p, p]
            tree = SARSOPTree(quiet(; root_belief, use_binning), pomdp)
            @test !tree.is_terminal[1]
            precision = 0.5 * 2p * abs(r)
            _, info = solve_info(quiet(; root_belief, use_binning, precision), pomdp)
            bounds = only(info.root_bounds)
            @test 0 <= bounds.upper - bounds.lower <= 1.001 * precision
            # The terminal state adds nothing, so this is a scaled version of the root without it
            _, live = solve_info(quiet(; root_belief=[0.0, 0.5, 0.5], precision=precision / 2p), pomdp)
            live_bounds = only(live.root_bounds)
            @test bounds.lower <= 2p * live_bounds.upper + 0.001 * precision
            @test bounds.upper >= 2p * live_bounds.lower - 0.001 * precision
        end
    end

    @testset "one root matches C++ SARSOP" begin
        cpp = SARSOP.SARSOPSolver(precision=1e-3, verbose=false)
        for pomdp in (tiger, BabyPOMDP()), p in (0.1, 0.9)
            b = SparseCat(ordered_states(pomdp), [p, 1 - p])
            policy, info = solve_info(quiet(root_belief=b), pomdp)
            expected = value(solve(cpp, StartsAt(pomdp, b)), [p, 1 - p])
            @test only(info.root_bounds).lower ≈ expected atol=2e-3
            @test value(policy, [p, 1 - p]) ≈ expected atol=2e-3
        end
    end

    @testset "many roots" begin
        ps = 0.05:0.1:0.95
        for use_binning in (true, false)
            policy, info = solve_info(quiet(; root_belief=dist.(ps), use_binning), tiger)
            tree = info.tree
            @test JSOP.root_diff(tree) <= 1e-3
            @test length(info.root_bounds) == length(ps)
            @test !any(tree.b_pruned[tree.roots])
            for (p, bounds) in zip(ps, info.root_bounds)
                alone = only(solve_info(quiet(root_belief=dist(p)), tiger)[2].root_bounds)
                # Bounds from both solves contain the optimal value, so they must overlap
                @test bounds.lower <= alone.upper + 1e-8
                @test alone.lower <= bounds.upper + 1e-8
                @test bounds.upper - bounds.lower <= 1e-3 + 1e-8
                @test value(policy, [p, 1 - p]) ≈ bounds.lower
            end
        end
    end

    @testset "RockSample: $name" for name in ("rock beliefs", "start positions")
        pomdp = RockSamplePOMDP()
        rocks = vec(collect(Iterators.product(ntuple(_ -> (false, true), 3)...)))
        rock_belief(pos, p_good) = SparseCat(
            [RSState{3}(RSPos(pos), r) for r in rocks],
            [prod(ifelse.(r, p_good, 1 .- p_good)) for r in rocks]
        )
        roots = if name == "rock beliefs"
            [rock_belief((1, 1), p) for p in ((0.2, 0.2, 0.2), (0.8, 0.2, 0.2), (0.8, 0.8, 0.8))]
        else
            [rock_belief(pos, (0.5, 0.5, 0.5)) for pos in ((1, 1), (3, 5), (5, 3))]
        end

        precision = 0.3
        policy, info = solve_info(quiet(; root_belief=roots, precision), pomdp)
        @test JSOP.root_diff(info.tree) <= precision
        default = solve(quiet(; precision), pomdp)
        cpp = SARSOP.SARSOPSolver(; precision, verbose=false)

        gains = map(roots, info.root_bounds) do root, bounds
            b = JSOP._initialize_belief(pomdp, root)
            shared = value(policy, b)
            @test shared ≈ bounds.lower
            # Both are within `precision` of optimal at this root
            @test shared ≈ value(solve(cpp, StartsAt(pomdp, root)), b) atol=precision + 1e-6
            # No policy can beat the upper bound, including the one solved from initialstate
            @test value(default, b) <= bounds.upper + 1e-8
            @test shared >= value(default, b) - precision - 1e-8
            shared - value(default, b)
        end
        # Away from the usual start, the initialstate policy has a much lower value
        name == "start positions" && @test maximum(gains) > 1
    end

    @testset "sampling picks the widest root" begin
        sol = quiet(root_belief=dist.([0.5, 0.01, 0.3]), max_steps=5)
        tree = SARSOPTree(sol, tiger)
        for _ in 1:20
            root = JSOP.select_root!(tree)
            @test JSOP.root_diff(tree, root) == JSOP.root_diff(tree)
            JSOP.sample!(sol, tree)
            @test first(tree.sampled) in tree.roots
            JSOP.backup!(tree)
            JSOP.prune!(sol, tree)
        end
    end

    @testset "verbose output" begin
        output(root_belief) = @capture_out solve(
            SARSOPSolver(; root_belief, max_time=300.0), tiger)
        header(text) = split(split(text, "\n")[2])

        single = output(dist(0.5))
        @test !occursin("Root", single)
        @test !occursin("Final gaps", single)

        several = output(dist.([0.5, 0.01, 0.3]))
        @test header(several) == [header(single)[1:2]; "Root"; header(single)[3:end]]
        rows = [split(l) for l in split(several, "\n") if occursin(r"^ \d", l)]
        @test all(r -> r[3] in ("1", "2", "3"), rows)
        @test length(unique(getindex.(rows, 3))) > 1

        # Gaps are 0.3, 0.1, 0.4, 0.2, so the order from best to worst is 2, 4, 1, 3
        bounds = [(lower=1.0, upper=1.0 + gap) for gap in (0.3, 0.1, 0.4, 0.2)]
        summary(bounds) = [split(l)[1:2] for l in
            split(@capture_out(JSOP.log_root_summary(bounds)), "\n")
            if occursin(r"^ (Best|Median|Worst)", l)]
        @test summary(bounds) == [["Best", "2"], ["Median", "4"], ["Worst", "3"]]
        @test summary(bounds[1:3]) == [["Best", "2"], ["Median", "1"], ["Worst", "3"]]
        @test summary(bounds[1:2]) == [["Best", "2"], ["Worst", "1"]]
    end

    @testset "terminal and duplicate roots" begin
        pomdp = RockSamplePOMDP()
        b0 = initialstate(pomdp)
        done = Deterministic(pomdp.terminal_state)
        _, info = solve_info(quiet(root_belief=[done, b0, b0], precision=1e-2), pomdp)
        @test info.root_bounds[1] == (lower=0.0, upper=0.0)
        @test all(b -> b.upper - b.lower <= 1e-2 + 1e-8, info.root_bounds)
        @test info.root_bounds[2].lower ≈ info.root_bounds[3].lower
    end
end
