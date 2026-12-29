using Random: MersenneTwister

@testset "prune" begin
    # NativeSARSOP.strictly_dominates
    a1 = [1.0, 2.0, 3.0]
    a2 = [1.0, 2.1, 2.9]
    a3 = [0.9, 1.9, 2.9]
    @test !NativeSARSOP.strictly_dominates(a1, a2, 1e-10)
    @test NativeSARSOP.strictly_dominates(a1, a1, 1e-10)
    @test NativeSARSOP.strictly_dominates(a1, a3, 1e-10)

    # NativeSARSOP.intersection_distance
    b = SparseVector([1.0, 0.0])
    a1 = [1.0, 0.0]
    a2 = [0.0, 1.0]
    @test isapprox(NativeSARSOP.intersection_distance(a1, a2, b),
        sqrt(0.5^2 + 0.5^2), atol=1e-10)

    b = SparseVector([0.5, 0.5])
    @test isapprox(NativeSARSOP.intersection_distance(a1, a2, b), 0.0, atol=1e-10)
end

# Reference for `prune_strictly_dominated!`: compare every pair, ignoring earlier passes.
# If two vectors dominate each other, the newer (later) one wins.
function strict_survivors(Γ, eps=1e-10)
    dominates(i, j) = JSOP.strictly_dominates(Γ[i], Γ[j], eps)
    loses_to(j, i) = i != j && dominates(i, j) && (i > j || !dominates(j, i))
    return [j for j in eachindex(Γ) if !any(i -> loses_to(j, i), eachindex(Γ))]
end

@testset "incremental strict pruning" begin
    # Each vector gets a unique action so that copies can be told apart
    function add!(tree, αs...)
        for α in αs
            push!(tree.Γ, JSOP.AlphaVec(collect(Float64, α), length(tree.Γ) + 1))
        end
    end
    function tree_with(αs...)
        tree = SARSOPTree(TigerPOMDP())
        empty!(tree.Γ)
        add!(tree, αs...)
        return tree
    end
    ids(tree) = [α.action for α in tree.Γ]
    checked(tree) = tree.prune_data.n_strict_checked

    @testset "initial vectors are unchecked" begin
        tree = SARSOPTree(TigerPOMDP())
        @test !isempty(tree.Γ)
        @test checked(tree) == 0
    end

    @testset "first call" begin
        tree = tree_with((1, 1), (3, 0), (2, 2), (2, 1), (0, 3))
        JSOP.prune_strictly_dominated!(tree)
        @test ids(tree) == [2, 3, 5]
        @test checked(tree) == 3

        # no new vectors
        JSOP.prune_strictly_dominated!(tree)
        @test ids(tree) == [2, 3, 5]
        @test checked(tree) == 3

        # empty set
        tree = tree_with()
        JSOP.prune_strictly_dominated!(tree)
        @test isempty(tree.Γ)
        @test checked(tree) == 0
    end

    @testset "one new vector" begin
        for (α_new, expected) in (
            (2, 2) => [2, 3],         # new dominates one old vector
            (4, 4) => [3],            # new dominates all old vectors
            (2, 0) => [1, 2],         # old dominates new
            (1, 1) => [2, 3],         # duplicate: newer is kept
            (1 - 1e-11, 1) => [2, 3], # duplicate within eps: newer is kept
            (0, 4) => [1, 2, 3],      # neither dominates
        )
            tree = tree_with((1, 1), (3, 0))
            JSOP.prune_strictly_dominated!(tree)
            @test ids(tree) == [1, 2]
            add!(tree, α_new)
            JSOP.prune_strictly_dominated!(tree)
            @test ids(tree) == expected
            @test checked(tree) == length(expected)
        end
    end

    @testset "random batches match all-pairs pass" begin
        rng = MersenneTwister(1)
        for _ in 1:200
            tree = tree_with()
            reference = JSOP.AlphaVec{Int}[]
            id = 0
            for _ in 1:6
                for _ in 1:rand(rng, 0:8)
                    # small integers give plenty of duplicates and dominated vectors
                    α = JSOP.AlphaVec(Float64.(rand(rng, 0:6, 4)), id += 1)
                    push!(tree.Γ, α)
                    push!(reference, α)
                end
                JSOP.prune_strictly_dominated!(tree)
                reference = reference[strict_survivors(reference)]
                @test ids(tree) == [α.action for α in reference]
                @test checked(tree) == length(tree.Γ)
            end
        end
    end

    # Within the tolerance, dominance is not transitive: A dominates C and C dominates B, but A does
    # not dominate B. Survivors may depend on order, but not on which pairs were already checked.
    @testset "near-tolerance vectors" begin
        eps = 1e-10
        A, B, C = [0.0, 4.0] * eps, [1.6, 0.0] * eps, [0.8, 2.0] * eps
        @test JSOP.strictly_dominates(A, C, eps)
        @test JSOP.strictly_dominates(C, B, eps)
        @test !JSOP.strictly_dominates(A, B, eps)

        for (order, expected) in ((A, B, C) => [1, 2], (B, A, C) => [2])
            tree = tree_with(order...)
            JSOP.prune_strictly_dominated!(tree)
            @test ids(tree) == expected

            # same result when C arrives after the others were checked
            tree = tree_with(order[1:2]...)
            JSOP.prune_strictly_dominated!(tree)
            @test checked(tree) == 2
            add!(tree, order[3])
            JSOP.prune_strictly_dominated!(tree)
            @test ids(tree) == expected
        end

        rng = MersenneTwister(1)
        matches_full_pass = true
        none_dominated = true
        for _ in 1:500
            tree = tree_with()
            for _ in 1:4
                add!(tree, (rand(rng, 0:20, 2) * 0.2eps for _ in 1:rand(rng, 1:4))...)
                full = deepcopy(tree)
                full.prune_data.n_strict_checked = 0
                JSOP.prune_strictly_dominated!(tree)
                JSOP.prune_strictly_dominated!(full)
                matches_full_pass &= tree.Γ == full.Γ
                none_dominated &= length(strict_survivors(tree.Γ)) == length(tree.Γ)
            end
        end
        @test matches_full_pass
        @test none_dominated
    end

    @testset "count after prune_alpha!" begin
        tree = tree_with((10, 0), (4, 4), (0, 10))
        JSOP.prune_strictly_dominated!(tree)
        @test checked(tree) == 3

        # Vectors 2 (checked) and 4 (unchecked) are removed at the root belief [0.5, 0.5]
        add!(tree, (3.9, 4.05), (0, 10))
        JSOP.prune_alpha!(tree, 0.1)
        @test ids(tree) == [1, 3, 5]
        @test checked(tree) == 2

        # The unchecked duplicate must still be compared with the older copy
        JSOP.prune_strictly_dominated!(tree)
        @test ids(tree) == [1, 5]
        @test checked(tree) == 2
    end

    @testset "corner vectors" begin
        # The only active belief is the root [0.5, 0.5]
        function survivors(αs...)
            tree = tree_with(αs...)
            JSOP.prune_strictly_dominated!(tree)
            JSOP.prune_alpha!(tree, 0.1)
            @test checked(tree) == length(tree.Γ)
            return ids(tree)
        end

        # The best vector at each corner is kept, but not one that is best nowhere
        @test survivors((4, 4), (5, 0), (0, 5), (4.5, 1)) == [1, 2, 3]

        # One vector can be the best at both a corner and an active belief
        @test survivors((5, 4), (4.5, 0), (0, 5)) == [1, 3]

        # Ties go to a vector that is already kept, in either order
        @test JSOP.mark_corner_vectors!(BitVector([0, 1]), [[5, 0], [5, 4]]) == [0, 1]
        @test JSOP.mark_corner_vectors!(BitVector([1, 0]), [[5, 4], [5, 0]]) == [1, 0]
        # Tied vectors that are not kept yet add only one vector
        @test count(JSOP.mark_corner_vectors!(falses(3), [[5, 5], [5, 5], [5, 5]])) == 1
    end

    @testset "pruning never lowers corner values" begin
        corner_values(tree) = [maximum(α[s] for α in tree.Γ) for s in states(tree)]
        # Without corner protection, pruning loses corner values in both of these
        rocksample = RockSamplePOMDP(map_size=(4, 4), rocks_positions=[(4, 4), (2, 4), (4, 3)])
        for pomdp in (BabyPOMDP(), rocksample)
            solver = SARSOPSolver(
                delta=0.0,
                init_lower=JSOP.BlindLowerBound(bel_res=1e-2, max_time=Inf),
                init_upper=JSOP.FastInformedBound(bel_res=1e-2, max_time=Inf),
            )
            tree = SARSOPTree(solver, pomdp)
            never_lower = true
            n_alpha_prunes = 0
            for _ in 1:15
                JSOP.sample!(solver, tree)
                JSOP.backup!(tree)
                before = corner_values(tree)
                # `prune!` does this first, and it can bring Γ back under the threshold
                JSOP.prune_strictly_dominated!(tree)
                n_alpha_prunes += JSOP.should_prune_alphas(tree)
                JSOP.prune!(solver, tree)
                never_lower &= all(corner_values(tree) .>= before .- 1e-9)
            end
            @test n_alpha_prunes > 0
            @test never_lower
        end
    end

    @testset "solver matches all-pairs pass" begin
        function run_solver(prune_step!, pomdp, n_iter)
            # No time limits, so that both runs start from the same bounds
            solver = SARSOPSolver(
                init_lower=JSOP.BlindLowerBound(bel_res=1e-2, max_time=Inf),
                init_upper=JSOP.FastInformedBound(bel_res=1e-2, max_time=Inf),
            )
            tree = SARSOPTree(solver, pomdp)
            for _ in 1:n_iter
                JSOP.sample!(solver, tree)
                JSOP.backup!(tree)
                prune_step!(solver, tree)
            end
            return tree
        end

        n_alpha_prunes = 0
        function full_prune!(solver, tree)
            JSOP.prune!(tree)
            keepat!(tree.Γ, strict_survivors(tree.Γ))
            if JSOP.should_prune_alphas(tree)
                # Not using the count here, so keep it from affecting the reference
                tree.prune_data.n_strict_checked = 0
                JSOP.prune_alpha!(tree, solver.delta)
                n_alpha_prunes += 1
            end
        end

        for (pomdp, n_iter) in ((TigerPOMDP(), 15), (BabyPOMDP(), 15), (RockSamplePOMDP(), 30))
            incremental = run_solver(JSOP.prune!, pomdp, n_iter)
            n_alpha_prunes = 0
            full = run_solver(full_prune!, pomdp, n_iter)
            @test n_alpha_prunes > 0
            @test incremental.V_lower[1] == full.V_lower[1]
            @test incremental.V_upper[1] == full.V_upper[1]
            @test length(incremental.Γ) == length(full.Γ)
            @test incremental.Γ == full.Γ
            @test checked(incremental) == length(incremental.Γ)
        end
    end
end
