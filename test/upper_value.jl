using Random: MersenneTwister

@testset "upper bound interpolation" begin
    # Reference for `upper_value`: interpolate from every sampled belief, in full
    function full_upper_value(tree, b)
        V_corner = JSOP.dot(b, tree.Vs_upper)
        v̂_min = Inf
        for b_idx in tree.real
            (tree.b_pruned[b_idx] || tree.is_terminal[b_idx]) && continue
            b_real = tree.b[b_idx]
            ϕ = JSOP.min_ratio(b, b_real)
            v̂_min = min(v̂_min, V_corner + ϕ * (tree.V_upper[b_idx] - JSOP.dot(b_real, tree.Vs_upper)))
        end
        return v̂_min
    end
    matches(tree, b) = JSOP.upper_value(tree, b) === full_upper_value(tree, b)

    @testset "early stop" begin
        x, y = sparsevec([1, 2, 3], [0.4, 0.2, 0.1]), sparsevec([1, 2, 3], [0.5, 0.5, 0.5])
        @test JSOP.min_ratio(x, y) == 0.2
        @test JSOP.min_ratio(<(0.5), x, y) == 0.4
        @test JSOP.min_ratio(<(0.1), x, y) == 0.2
        # y has a state that x does not
        @test JSOP.min_ratio(sparsevec([1], [1.0], 3), y) == 0.0
    end

    # A tree with chosen sampled beliefs. Two states with a corner value of 10 each.
    function tree_with(points...)
        tree = SARSOPTree(TigerPOMDP())
        tree.Vs_upper .= 10.0
        empty!(tree.real)
        empty!(tree.real_data)
        tree.last_best_real[] = 1
        for (i, (b, V)) in enumerate(points)
            tree.b[i] = sparse(Float64.(b))
            tree.V_upper[i] = V
            tree.b_pruned[i] = false
            tree.is_terminal[i] = false
            JSOP.add_real!(tree, i)
        end
        return tree
    end

    @testset "chosen beliefs" begin
        tree = tree_with([0.5, 0.5] => 6.0, [1.0, 0.0] => 9.0, [0.2, 0.8] => 8.0)
        @test JSOP.upper_value(tree, sparse([0.5, 0.5])) == 6.0
        @test JSOP.upper_value(tree, [0.5, 0.5]) == 6.0 # dense
        @test JSOP.upper_value(tree, sparse([1.0, 0.0])) == 9.0
        @test tree.last_best_real[] == 2

        # the last best belief is pruned
        tree.b_pruned[2] = true
        @test JSOP.upper_value(tree, sparse([1.0, 0.0])) == 10.0
        tree.b_pruned[1:3] .= true
        @test JSOP.upper_value(tree, sparse([1.0, 0.0])) == Inf

        # values above the corner bound, where a lower ratio gives a lower value
        tree = tree_with([0.5, 0.5] => 12.0, [0.1, 0.9] => 11.0)
        for p in 0:0.1:1
            @test matches(tree, sparse([p, 1 - p]))
        end

        # a sampled belief that sums to less than 1 can have a ratio above 1
        tree = tree_with([0.5, 0.5] => 6.0, [0.4, 0.4] => 4.5)
        @test JSOP.upper_value(tree, sparse([0.5, 0.5])) == full_upper_value(tree, sparse([0.5, 0.5])) < 6.0

        # the sum of these rounds down to 1 in Float32, which must not hide the slightly better belief
        b = Float32[0.2, 0.8]
        tree = tree_with(b => 6.0 + 3e-8, b => 6.0)
        @test matches(tree, sparse(b))
    end

    @testset "random beliefs" begin
        rng = MersenneTwister(1)
        all_match = true
        for _ in 1:200
            tree = SARSOPTree(TigerPOMDP())
            n = 6
            resize!(tree.Vs_upper, n) .= 10 .* rand(rng, n)
            empty!(tree.real)
            empty!(tree.real_data)
            function random_belief()
                b = rand(rng, n) .* (rand(rng, n) .< 0.6)
                b[rand(rng, 1:n)] += 0.1
                return sparse(b ./ sum(b) .* rand(rng, (1.0, 1.0, 0.9)))
            end
            for i in eachindex(tree.b)
                tree.b[i] = random_belief()
                tree.V_upper[i] = JSOP.dot(tree.b[i], tree.Vs_upper) + 4rand(rng) - 3
                tree.b_pruned[i] = rand(rng) < 0.2
                tree.is_terminal[i] = rand(rng) < 0.1
                JSOP.add_real!(tree, i)
            end
            for _ in 1:20
                all_match &= matches(tree, random_belief())
            end
        end
        @test all_match
    end

    @testset "matches full interpolation throughout a solve" begin
        for (pomdp, n_iter) in ((TigerPOMDP(), 15), (BabyPOMDP(), 15), (RockSamplePOMDP(), 30))
            solver = SARSOPSolver(
                init_lower=JSOP.BlindLowerBound(bel_res=1e-2, max_time=Inf),
                init_upper=JSOP.FastInformedBound(bel_res=1e-2, max_time=Inf),
            )
            tree = SARSOPTree(solver, pomdp)
            all_match = true
            for _ in 1:n_iter
                JSOP.sample!(solver, tree)
                all_match &= all(b -> matches(tree, b), tree.b)
                JSOP.backup!(tree)
                JSOP.prune!(solver, tree)
                all_match &= all(b -> matches(tree, b), tree.b)
            end
            @test all_match
            @test length(tree.real_data) == length(tree.real)
        end
    end
end
