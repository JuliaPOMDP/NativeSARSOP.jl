@testset "best alpha vector lookups" begin
    # Reference for `max_alpha_val!`: compare every vector, keeping the oldest if there is a tie
    function full_search(Γ, b)
        vals = [JSOP.dot(α, b) for α in Γ]
        i = argmax(vals)
        return Γ[i], vals[i]
    end

    never_searched() = JSOP.BestAlpha(0, 0)
    ids(tree) = [α.id for α in tree.Γ]

    @testset "one belief" begin
        # The root belief is [0.5, 0.5]
        tree = SARSOPTree(TigerPOMDP())
        empty!(tree.Γ)
        tree.n_alphas_added[] = 0
        tree.best_alpha[1] = never_searched()
        add!(α) = JSOP.add_alpha!(tree, collect(Float64, α), 1)
        remove!(id) = deleteat!(tree.Γ, findfirst(==(id), ids(tree)))
        function best_id()
            α, val = JSOP.max_alpha_val!(tree, 1)
            @test (α, val) === full_search(tree.Γ, tree.b[1])
            @test val === JSOP.lower_value(tree, tree.b[1])
            @test val === JSOP.lower_value!(tree, 1)
            @test tree.best_alpha[1] === JSOP.BestAlpha(α.id, last(tree.Γ).id)
            return α.id
        end

        add!((1, 1))
        add!((4, 0))
        add!((0, 4)) # tied with 2
        @test best_id() == 2
        add!((2, 2)) # tied with 2
        @test best_id() == 2

        # an older vector is pruned, so the best one moves
        remove!(1)
        @test best_id() == 2

        # the best vector is pruned, with and without a new vector to compare
        remove!(2)
        @test best_id() == 3
        remove!(3)
        add!((1, 0))
        @test best_id() == 4

        # the newest vector is pruned, and its id is not used again
        remove!(5)
        add!((3, 3))
        @test ids(tree) == [4, 6]
        @test best_id() == 6

        # everything seen so far is pruned
        empty!(tree.Γ)
        add!((0, 0))
        @test best_id() == 7
    end

    fixed_solver(; kwargs...) = SARSOPSolver(;
        # No time limits, so that runs are repeatable
        init_lower=JSOP.BlindLowerBound(bel_res=1e-2, max_time=Inf),
        init_upper=JSOP.FastInformedBound(bel_res=1e-2, max_time=Inf),
        kwargs...
    )
    problems = ((TigerPOMDP(), 15), (BabyPOMDP(), 15), (RockSamplePOMDP(), 30))

    @testset "matches full search throughout a solve" begin
        n_reused = 0
        n_pruned = 0
        pruned_by_strict = pruned_by_alpha = false

        # Search from every belief, then restore the saved results so that the solve is unaffected
        function all_match(tree)
            saved = copy(tree.best_alpha)
            alive = Set(ids(tree))
            n_reused += count(s -> s.id in alive, saved)
            n_pruned += count(s -> s.id != 0 && !(s.id in alive), saved)
            matches = all(eachindex(tree.b)) do b_idx
                JSOP.max_alpha_val!(tree, b_idx) === full_search(tree.Γ, tree.b[b_idx])
            end
            copyto!(tree.best_alpha, saved)
            return matches && issorted(ids(tree)) && allunique(ids(tree))
        end

        for (pomdp, n_iter) in problems
            solver = fixed_solver()
            tree = SARSOPTree(solver, pomdp)
            matches = all_match(tree)
            for _ in 1:n_iter
                JSOP.sample!(solver, tree)
                matches &= all_match(tree)
                for b_idx in reverse(tree.sampled)
                    JSOP.backup!(tree, b_idx)
                end
                matches &= all_match(tree)

                # same steps as `prune!(solver, tree)`
                JSOP.prune!(tree)
                n_Γ = length(tree.Γ)
                JSOP.prune_strictly_dominated!(tree)
                pruned_by_strict |= length(tree.Γ) < n_Γ
                matches &= all_match(tree)
                if JSOP.should_prune_alphas(tree)
                    n_Γ = length(tree.Γ)
                    JSOP.prune_alpha!(tree, solver.delta)
                    pruned_by_alpha |= length(tree.Γ) < n_Γ
                    matches &= all_match(tree)
                end
            end
            @test matches
            @test length(tree.best_alpha) == length(tree.b)
        end
        # The problems above cover both kinds of pruning, and best vectors that were pruned or not
        @test pruned_by_strict
        @test pruned_by_alpha
        @test n_reused > 0
        @test n_pruned > 0
    end

    @testset "solver matches full search" begin
        # `Γ` only changes after a backup, so forgetting earlier searches before sampling and before
        # each backup makes every lookup equivalent to a full search
        forget!(tree) = fill!(tree.best_alpha, never_searched())

        function run_solver(pomdp, n_iter; reuse, use_binning)
            solver = fixed_solver(; use_binning)
            tree = SARSOPTree(solver, pomdp)
            for _ in 1:n_iter
                reuse || forget!(tree)
                JSOP.sample!(solver, tree)
                for b_idx in reverse(tree.sampled)
                    reuse || forget!(tree)
                    JSOP.backup!(tree, b_idx)
                end
                JSOP.prune!(solver, tree)
            end
            return tree
        end

        for (pomdp, n_iter) in problems, use_binning in (true, false)
            reused = run_solver(pomdp, n_iter; reuse=true, use_binning)
            full = run_solver(pomdp, n_iter; reuse=false, use_binning)
            @test reused.V_lower == full.V_lower
            @test reused.V_upper == full.V_upper
            @test ids(reused) == ids(full)
            @test reused.Γ == full.Γ
            @test [α.action for α in reused.Γ] == [α.action for α in full.Γ]
        end
    end
end
