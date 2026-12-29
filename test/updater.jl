@testset "updater" begin
    pomdp = TigerPOMDP()
    sparse_pomdp = JSOP.ModifiedSparseTabular(pomdp)
    tree = SARSOPTree(pomdp)
    updater = DiscreteUpdater(pomdp)

    b0 = initialstate(pomdp)
    b0_vec = initialstate(sparse_pomdp)
    for (a_idx,a) ∈ enumerate(ordered_actions(pomdp)), (o_idx,o) ∈ enumerate(ordered_observations(pomdp))
        @test all(update(updater, b0, a, o).b .≈ JSOP.update(sparse_pomdp, b0_vec, a_idx, o_idx))
    end
end

@testset "terminal beliefs" begin
    terminal = sparse([true, false, true])
    for f in (identity, sparse)
        @test JSOP.is_terminal_belief(f([0.4, 0.0, 0.6]), terminal)
        @test !JSOP.is_terminal_belief(f([1.0, 1e-15, 0.0]), terminal)
        @test !JSOP.is_terminal_belief(f([0.0, 1.0, 0.0]), terminal)
    end
    # A zero that is stored explicitly has no probability
    @test JSOP.is_terminal_belief(SparseVector(3, [1, 2], [1.0, 0.0]), terminal)
end
