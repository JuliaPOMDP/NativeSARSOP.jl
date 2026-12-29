@inline function should_prune_alphas(tree::SARSOPTree)
    p = (length(tree.Γ) - tree.prune_data.last_Γ_size) / tree.prune_data.last_Γ_size
    return p > tree.prune_data.prune_threshold
end

function prune!(solver::SARSOPSolver, tree::SARSOPTree)
    prune!(tree)
    prune_strictly_dominated!(tree::SARSOPTree)
    if should_prune_alphas(tree)
        prune_alpha!(tree, solver.delta)
    end
end

function pruneSubTreeBa!(tree::SARSOPTree, ba_idx::Int)
    for b_idx in tree.ba_children[ba_idx]
        pruneSubTreeB!(tree, b_idx)
    end
    tree.ba_pruned[ba_idx] = true
end

function pruneSubTreeB!(tree::SARSOPTree, b_idx::Int)
    for ba_idx in tree.b_children[b_idx]
        pruneSubTreeBa!(tree, ba_idx)
    end
    tree.b_pruned[b_idx] = true
end

function prune!(tree::SARSOPTree)
    # For a node b, if upper bound Q(b,a) < lower bound Q(b, a'), prune a
    for b_idx in tree.sampled
        if tree.b_pruned[b_idx]
            break
        else
            Qa_upper = tree.Qa_upper[b_idx]
            Qa_lower = tree.Qa_lower[b_idx]
            b_children = tree.b_children[b_idx]
            max_lower_bound = maximum(Qa_lower)
            all_ba_pruned = true
            for (idx, Qba) ∈ enumerate(Qa_upper)
                ba_idx = b_children[idx]
                if !tree.ba_pruned[ba_idx] && Qba < max_lower_bound
                    pruneSubTreeBa!(tree, ba_idx)
                else
                    all_ba_pruned = false
                end
            end
            all_ba_pruned && (tree.b_pruned[b_idx] = true)
        end
    end
end

function intersection_distance(α1, α2, b)
    dot_sum = 0.0
    I, B = b.nzind, b.nzval
    for _i ∈ eachindex(I)
        i = I[_i]
        dot_sum += (α1[i] - α2[i]) * B[_i]
    end
    s = 0.0
    for i ∈ eachindex(α1, α2)
        s += (α1[i] - α2[i])^2
    end
    return dot_sum / sqrt(s)
end

"""
Mark vectors in `keep` until the best value at every corner belief is covered. At a corner, all
probability is on one state, so a vector's value is its entry for that state. A vector is only
added if it is the best at a corner that no marked vector covers. When vectors tie, the result may
not be the smallest possible set.
"""
function mark_corner_vectors!(keep::BitVector, Γ)
    corner_values = fill(-Inf, length(first(Γ)))
    for α in Γ
        corner_values .= max.(corner_values, α)
    end

    covered = falses(length(corner_values))
    for i in findall(keep)
        covered .|= Γ[i] .== corner_values
    end
    for i in findall(!, keep)
        if any(s -> !covered[s] && Γ[i][s] == corner_values[s], eachindex(covered))
            keep[i] = true
            covered .|= Γ[i] .== corner_values
        end
    end
    return keep
end

"""
Remove vectors that are not useful at any active belief or corner belief. A vector is kept if it is:
  - the best vector at an active belief
  - within `δ` of the best vector at an active belief, measured by `intersection_distance`
  - the best vector at a corner belief
"""
function prune_alpha!(tree::SARSOPTree, δ, eps=0.0)
    Γ = tree.Γ
    B_valid = tree.b[map(!, tree.b_pruned)]

    n_Γ = length(Γ)
    n_B = length(B_valid)

    dominant_indices_bools = falses(n_Γ)
    dominant_vector_indices = Vector{Int}(undef, n_B)

    # First, identify dominant alpha vectors
    for b_idx in 1:n_B
        max_value = -Inf
        max_index = -1
        for i in 1:n_Γ
            value = dot(Γ[i], B_valid[b_idx])
            if value > max_value
                max_value = value
                max_index = i
            end
        end
        dominant_indices_bools[max_index] = true
        dominant_vector_indices[b_idx] = max_index
    end

    non_dominant_indices = findall(!, dominant_indices_bools)
    n_non_dom = length(non_dominant_indices)
    keep_non_dom = falses(n_non_dom)

    for b_idx in 1:n_B
        dom_vec_idx = dominant_vector_indices[b_idx]
        for j in 1:n_non_dom
            non_dom_idx = non_dominant_indices[j]
            if keep_non_dom[j]
                continue
            end
            intx_dist = intersection_distance(Γ[dom_vec_idx], Γ[non_dom_idx], B_valid[b_idx])
            if !isnan(intx_dist) && (intx_dist + eps ≤ δ)
                keep_non_dom[j] = true
            end
        end
    end

    # Corners come last so that ties go to vectors that are kept anyway
    keep = dominant_indices_bools
    keep[non_dominant_indices[keep_non_dom]] .= true
    mark_corner_vectors!(keep, Γ)

    non_dominant_indices = findall(!, keep)
    # Deleting vectors from the already-checked prefix shrinks it
    n_checked = tree.prune_data.n_strict_checked
    tree.prune_data.n_strict_checked -= count(<=(n_checked), non_dominant_indices)
    deleteat!(Γ, non_dominant_indices)
    tree.prune_data.last_Γ_size = length(Γ)
end

function strictly_dominates(α1, α2, eps)
    for ii in 1:length(α1)
        if α1[ii] < α2[ii] - eps
            return false
        end
    end
    return true
end

"""
Remove vectors that are pointwise dominated by another vector (within `eps`). When two
vectors dominate each other, the newer one is kept.

The first `n_strict_checked` vectors survived an earlier pass, so none of them dominates
another. Only pairs involving a vector added since then are compared.

With `eps > 0`, dominance is not transitive: `A` can dominate `C` and `C` dominate `B` without
`A` dominating `B`. Which vectors survive can then depend on their order, and a removed vector may
exceed the survivors by more than `eps`, by up to `eps` for each removal in such a chain. No
survivor ever dominates another, so skipping the checked pairs gives the same result as
comparing all of `Γ` again.
"""
function prune_strictly_dominated!(tree::SARSOPTree, eps=1e-10)
    Γ = tree.Γ
    keep = trues(length(Γ))

    for i in (tree.prune_data.n_strict_checked + 1):length(Γ)
        for j in 1:(i - 1)
            keep[j] || continue
            if strictly_dominates(Γ[i], Γ[j], eps)
                keep[j] = false
            elseif strictly_dominates(Γ[j], Γ[i], eps)
                keep[i] = false
                break
            end
        end
    end

    deleteat!(Γ, findall(!, keep))
    tree.prune_data.n_strict_checked = length(Γ)
end
