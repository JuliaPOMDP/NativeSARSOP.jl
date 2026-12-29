"""
Add a vector to the end of `Γ`, giving it the next `id`
"""
function add_alpha!(tree::SARSOPTree, α, action)
    id = tree.n_alphas_added[] += 1
    push!(tree.Γ, AlphaVec(α, action, id))
end

"""
Find the vector in `Γ` with the largest value at belief `b_idx`, and return it with that value.
The oldest one is chosen if there is a tie.

Only vectors added since the last search from this belief are compared with its previous best,
unless that one has been pruned. The result is always the same as searching all of `Γ`, provided that
`Γ` stays sorted by `id` and that vectors in `Γ` and beliefs in `tree.b` are never modified once added.
"""
function max_alpha_val!(tree::SARSOPTree, b_idx::Int)
    Γ = tree.Γ
    b = tree.b[b_idx]
    last_search = tree.best_alpha[b_idx]

    # Pruning moves vectors, but `Γ` stays sorted by id
    first_with_id(id) = searchsortedfirst(Γ, id; lt=(α, id) -> α.id < id)
    best = first_with_id(last_search.id)
    if best <= length(Γ) && Γ[best].id == last_search.id
        max_val = dot(Γ[best], b)
        first_new = first_with_id(last_search.newest + 1)
    else
        best = 1
        max_val = -Inf
        first_new = 1
    end

    for i in first_new:length(Γ)
        val = dot(Γ[i], b)
        if val > max_val
            best = i
            max_val = val
        end
    end
    tree.best_alpha[b_idx] = BestAlpha(Γ[best].id, last(Γ).id)
    return Γ[best], max_val
end

function backup_a!(α, pomdp::ModifiedSparseTabular, cache::TreeCache, a, Γao)
    γ = discount(pomdp)
    R = @view pomdp.R[:,a]
    T_a = pomdp.T[a]
    Z_a = cache.Oᵀ[a]
    Γa = @view Γao[:,:,a]

    Tnz = nonzeros(T_a)
    Trv = rowvals(T_a)
    Znz = nonzeros(Z_a)
    Zrv = rowvals(Z_a)

    for s ∈ eachindex(α)
        v = 0.0
        for sp_idx ∈ nzrange(T_a, s)
            sp = Trv[sp_idx]
            p = Tnz[sp_idx]
            tmp = 0.0
            for o_idx ∈ nzrange(Z_a, sp)
                o = Zrv[o_idx]
                po = Znz[o_idx]
                tmp += po*Γa[sp, o]
            end
            v += tmp*p
        end
        α[s] = v
    end
    @. α = R + γ*α
end

function backup!(tree, b_idx)
    b = tree.b[b_idx]
    pomdp = tree.pomdp
    γ = discount(tree)
    S = states(tree)
    A = actions(tree)
    O = observations(tree)

    Γao = tree.cache.Γ

    for a ∈ A
        ba_idx = tree.b_children[b_idx][a]
        for o ∈ O
            bp_idx = tree.ba_children[ba_idx][o]
            α, _ = max_alpha_val!(tree, bp_idx)
            Γao[:,o,a] .= α.alpha
        end
    end

    V = -Inf
    α_a = tree.cache.alpha # zeros(Float64, length(S))
    best_α = zeros(Float64, length(S))
    best_action = first(A)

    for a ∈ A
        α_a = backup_a!(α_a, pomdp, tree.cache, a, Γao)
        Qba = dot(α_a, b)
        tree.Qa_lower[b_idx][a] = Qba
        if Qba > V
            V = Qba
            best_α .= α_a
            best_action = a
        end
    end

    add_alpha!(tree, best_α, best_action)
    tree.V_lower[b_idx] = V
end

function backup!(tree)
    for i ∈ reverse(eachindex(tree.sampled))
        backup!(tree, tree.sampled[i])
    end
end
