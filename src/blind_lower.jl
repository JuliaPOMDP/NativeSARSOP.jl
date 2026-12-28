"""
    BlindLowerBound(; bel_res=1e-3, max_time=1.0, max_iter=typemax(Int))

Initial lower bound from the blind policies "always take action a", with one alpha vector per
action. `SARSOPSolver` uses `bel_res=1e-2` by default.

- `bel_res`: stop updating an action once none of its values change by this much in an iteration.
- `max_time`: time limit in seconds, only checked between iterations.
- `max_iter`: maximum number of iterations.

Each action starts from its own worst case (see `worst_case_alphas`), so no matter when iteration
stops, the result is a valid lower bound that the returned policy achieves.
"""
Base.@kwdef struct BlindLowerBound <: Solver
    max_iter::Int               = typemax(Int)
    max_time::Float64           = 1.
    bel_res::Float64            = 1e-3
    α_tmp::Vector{Float64}      = Float64[]
    residuals::Vector{Float64}  = Float64[]
end

function update!(pomdp::ModifiedSparseTabular, M::BlindLowerBound, Γ, S, A, _)
    residuals = M.residuals
    (;T,R,O) = pomdp
    γ = discount(pomdp)

    for a ∈ A
        # Γ[a] only depends on itself, so converged actions need no more work
        residuals[a] < M.bel_res && continue
        α_a = M.α_tmp
        T_a = T[a]
        nz = nonzeros(T_a)
        rv = rowvals(T_a)
        for s ∈ S
            Vb′ = 0.0
            for idx ∈ nzrange(T_a, s)
                sp = rv[idx]
                p = nz[idx]
                Vb′ += p*Γ[a][sp]
            end
            α_a[s] = R[s,a] + γ*Vb′
        end
        res = bel_res(Γ[a], α_a)
        residuals[a] = res
        copyto!(Γ[a], α_a)
    end
    return Γ
end

"""
    worst_case_alphas(pomdp::ModifiedSparseTabular)

Starting alpha vectors for `BlindLowerBound`.

Each action is bounded on its own: always taking `a` earns at least `min_s R(s,a) / (1-γ)`. States
that can reach a `-Inf` reward by repeating `a` are worth `-Inf`, and are left out of the minimum
for the other states.

Alpha vector `a` must not borrow the value of a safer action, even though that would be a tighter
lower bound: the returned policy takes `a` wherever that vector is the best one, so it would not
earn the value it reports. Starting from `a`'s own worst case, iterating only raises the vector
towards the value of always taking `a`, so the policy earns at least its bound at every iteration.
"""
function worst_case_alphas(pomdp::ModifiedSparseTabular)
    (;R,T) = pomdp
    γ = discount(pomdp)

    return map(actions(pomdp)) do a
        unsafe = reaches_neg_inf(T[a], view(R, :, a))
        r_min = minimum((R[s,a] for s ∈ states(pomdp) if !unsafe[s]); init=Inf)
        map(states(pomdp)) do s
            isterminal(pomdp, s) ? 0.0 : unsafe[s] ? -Inf : r_min/(1 - γ)
        end
    end
end

# states from which following T_a (T_a[sp, s]) can lead to a state where R_a is -Inf
function reaches_neg_inf(T_a, R_a)
    unsafe = R_a .== -Inf
    rv = rowvals(T_a)
    changed = true
    while changed
        changed = false
        for s ∈ eachindex(unsafe)
            if !unsafe[s] && any(idx -> unsafe[rv[idx]], nzrange(T_a, s))
                unsafe[s] = changed = true
            end
        end
    end
    return unsafe
end

function POMDPs.solve(sol::BlindLowerBound, pomdp::ModifiedSparseTabular)
    t0 = time()
    S = ordered_states(pomdp)
    A = ordered_actions(pomdp)
    O = ordered_observations(pomdp)

    Γ = worst_case_alphas(pomdp)
    resize!(sol.α_tmp, length(S))
    residuals = fill!(resize!(sol.residuals, length(A)), Inf)

    iter = 0
    res_criterion = <(sol.bel_res)
    while iter < sol.max_iter && time() - t0 < sol.max_time
        update!(pomdp, sol, Γ, S, A, O)
        iter += 1
        all(res_criterion,residuals) && break
    end

    return AlphaVectorPolicy(pomdp, Γ, A)
end
