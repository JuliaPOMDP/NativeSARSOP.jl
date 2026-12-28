"""
    BlindLowerBound(; bel_res=1e-3, max_time=1.0, max_iter=typemax(Int))

Initial lower bound from the blind policies "always take action a", with one alpha vector per
action. `SARSOPSolver` uses `bel_res=1e-2` by default.

- `bel_res`: stop updating an action once none of its values change by this much in an iteration.
- `max_time`: time limit in seconds, only checked between iterations.
- `max_iter`: maximum number of iterations.

Iteration starts from a worst-case value (see `worst_case_alphas`), so the result is a valid
lower bound no matter when it stops.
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

Always taking the action with the best worst-case reward earns at least
`max_a min_s R(s,a) / (1-γ)`. After `k` iterations from this value, alpha vector `a` is a lower
bound on taking `a` for `k` steps and that safest action from then on, which is a policy that can
actually be followed.

If every action has a reward of `-Inf` in some state there is no such action. Each action is then
bounded on its own: `-Inf` in states that can reach a `-Inf` reward by repeating the action, and
otherwise its worst reward over the remaining states, forever.
"""
function worst_case_alphas(pomdp::ModifiedSparseTabular)
    (;R,T) = pomdp
    γ = discount(pomdp)

    r_safe = maximum(minimum(view(R, :, a)) for a ∈ actions(pomdp))
    Γ = if isfinite(r_safe)
        [fill(r_safe/(1 - γ), n_states(pomdp)) for _ ∈ actions(pomdp)]
    else
        map(actions(pomdp)) do a
            unsafe = reaches_neg_inf(T[a], view(R, :, a))
            r_min = minimum((R[s,a] for s ∈ states(pomdp) if !unsafe[s]); init=Inf)
            [unsafe[s] ? -Inf : r_min/(1 - γ) for s ∈ states(pomdp)]
        end
    end
    for α ∈ Γ, s ∈ states(pomdp)
        isterminal(pomdp, s) && (α[s] = 0.0)
    end
    return Γ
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
