"""
    FastInformedBound(; init_value=:mdp, bel_res=1e-3, max_time=1.0, max_iter=typemax(Int))

Fast informed bound (FIB), used as the initial upper bound. `SARSOPSolver` uses `bel_res=1e-2`
by default.

- `init_value`: where the iteration starts.
  - `:mdp`: the Q-values of the fully observable MDP.
  - `Inf`: `r_max/(1-γ)` in every state. Looser than `:mdp`, but needs no MDP solve.
  - a finite number: that number in every state.
- `bel_res`: stop once no value changes by this much in an iteration.
- `max_time`: time limit in seconds for the FIB iterations. With `:mdp`, the MDP solve that comes
  first has its own limit of the same length, so the total can be about twice `max_time`.
- `max_iter`: maximum number of FIB iterations. Does not limit the MDP solve.

Time limits are only checked between iterations, so one slow iteration can exceed them.

`:mdp` and `Inf` start from an upper bound and iterating only tightens it, so the result is valid
no matter when it stops. With a finite number, that is only guaranteed if the number is itself an
upper bound on the value of every state.
"""
Base.@kwdef struct FastInformedBound <: Solver
    max_iter::Int               = typemax(Int)
    max_time::Float64           = 1.
    bel_res::Float64            = 1e-3
    init_value::Union{Symbol,Real} = :mdp
    α_tmp::Vector{Float64}      = Float64[]
    residuals::Vector{Float64}  = Float64[]
end

function bel_res(α1, α2)
    max_res = 0.
    @inbounds for i ∈ eachindex(α1, α2)
        res = abs(α1[i] - α2[i])
        res > max_res && (max_res = res)
    end
    return max_res
end

# Storage for `update!`, allocated once per solve
struct FIBCache
    Oᵀ::Vector{SparseMatrixCSC{Float64,Int64}} # Oᵀ[a][o, sp]
    Vo::Matrix{Float64} # Vo[a′,o], value of a′ after observing o. All 0 between states.
    possible::BitVector # observations found so far for the current state
    possible_obs::Vector{Int} # the same observations as a list
end

function FIBCache(𝒫::ModifiedSparseTabular)
    n_obs = n_observations(𝒫)
    return FIBCache(
        map(sparse ∘ transpose, 𝒫.O), zeros(n_actions(𝒫), n_obs), falses(n_obs), Int[]
    )
end

"""
One iteration of FIB, updating `Γ` in place:

    Γ[a][s] = R[s,a] + γ ∑ₒ maxₐ′ ∑ₛ′ O(o|a,s′) T(s′|s,a) Γ[a′][s′]

Only the observations that can follow `(s, a)` are visited, since the rest add 0. They are found
from `cache.Oᵀ[a]`, whose column `s′` lists the observations possible in `s′`.
"""
function update!(𝒫::ModifiedSparseTabular, M::FastInformedBound, Γ, 𝒮, 𝒜, cache::FIBCache)
    (;R,T) = 𝒫
    (;Oᵀ,Vo,possible,possible_obs) = cache
    γ = discount(𝒫)
    residuals = M.residuals

    for a ∈ 𝒜
        α_a = M.α_tmp
        T_a = T[a]
        T_nz = nonzeros(T_a)
        T_rv = rowvals(T_a)
        O_nz = nonzeros(Oᵀ[a])
        O_rv = rowvals(Oᵀ[a])

        for s ∈ 𝒮
            rsa = R[s,a]

            if isinf(rsa)
                α_a[s] = -Inf
            elseif isterminal(𝒫,s)
                α_a[s] = 0.
            else
                for T_idx ∈ nzrange(T_a, s)
                    sp = T_rv[T_idx]
                    for O_idx ∈ nzrange(Oᵀ[a], sp)
                        p = O_nz[O_idx]*T_nz[T_idx]
                        iszero(p) && continue # Γ[a′][sp] may be -Inf, and 0*-Inf is NaN
                        o = O_rv[O_idx]
                        if !possible[o]
                            possible[o] = true
                            push!(possible_obs, o)
                        end
                        for (a′, α′) ∈ enumerate(Γ)
                            Vo[a′,o] += p*α′[sp]
                        end
                    end
                end

                tmp = 0.0
                sort!(possible_obs) # so that rounding doesn't depend on the order of the states
                for o ∈ possible_obs
                    Vmax = -Inf
                    for a′ ∈ eachindex(Γ)
                        Vmax = max(Vmax, Vo[a′,o])
                        Vo[a′,o] = 0.0
                    end
                    tmp += Vmax
                    possible[o] = false
                end
                empty!(possible_obs)
                α_a[s] = rsa + γ*tmp
            end
        end
        res = bel_res(Γ[a], α_a)
        residuals[a] = res
        copyto!(Γ[a], α_a)
    end
end

# Q[a][s] = R[s,a] + γ ∑ T(sp|s,a) V[sp]
function mdp_backup!(Q, 𝒫::ModifiedSparseTabular, V)
    (;R,T) = 𝒫
    γ = discount(𝒫)
    for a ∈ eachindex(Q, T)
        Q_a = Q[a]
        nz = nonzeros(T[a])
        rv = rowvals(T[a])
        for s ∈ eachindex(Q_a)
            Vsp = 0.0
            for idx ∈ nzrange(T[a], s)
                Vsp += nz[idx]*V[rv[idx]]
            end
            Q_a[s] = isterminal(𝒫, s) ? 0.0 : R[s,a] + γ*Vsp
        end
    end
    return Q
end

"""
    mdp_upper_bound(pomdp::ModifiedSparseTabular; max_time=Inf, rtol=1e-10)

Q-values of the fully observable MDP, `Q[a][s]`, which bound the POMDP value from above.

Value iteration starts at 0, so on its own it can stop below the MDP value. The remaining error
is at most `γ/(1-γ)` times the last residual, and adding that keeps the result an upper bound
even if `max_time` is reached first. If there are `-Inf` rewards, `max_time` only takes effect
once they have finished propagating.
"""
function mdp_upper_bound(𝒫::ModifiedSparseTabular; max_time=Inf, rtol=1e-10)
    t0 = time()
    γ = discount(𝒫)
    ns = n_states(𝒫)
    V = zeros(ns)
    V′ = zeros(ns)
    Q = [zeros(ns) for _ ∈ actions(𝒫)]

    while true
        mdp_backup!(Q, 𝒫, V)
        fill!(V′, -Inf)
        for Q_a ∈ Q
            V′ .= max.(V′, Q_a)
        end
        res = bel_res(V, V′)
        V, V′ = V′, V
        scale = maximum(v -> isfinite(v) ? abs(v) : 0.0, V)
        # an infinite residual means -Inf rewards are still propagating
        if res ≤ rtol*max(1.0, scale) || (isfinite(res) && time() - t0 ≥ max_time)
            V .+= γ/(1 - γ)*res
            return mdp_backup!(Q, 𝒫, V)
        end
    end
end

function initial_alphas(sol::FastInformedBound, pomdp::ModifiedSparseTabular)
    init = sol.init_value
    if init === :mdp
        return mdp_upper_bound(pomdp; max_time=sol.max_time)
    elseif init isa Symbol
        throw(ArgumentError("unknown init_value :$init, expected :mdp or a number"))
    end
    # terminal states have a reward of 0 in `R`, so this also bounds their value
    V̄ = isfinite(init) ? Float64(init) : maximum(pomdp.R)/(1 - discount(pomdp))
    return [fill(V̄, n_states(pomdp)) for _ ∈ actions(pomdp)]
end

function POMDPs.solve(sol::FastInformedBound, pomdp::ModifiedSparseTabular)
    S = ordered_states(pomdp)
    A = ordered_actions(pomdp)

    Γ = initial_alphas(sol, pomdp)
    cache = FIBCache(pomdp)
    resize!(sol.α_tmp, length(S))
    residuals = resize!(sol.residuals, length(A))

    t0 = time()
    iter = 0
    res_criterion = <(sol.bel_res)
    while iter < sol.max_iter && time() - t0 < sol.max_time
        update!(pomdp, sol, Γ, S, A, cache)
        iter += 1
        all(res_criterion,residuals) && break
    end

    return AlphaVectorPolicy(pomdp, Γ, A)
end
