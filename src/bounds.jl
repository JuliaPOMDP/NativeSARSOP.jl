init_root_value(tree::SARSOPTree, b::AbstractVector) = dot(tree.Vs_upper, b)

@inline function min_ratio(v1::AbstractVector, v2::AbstractSparseVector)
    min_ratio = Inf
    I,V = v2.nzind, v2.nzval
    @inbounds for _i ∈ eachindex(I)
        i = I[_i]
        ratio = v1[i] / V[_i] # calling getindex on sparsevector -> NOT GOOD
        ratio < min_ratio && (min_ratio = ratio)
    end
    return min_ratio
end

min_ratio(x::AbstractSparseVector, y::AbstractSparseVector) = min_ratio(Returns(false), x, y)

"""
Smallest ratio `x[i] / y[i]` over the nonzero entries of `y`. The search ends early if
`can_stop(ratio)` is true for the smallest ratio so far, which is then returned.
"""
function min_ratio(can_stop::F, x::AbstractSparseVector, y::AbstractSparseVector) where F
    xnzind = SparseArrays.nonzeroinds(x)
    xnzval = nonzeros(x)
    ynzind = SparseArrays.nonzeroinds(y)
    ynzval = nonzeros(y)
    mx = length(xnzind)
    my = length(ynzind)
    return _sparse_min_ratio(can_stop, mx, my, xnzind, xnzval, ynzind, ynzval)
end

@inline function _sparse_min_ratio(can_stop::F, mx::Int, my::Int, xnzind, xnzval, ynzind, ynzval) where F
    ir = 0; ix = 1; iy = 1
    min_ratio = Inf
    @inbounds while ix ≤ mx && iy ≤ my
        jx = xnzind[ix]
        jy = ynzind[iy]

        if jx == jy
            v = xnzval[ix]/ynzval[iy]
            if v < min_ratio
                min_ratio = v
                can_stop(min_ratio) && return min_ratio
            end
            ix += 1; iy += 1
        elseif jx < jy # x has nonzero value where y has zero value
            ix += 1
        else
            return zero(eltype(ynzval))
        end
    end
    return ix ≥ mx && iy ≤ my ? zero(eltype(ynzval)) : min_ratio
end

"""
Mark belief `b_idx` as sampled, so that `upper_value` interpolates from it
"""
function add_real!(tree::SARSOPTree, b_idx::Int)
    b = tree.b[b_idx]
    push!(tree.real, b_idx)
    push!(tree.real_data, RealBeliefData(dot(b, tree.Vs_upper), sum(b)))
end

upper_value(tree::SARSOPTree, b::AbstractVector) = upper_value(tree, sparse(b))

"""
Upper bound at `b`: the lowest value found by interpolating between the corner beliefs and one of
the sampled beliefs in `tree.real`.

A sampled belief is skipped, or its `min_ratio` is stopped early, only when it cannot give a lower
value than the best one so far. The result is the same as checking every sampled belief in full.
"""
function upper_value(tree::SARSOPTree, b::SparseVector)
    V_corner = dot(b, tree.Vs_upper)
    b_sum = sum(Float64, b) # a Float32 sum could be off by more than the margin below
    V_upper = tree.V_upper
    v̂_min = Inf

    # Start with the belief that was best last time, so that more of the others can be skipped
    first_i = tree.last_best_real[]
    n_real = length(tree.real)
    for k ∈ 0:n_real
        i = iszero(k) ? first_i : k
        b_idx = tree.real[i]
        data = tree.real_data[i]
        Δ = V_upper[b_idx] - data.V_corner

        # The ratio is at most the ratio of the sums. The margin allows for rounding.
        ϕ_max = b_sum / data.b_sum * (1 + 1e-9)
        Δ < 0 && V_corner + ϕ_max * Δ ≥ v̂_min && continue
        (tree.b_pruned[b_idx] || tree.is_terminal[b_idx]) && continue

        # A lower ratio only raises the value when Δ < 0
        best = v̂_min # capturing `v̂_min` itself would be slow, because it is reassigned
        ϕ = min_ratio(b, tree.b[b_idx]) do ϕ
            Δ < 0 && V_corner + ϕ * Δ ≥ best
        end
        v̂ = V_corner + ϕ * Δ
        if v̂ < v̂_min
            v̂_min = v̂
            tree.last_best_real[] = i
        end
    end

    return v̂_min
end

function lower_value(tree::SARSOPTree, b::AbstractVector)
    MAX_VAL = -Inf
    for α in tree.Γ
        new_val = dot(α, b)
        if new_val > MAX_VAL
            MAX_VAL = new_val
        end
    end
    return MAX_VAL
end

root_diff(tree) = tree.V_upper[1] - tree.V_lower[1]
