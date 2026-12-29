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

function min_ratio(x::AbstractSparseVector, y::AbstractSparseVector)
    xnzind = SparseArrays.nonzeroinds(x)
    xnzval = nonzeros(x)
    ynzind = SparseArrays.nonzeroinds(y)
    ynzval = nonzeros(y)
    mx = length(xnzind)
    my = length(ynzind)
    return _sparse_min_ratio(mx, my, xnzind, xnzval, ynzind, ynzval)
end

@inline function _sparse_min_ratio(mx::Int, my::Int, xnzind, xnzval, ynzind, ynzval)
    ir = 0; ix = 1; iy = 1
    min_ratio = Inf
    @inbounds while ix ≤ mx && iy ≤ my
        jx = xnzind[ix]
        jy = ynzind[iy]

        if jx == jy
            v = xnzval[ix]/ynzval[iy]
            v < min_ratio && (min_ratio = v)
            ix += 1; iy += 1
        elseif jx < jy # x has nonzero value where y has zero value
            ix += 1
        else
            return zero(eltype(ynzval))
        end
    end
    return ix ≥ mx && iy ≤ my ? zero(eltype(ynzval)) : min_ratio
end

function upper_value(tree::SARSOPTree, b::AbstractVector)
    α_corner = tree.Vs_upper
    V_corner = dot(b, α_corner)
    V_upper = tree.V_upper
    v̂_min = Inf
    for b_idx ∈ tree.real
        (tree.b_pruned[b_idx] || tree.is_terminal[b_idx]) && continue
        vint = V_upper[b_idx]
        bint = tree.b[b_idx]
        ϕ = min_ratio(b, bint)
        v̂ = V_corner + ϕ * (vint - dot(bint, α_corner))
        v̂ < v̂_min && (v̂_min = v̂)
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

root_diff(tree, root::Int) = tree.V_upper[root] - tree.V_lower[root]

"""
Largest gap between the bounds over all root beliefs
"""
root_diff(tree) = maximum(root -> root_diff(tree, root), tree.roots)

widest_root(tree) = argmax(root -> root_diff(tree, root), tree.roots)

"""
Bounds at each root, in the order the roots were given. The lower bound is evaluated with
the current alpha vectors.
"""
function root_bounds(tree)
    return map(tree.roots) do root
        (lower = lower_value(tree, tree.b[root]), upper = tree.V_upper[root])
    end
end
