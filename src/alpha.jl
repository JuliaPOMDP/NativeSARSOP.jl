struct AlphaVec{A} <: AbstractVector{Float64}
    alpha::Vector{Float64}
    action::A
    id::Int # position in the order vectors were added to the tree, or 0 if not in a tree
end

AlphaVec(alpha, action) = AlphaVec(alpha, action, 0)

"""
What a belief remembers about its last search of `Γ`: the `id` of its best vector, and the `id` of
the newest vector it was compared with. Both are 0 before the first search.
"""
struct BestAlpha
    id::Int
    newest::Int
end

@inline Base.length(v::AlphaVec) = length(v.alpha)

@inline Base.size(v::AlphaVec) = size(v.alpha)

@inline Base.getindex(v::AlphaVec, i) = v.alpha[i]

@inline Base.setindex!(v::AlphaVec, x, i) = setindex!(v.alpha, x, i)
