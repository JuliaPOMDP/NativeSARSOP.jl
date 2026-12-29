"""
    SARSOPSolver(; kwargs...)

Point-based POMDP solver that searches the beliefs reachable from one or more root beliefs.

The solver stops when the gap between the upper and lower bounds is at most `precision` at
*every* root, or when `max_time` or `max_steps` runs out. The policy can be used from any
belief, but `precision` only applies at the roots, not at mixtures of them.

# Root beliefs
`root_belief` defaults to `initialstate`. It can be:
- a distribution over states, such as a `SparseCat` or `DiscreteBelief`
- a vector of probabilities, in the order of `ordered_states(pomdp)`
- a vector or tuple containing any of the above, to solve for several roots at once
- a function of the POMDP that returns any of the above

With several roots, each row of the verbose output shows the root with the largest gap, and
`Root` is its position in `root_belief`. The bounds can go up or down between rows because the
root changes. The best, median and worst final gaps are printed at the end.

`solve_info` returns the final bounds at each root, in the order given, as `root_bounds`.
"""
Base.@kwdef struct SARSOPSolver{LOW,UP,ROOT} <: Solver
    epsilon::Float64    = 0.5
    precision::Float64  = 1e-3
    kappa::Float64      = 0.5
    delta::Float64      = 1e-1
    max_time::Float64   = 1.0
    max_steps::Int      = typemax(Int)
    verbose::Bool       = true
    init_lower::LOW     = BlindLowerBound(bel_res = 1e-2)
    init_upper::UP      = FastInformedBound(bel_res=1e-2)
    prunethresh::Float64= 0.10
    use_binning::Bool   = true
    root_belief::ROOT   = initialstate
end

function POMDPTools.solve_info(solver::SARSOPSolver, pomdp::POMDP)
    tree = SARSOPTree(solver, pomdp)
    
    if solver.verbose
        initialize_verbose_output(tree)
    end
    
    t0 = time()
    iter = 0
    while iter <= solver.max_steps && time()-t0 < solver.max_time && root_diff(tree) > solver.precision
        sample!(solver, tree)
        backup!(tree)
        prune!(solver, tree)
        if solver.verbose && iter % 10 == 0
            log_verbose_info(t0, iter, tree)
        end
        iter += 1
    end

    bounds = root_bounds(tree)
    if solver.verbose 
        dashed_line(tree)
        log_verbose_info(t0, iter, tree)
        dashed_line(tree)
        length(bounds) > 1 && log_root_summary(bounds)
    end
    
    pol = AlphaVectorPolicy(
        pomdp,
        getproperty.(tree.Γ, :alpha),
        ordered_actions(pomdp)[getproperty.(tree.Γ, :action)]
    )
    return pol, (;
        time = time()-t0, 
        tree,
        iter,
        root_bounds = bounds
    )
end

POMDPs.solve(solver::SARSOPSolver, pomdp::POMDP) = first(solve_info(solver, pomdp))

function initialize_verbose_output(tree::SARSOPTree)
    dashed_line(tree)
    @printf(" %-10s %-10s ", "Time", "Iter")
    length(tree.roots) > 1 && @printf("%-6s ", "Root")
    @printf("%-12s %-12s %-15s %-10s %-10s\n",
        "LB", "UB", "Precision", "# Alphas", "# Beliefs")
    dashed_line(tree)
end

"""
Print the bounds at the root with the largest gap. With several roots, that root's position in
`root_belief` is printed too, because it can change from row to row.
"""
function log_verbose_info(t0::Float64, iter::Int, tree::SARSOPTree)
    root = widest_root(tree)
    @printf(" %-10.2f %-10d ", time()-t0, iter)
    length(tree.roots) > 1 && @printf("%-6d ", findfirst(==(root), tree.roots))
    @printf("%-12.7f %-12.7f %-15.10f %-10d %-10d\n",
        tree.V_lower[root], tree.V_upper[root], root_diff(tree), 
        length(tree.Γ), length(tree.b_pruned) - sum(tree.b_pruned))
end

"""
Print the final bounds at the roots with the smallest, median and largest gaps
"""
function log_root_summary(bounds)
    n = length(bounds)
    gaps = [b.upper - b.lower for b in bounds]
    order = sortperm(gaps)
    rows = [("Best", 1), ("Median", (n + 1) ÷ 2), ("Worst", n)]
    n == 2 && deleteat!(rows, 2)

    @printf(" Final gaps over %d roots (Root is the position in root_belief)\n", n)
    @printf(" %-10s %-6s %-12s %-12s %-15s\n", "Gap", "Root", "LB", "UB", "Precision")
    for (label, rank) in rows
        root = order[rank]
        @printf(" %-10s %-6d %-12.7f %-12.7f %-15.10f\n",
            label, root, bounds[root].lower, bounds[root].upper, gaps[root])
    end
    dashed_line(93)
end

dashed_line(tree::SARSOPTree) = dashed_line(length(tree.roots) > 1 ? 93 : 86)

function dashed_line(n=86)
    @printf("%s\n", "-"^n)
end
