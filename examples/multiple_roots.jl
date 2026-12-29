# Solving RockSample from several root beliefs at once.
#
# Two sets of nine roots are compared on the default 5x5 map with 3 rocks:
#   rocks:  fixed start position, different beliefs about which rocks are good
#   starts: different start positions, 50% chance that each rock is good
#
# For each set, one solve shared by all nine roots is compared with nine separate solves and
# with one solve from `initialstate`. Both approaches get the same total time.
#
# Needs NativeSARSOP, POMDPs, POMDPTools and RockSample. To run one or both sets:
#   julia examples/multiple_roots.jl [rocks] [starts]

using NativeSARSOP
using POMDPs
using POMDPTools
using RockSample
using Printf

const PRECISION = 1e-2
const TIME_PER_ROOT = 3.0 # seconds

"""
Belief with a known position, where rock `k` is good with probability `p_good[k]`
"""
function rock_belief(pomdp::RockSamplePOMDP{K}, pos, p_good) where K
    rocks = vec(collect(Iterators.product(ntuple(_ -> (false, true), K)...)))
    states = [RSState{K}(RSPos(pos), r) for r in rocks]
    probs = [prod(ifelse.(r, p_good, 1 .- p_good)) for r in rocks]
    return SparseCat(states, probs)
end

function solve_from(pomdp, root_belief, max_time)
    solver = SARSOPSolver(; root_belief, max_time, precision=PRECISION, verbose=false)
    return solve_info(solver, pomdp)
end

n_alphas(policy) = length(policy.alphas)

function compare(pomdp, title, labels, roots)
    n = length(roots)
    default, _ = solve_from(pomdp, initialstate, TIME_PER_ROOT)
    separate = [solve_from(pomdp, b, TIME_PER_ROOT) for b in roots]
    shared, info = solve_from(pomdp, roots, n * TIME_PER_ROOT)

    println("\n", title)
    @printf("%-18s | %-17s | %-17s | %s\n", "", "separate solves", "shared solve", "initialstate only")
    @printf("%-18s | %8s %8s | %8s %8s | %8s\n", "root", "value", "gap", "value", "gap", "value")
    for (i, b) in enumerate(roots)
        alone = only(separate[i][2].root_bounds)
        together = info.root_bounds[i]
        @printf("%-18s | %8.3f %8.3f | %8.3f %8.3f | %8.3f\n", labels[i],
            alone.lower, alone.upper - alone.lower,
            together.lower, together.upper - together.lower,
            value(default, DiscreteBelief(pomdp, NativeSARSOP._initialize_belief(pomdp, b))))
    end
    @printf("separate: %6.2f s, %5d iterations, %5d alpha vectors in %d policies\n",
        sum(s -> s[2].time, separate), sum(s -> s[2].iter, separate),
        sum(s -> n_alphas(s[1]), separate), n)
    @printf("shared:   %6.2f s, %5d iterations, %5d alpha vectors in 1 policy\n",
        info.time, info.iter, n_alphas(shared))
end

function main(sets)
    pomdp = RockSamplePOMDP()
    # Compile first so that it isn't counted in the times
    solve_from(pomdp, initialstate, 1.0)
    solve_from(pomdp, [initialstate(pomdp), initialstate(pomdp)], 1.0)

    if "rocks" in sets
        p_goods = [(0.5, 0.5, 0.5); vec(collect(Iterators.product((0.2, 0.8), (0.2, 0.8), (0.2, 0.8))))]
        compare(pomdp, "Fixed start $(Tuple(pomdp.init_pos)), different rock beliefs",
            string.(p_goods), [rock_belief(pomdp, pomdp.init_pos, p) for p in p_goods])
    end
    if "starts" in sets
        starts = vec([(x, y) for x in (1, 3, 5), y in (1, 3, 5)])
        compare(pomdp, "Different starts, each rock good with probability 0.5",
            string.(starts), [rock_belief(pomdp, pos, (0.5, 0.5, 0.5)) for pos in starts])
    end
end

main(isempty(ARGS) ? ["rocks", "starts"] : ARGS)
