# NativeSARSOP

[![CI](https://github.com/JuliaPOMDP/NativeSARSOP.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/JuliaPOMDP/NativeSARSOP.jl/actions/workflows/CI.yml)
[![codecov](https://codecov.io/gh/JuliaPOMDP/NativeSARSOP.jl/branch/main/graph/badge.svg?token=sBUIhwe27n)](https://codecov.io/gh/JuliaPOMDP/NativeSARSOP.jl)

NativeSARSOP is a native julia implementation of the [SARSOP POMDP algorithm](http://www.roboticsproceedings.org/rss04/p9.pdf). It has comparable speed to the [wrapped C++ solver](https://github.com/JuliaPOMDP/SARSOP.jl), but avoids the bottleneck of writing to a pomdpx file, so it can often find a result in less total time.

## Installation

It is recommended that you have [POMDPs.jl](https://github.com/JuliaPOMDP/POMDPs.jl) installed. To install SARSOP run the following command:

```julia
] add NativeSARSOP
```

## Example Usage
```julia
using POMDPs
using NativeSARSOP
using POMDPModels

pomdp = TigerPOMDP()
solver = SARSOPSolver()
policy = solve(solver, pomdp)
```

## Initial Bounds
Before searching, SARSOP computes a lower and an upper bound on the value. Both are valid even if they stop early, but stopping early can leave them looser. They can be configured with `init_lower` and `init_upper`:

```julia
using NativeSARSOP: BlindLowerBound, FastInformedBound

solver = SARSOPSolver(
    init_lower = BlindLowerBound(bel_res=1e-2, max_time=5.0),
    init_upper = FastInformedBound(bel_res=1e-2, max_time=5.0, init_value=:mdp),
    max_time = 60.0
)
```

The upper bound's `init_value` sets where its iteration starts:

| `init_value` | Starts from |
|---|---|
| `:mdp` (default) | the Q-values of the fully observable MDP |
| `Inf` | `r_max/(1-γ)`, which is looser but needs no MDP solve |
| a finite number | that number, which must itself be an upper bound on the value for the result to be guaranteed valid |

Each bound has its own `max_time` (1 second by default). With `init_value=:mdp`, the MDP solve and the upper bound iterations each get that long. This setup time is not counted in the solver's `max_time`.

## Root Beliefs

SARSOP searches from a root belief and stops when the policy is within `precision` of optimal there. By default the root is `initialstate(pomdp)`. Use `root_belief` to start somewhere else:

```julia
root = SparseCat([true, false], [0.9, 0.1]) # from POMDPTools
policy = solve(SARSOPSolver(root_belief = root), pomdp)
```

Pass several beliefs to get one policy for all of them. The solver works on the root with the largest gap between its bounds, and stops when every gap is at most `precision` or time runs out:

```julia
roots = [SparseCat([true, false], [p, 1 - p]) for p in (0.1, 0.5, 0.9)]
policy, info = solve_info(SARSOPSolver(root_belief = roots), pomdp)
info.root_bounds # (lower, upper) at each root, in the same order
```

`root_belief` can also be a vector of probabilities, or a function of the POMDP that returns any of these forms.

- The policy can be used from any belief, but `precision` only applies at the roots, not at mixtures of them.
- One shared solve can take longer than separate solves, because each iteration gets slower as the search tree grows. `max_time` covers all of the roots together, so you may need to increase it.

With several roots, each row of the solver's output shows the root with the largest gap. The `Root` column gives its position in `root_belief`, so the bounds can jump between rows when the root changes. The best, median and worst final gaps are printed at the end.

[`examples/multiple_roots.jl`](examples/multiple_roots.jl) compares shared and separate solves on RockSample.
