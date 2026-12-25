# EquiQuad

Equilibrium networks with target-conditioned quadrature for Fredholm, Volterra, and fractional integral equations and
integro-differential equations. The trained parameters place the nodes: one map for the unknown function, and one map that
gives every target point its own quadrature nodes. The unknown function itself is the equilibrium of a nonlinear layer and is
found by Newton iteration. Every solution comes with an error estimate.

This program accompanies the paper *EquiQuad: Equilibrium networks with target-conditioned quadrature for integral and
integro-differential equations in physics* by Y. Alipour, R. Pourgholi, and M. Moallem.

## Installation

Python 3.10 or later is required. A GPU is not needed. In a fresh environment:

    python -m venv env
    env\Scripts\activate         # Windows; on Linux and macOS: source env/bin/activate
    pip install .                # the solver: torch, numpy, scipy
    pip install ".[benchmarks]"  # also matplotlib and mpmath, for the benchmarks and figures of the paper

The stored results were computed with Python 3.10.11, PyTorch 2.11.0, NumPy 2.2.6, SciPy 1.15.3, Matplotlib 3.10.9, and mpmath 1.3.0
under Windows 11 on an Intel Core i9-14900K.

## Quick start

    python examples/lieb.py 1e-3

solves the Lieb equation for the kernel width 0.001. The expected output is stored in `examples/lieb_output.txt`.
An equation is a Python function of the operators `op`, the unknown functions `v`, and the unknown numbers `z`:

    import math, torch
    from equiquad import EquilibriumNet

    # u(x) = exp(x) + x - 4/3 + int_0^1 t u(t) dt,  exact solution x + exp(x)
    def equation(op, v, z):
        return v[0] - (torch.exp(op.x) + op.x - 4/3) - op.fredholm(lambda x, t: t + 0*x, v[0])

    net = EquilibriumNet((0, 1), equation)
    net.run(tol=1e-11)
    print(net([0.0, 0.5, 1.0]), net.error_estimate())

`net.report()` says how the run ended. Its entry `converged` is true if the relative estimate is below the tolerance, and `status` is one of

| `status` | Meaning |
|---|---|
| `tolerance` | the estimate is below `tol` |
| `rounding` | the residual is at rounding level, although the estimate is still above `tol` |
| `stagnation` | two refinements in a row brought no gain |
| `node limit` | the largest number of nodes was reached (`max_N`) |

`net.history` lists N, Q, Newton steps, residual, estimate, and maps for every pass. The estimate is the product of the residual on independent
nodes and the norm of the inverse linearised operator. It refers to the unknown state, that is, to the highest derivative, and it is not a
strict bound.

| Operator | Meaning |
|---|---|
| `op.x` | target points |
| `op.fredholm(K, f)` | integral of `K(x, t) f(t)` over the whole interval |
| `op.volterra(K, f, mu=0)` | integral up to `x`, with the known singularity `(x - t)^(-mu)` |
| `op.fredholm(K, f, source=j)`, `op.volterra(K, f, source=j)` | the same with trained source map `j`; the kernel may take the distance `d = abs(x - t)` as third argument |
| `op.int(f)`, `op.frac_int(f, a)` | integral from the left end, Riemann-Liouville integral of order `a` |
| `op.total(f)`, `op.at(f, x)` | integral over the domain, values at given points |
| `op.end(f)`, `op.end(f, False)` | value at the right end, value at the left end |
| `op.diff(f)` | derivative of the interpolant; integrating a derivative with `op.int` is more accurate |
| `op.upto(f, axis, limit)` | in two dimensions, integral along one axis up to a limit that depends on the other axis |

Several unknown functions are `v[0], v[1], ...` and are announced with `fields=`. Unknown numbers are `z[0], z[1], ...`, are announced
with `scalars=`, and need one scalar equation each; the function then returns `[equations], [scalar equations]`. The computed numbers are
in `net.z`. For derivatives the highest one is the unknown, and `net(x)` returns this highest derivative. Any function of the
solution is evaluated with `fun=`. Four short examples:

    # u' = cos(x), u(0) = 1, with the unknown w = u'
    net = EquilibriumNet((0, 1), lambda op, v, z: v[0] - torch.cos(op.x)).run()
    u = net([0.5, 1.0], fun=lambda op, v, z: 1 + op.int(v[0]))

    # u' = p, p' = -u, u(0) = 0, p(0) = 1, with the two unknowns u' and p'
    def pair(op, v, z):
        u, p = op.int(v[0]), 1 + op.int(v[1])
        return [v[0] - p, v[1] + u]
    net = EquilibriumNet((0, 1), pair, fields=2).run()
    u = net([1.0], fun=lambda op, v, z: op.int(v[0]))              # sin(1)

    # smallest z with u = z int_0^1 min(x, t) u(t) dt and int_0^1 u dx = 1; the exact value is pi^2/4
    def eigen(op, v, z):
        green = op.volterra(lambda x, t: t, v[0]) + op.x * op.int(v[0], backward=True)
        return [v[0] - z[0] * green], [op.total(v[0]) - 1]
    net = EquilibriumNet((0, 1), eigen, scalars=1, guess=lambda op: ([op.x], [2.0])).run()
    print(net.z)

    # a kernel of width 0.001 at t = x with a trained source map; (1.0, 1.0) are the starting values of exponent and width
    def peak(op, v, z):
        K = lambda x, t, d: 1e-3 / math.pi / (1e-6 + d**2)
        return v[0] - 1 - 0.5 * op.fredholm(K, v[0], source=0)
    net = EquilibriumNet((0, 1), peak, sources=[(1.0, 1.0)]).run(tol=1e-9)

Domains with several axes are lists of intervals, and `fredholm`, `volterra`, `int`, `frac_int`, and `end` then take the axis as an
additional argument. `at` and trained source maps are available in one dimension only. `ControlNet` minimises a cost under such an
equation and is used for optimal control and for inverse problems, without trained source maps; see `benchmarks/run_inverse.py`.

## Files

| Folder | Content |
|---|---|
| `equiquad/` | the package: node maps, operators, equilibrium network, physical models, conditioning network |
| `examples/` | the example of the paper with its output |
| `tests/` | unit tests, two independent checks written without the package, and a numerical check of the propositions |
| `benchmarks/` | all computations of the paper, stored results, tables, and figures |
| `baseline/` | scripts that run the released PINNIES package for the comparison of computing times |

## Tests

    python -m unittest discover tests       # about 15 s
    python tests/check_propositions.py      # bounds and rates of the three propositions
    python tests/check_slab.py              # Galerkin method for the critical slab
    python tests/check_population.py        # collocation in powers of sqrt(x) for the fractional population model

## Results of the paper

    cd benchmarks
    python make_tables.py                   # rows of the tables from the stored results, written to benchmarks/output
    python figures.py; python fig_schematic.py
    python run_all.py --force               # computes all results again, about 40 min on a desktop processor

The package contains the stored results of all steps in `results/`. `run_all.py` marks every finished step there, so an interrupted run
continues where it stopped when it is started without `--force`. `python run_all.py --force lieb slab` repeats single steps. The names
of the steps are listed in the file. Computing times in the stored results depend on the computer; errors change only at rounding level.

* Nine equations of the reference paper were adapted to their printed solutions. `benchmarks/ADAPTED.md` lists both forms with the residual
  of the printed solution and the errors of the reference package on the adapted form.
* `benchmarks/classical.py` contains the solvers used for comparison and for references: product integration for the Lieb equation, bisected
  Gauss panels for the steep front, and a uniform grid with FFT for the Yang-Yang equation. They do not use the package.
* `benchmarks/run_validate.py` compares the results with these solvers: errors of the state against the estimate, the Lieb equation at fixed
  kernel width, the optimality conditions and the convexity of the control problems, and 1000 random states of the Bose gas.
* `results/gas_fit.json` contains, for each of the three density profiles, all 5000 fits to noise samples (`scaled`: deviations of temperature
  and chemical potential in units of their standard errors), the covariance `cov`, and the share of samples whose 95% region contains the
  exact values (`share`).

### Conditioning networks

`results/maps_lieb.pt` and `results/maps_yy.pt` hold the trained networks, and `results/members_*.json` their training data, one row per member:
`[[parameters], [centre, width, logit of the neuron, log of the source width]]`. The features are `log10(lam)` for the Lieb family and
`arsinh(mu)`, `log10(c)`, and `sqrt(m/(2m + 45))` with `m = max(mu, 0)` for the Yang-Yang family. They are scaled to [-1, 1] with the limits in
`train_maps.py`, which also contains the ranges and the sampling; all random numbers start from fixed seeds. `eval_maps.py` scores the
networks on new members, and `equiquad/parametric.py` contains the network and its training.

Tables and figures go to the folder given by the environment variable `EQUIQUAD_OUT`, if it is set.
The scripts in `baseline/` need the PINNIES package of its authors in the folder `baseline/pinnies_upstream`; see `baseline/README.md`.

## Licence

MIT, see `LICENSE`.
