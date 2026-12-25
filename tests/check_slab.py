"""Independent check of the critical slab (Table 7 of the paper): Legendre-Galerkin method with exact double integrals, NumPy and SciPy only.
The Galerkin values converge like M^-6 because of the logarithmic end point behaviour, so the last two are extrapolated."""
import json
from pathlib import Path
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import eigh
from scipy.optimize import brentq
from scipy.special import exp1


def solver(M):                                   # even Legendre polynomials P_0, P_2, ..., P_2(M-1)
    s, w = leggauss(4 * M + 100); s, w = (s + 1) / 2, w / 2
    u, du = 2 * s ** 6, 12 * s ** 5 * w          # clusters at the singularity u = |x - y| = 0
    t, wt = leggauss(2 * M + 4)

    def V(x):
        P = [np.ones_like(x), x]
        for k in range(1, 2 * M):
            P.append(((2 * k + 1) * x * P[k] - k * P[k - 1]) / (k + 1))
        return np.stack(P[0:2 * M:2])
    half = (2 - u) / 2; T = -1 + half[:, None] * (t + 1)
    G = np.einsum('mqt,nqt->mnq', V(T) * wt, V(T + u[:, None]), optimize=True) * half
    G = G + G.transpose(1, 0, 2); B = np.diag(2 / (4 * np.arange(M) + 1.0))
    return lambda a: 1 / eigh(a / 2 * G @ (du * exp1(a * u)), B, eigvals_only=True, subset_by_index=[M - 1, M - 1])[0]


if __name__ == '__main__':
    RES = Path(__file__).parents[1] / 'benchmarks' / 'results'; stored = json.loads((RES / 'slab.json').read_text()); out = {}
    f = [solver(M) for M in (72, 108, 162)]
    print('    c   Galerkin, 162 functions  extrapolated        EquiQuad            difference   change of the extrapolated value')
    for c, a0, a1 in ((1.001, 25, 31), (1.01, 7, 10), (1.02, 5, 7), (1.05, 3, 4), (1.1, 1.8, 2.5), (1.2, 1, 1.6), (1.3, .8, 1.1), (1.4, .6, .9), (1.5, .5, .7), (2., .25, .4)):
        a = [brentq(lambda x: g(x) - c, a0, a1, xtol=1e-15, rtol=1e-14) for g in f]
        r = [a[i + 1] - (a[i] - a[i + 1]) / (1.5 ** 6 - 1) for i in (0, 1)]
        ours = stored[str(c)]['a']; out[str(c)] = dict(a=r[1], change=r[1] - r[0])
        print(f'{c:5}   {a[2]:.13f}         {r[1]:.13f}     {ours:.13f}     {ours - r[1]:8.1e}     {r[1] - r[0]:8.1e}', flush=True)
    (RES / 'slab_check.json').write_text(json.dumps(out))
