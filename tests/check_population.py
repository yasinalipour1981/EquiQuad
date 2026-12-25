"""Independent check of the fractional population model (Table 4 of the paper, order 1/2) with NumPy and mpmath only.

The solution on [0, X] is a polynomial in z = sqrt(x / X), given by its values at Chebyshev points. Both integrals of the equation are known
in closed form for every power of z, and the sums over the powers are formed once with 120 digits. Newton iteration solves the equation, and
the maximum is the zero of the derivative of the polynomial."""
import json
from pathlib import Path
import numpy as np
from mpmath import gamma, mp, mpf
from numpy.polynomial.chebyshev import Chebyshev
mp.dps = 120


def matrices(n):
    """Integral of order 1/2 / sqrt(X) and ordinary integral / X, from the values at n Chebyshev points to the same points."""
    t = (np.arange(n) + .5) * np.pi / n; D = 2 / n * np.cos(np.outer(np.arange(n), t)); D[0] /= 2          # Chebyshev coefficients of the values
    T = [[1], [-1, 2]]                                                                                     # powers of z in T_k(2 z - 1), exact integers
    for _ in range(2, n):
        a, b = T[-1], T[-2]; c = [0] + [4 * v for v in a]
        for i, v in enumerate(a): c[i] -= 2 * v
        for i, v in enumerate(b): c[i] -= v
        T.append(c)
    g = [gamma(mpf(m) / 2 + 1) / gamma(mpf(m + 3) / 2) for m in range(n)]; h = [2 / mpf(m + 2) for m in range(n)]
    z = [(1 + mp.cos((2 * i + 1) * mp.pi / (2 * n))) / 2 for i in range(n)]; A, B = np.empty((n, n)), np.empty((n, n))
    for i, s in enumerate(z):
        p = [s ** (m + 1) for m in range(n + 1)]
        for k, c in enumerate(T):
            A[i, k] = mp.fdot((v * g[m], p[m]) for m, v in enumerate(c)); B[i, k] = mp.fdot((v * h[m], p[m + 1]) for m, v in enumerate(c))
    return D, A @ D, B @ D


def maximum(kap, u, op):
    D, H, J = op; X = 3 * kap; H, J = np.sqrt(X) / kap * H, X * J                                            # the maximum lies between 1.4 kap and 2.1 kap
    for _ in range(50):
        F = u - .1 - H @ (u - u * u - u * (J @ u)); d = np.linalg.solve(np.eye(len(u)) - H @ (np.diag(1 - 2 * u - J @ u) - u[:, None] * J), F); u = u - d
        if abs(d).max() < 1e-13: break
    else: raise ArithmeticError('Newton iteration')
    p = Chebyshev(D @ u, domain=[0, 1]); r = p.deriv().roots(); r = r[(abs(r.imag) < 1e-9) & (r.real > .1) & (r.real < 1)].real; r = r[p(r).argmax()]
    return u, X * r ** 2, p(r)


if __name__ == '__main__':
    RES = Path(__file__).parents[1] / 'benchmarks' / 'results'; stored = json.loads((RES / 'population_0.5.json').read_text()); out, last = {}, {}
    print('kappa  points  position         height            EquiQuad minus this value')
    for n in (96, 128):
        op, u = matrices(n), np.full(n, .3)
        for kap in (.7, .6, .5, .4, .3, .2, .1, .05, .02, .01):
            u, x, y = maximum(kap, u, op); q = stored[f'0.5/{kap}']; out[f'0.5/{kap}'] = dict(xmax=float(x), umax=float(y), change=[float(x - last.get(kap, (x, y))[0]), float(y - last.get(kap, (x, y))[1])]); last[kap] = x, y
            print(f"{kap:<5}  {n:<6}  {x:.12f}   {y:.13f}   {q['xmax'] - x:8.1e}  {q['umax'] - y:8.1e}", flush=True)
    (RES / 'population_check.json').write_text(json.dumps(out))
