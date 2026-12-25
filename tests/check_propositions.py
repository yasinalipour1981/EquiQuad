"""Numerical check of Propositions 1 to 3 of the paper, with NumPy and mpmath only."""
import math
import numpy as np
from mpmath import mp, mpf, quad
from numpy.polynomial.legendre import leggauss
pi = math.pi

print('Proposition 1: mean value of the kernel integral and smallest number of shared nodes on [-1, 1] for an error of 0.01')
for lam in (1e-2, 1e-6):
    I = 2 / pi * math.atan(2 / lam) - lam / (2 * pi) * math.log(1 + 4 / lam ** 2); s, w = leggauss(4000)
    num = float(w @ (np.arctan((1 - s) / lam) + np.arctan((1 + s) / lam))) / (2 * pi)
    print(f'   lam = {lam:g}  I = {I:.12f}  by quadrature {num:.12f}  N >= {2 * (I - .01) / (pi * lam * 1.01):.6g}')

print('Proposition 2: error of the rule / bound with the constants of the proof (l = 1), smallest over Theta')
mp.dps = 30


def rate(A): return math.acosh(pi / 2 / A + math.sqrt(1 + pi ** 2 / 4 / A ** 2))


def bound(A, F, Q): return min(64 / 15 * A * F / pi / (1 - t * t) * math.exp(-2 * Q * t * rate(A)) / (1 - math.exp(-2 * t * rate(A))) for t in np.linspace(.02, .999, 300))


reach, room = 0.0, math.inf
for lam in 10.0 ** np.arange(0, -9, -.25):                             # the two inequalities on the ellipse
    A = math.asinh(1 / lam)
    for t in (.3, .6, .9, .999):
        z = np.exp(1j * np.linspace(0, 2 * pi, 4001)) * math.exp(t * rate(A)); xi = (z + 1 / z) / 2; v = A * (xi + 1) / 2
        reach, room = max(reach, np.abs(lam * np.sinh(v)).max()), min(room, np.abs(np.cosh(v)).min() / ((1 - t * t) / 2))
print(f'   largest |lam sinh(A sigma)| / l = {reach:.2f} (at most 7), smallest |cosh| / ((1 - Theta^2) / 2) = {room:.2f} (at least 1)')
for lam in (1e-1, 1e-3, 1e-6):
    A = math.asinh(1 / lam)
    for name, f, F in (('f = 1', lambda t: 1 + 0 * t, 1.0), ('f = (t - 0.3)^6', lambda t: (t - .3) ** 6, 7.3 ** 6)):
        ex, row = float(quad(lambda s: mpf(A) / mp.pi * f(mpf(lam) * mp.sinh(A * s)) / mp.cosh(A * s), [0, .25, .5, .75, 1])), []
        for Q in (4, 8, 16, 24):
            x, w = leggauss(Q); s = (x + 1) / 2; e = abs(float((w / 2 * A / pi * f(lam * np.sinh(A * s)) / np.cosh(A * s)).sum()) - ex)
            row.append(f'Q = {Q}: {e:.0e} / {bound(A, F, Q):.0e}')
        print(f'   lam = {lam:<6g} {name:16s}', '  '.join(row))

print('Proposition 3: rate of the interpolation error in q for peaks 1 / ((s - c)^2 + b^2)')


def M(s, p0, nn):
    q = p0 * s
    for c, e, p in nn: q = q + p * (np.arcsinh((s - c) / e) + math.asinh(c / e)) / (math.asinh((1 - c) / e) + math.asinh(c / e))
    return q


def inverse(q, p0, nn):
    lo, hi = np.zeros_like(q), np.ones_like(q)
    for _ in range(200): m = (lo + hi) / 2; low = M(m, p0, nn) < q; lo, hi = np.where(low, m, lo), np.where(low, hi, m)
    return (lo + hi) / 2


def error(f, N, p0, nn):
    x, w = leggauss(N); q = (x + 1) / 2; y = f(inverse(q, p0, nn)); b = (-1.0) ** np.arange(N) * np.sqrt((1 - x ** 2) * w)
    s = np.unique(np.concatenate([np.linspace(0, 1, 1500)] + [np.clip(c + e * np.sinh(np.linspace(-12, 12, 1500)), 0, 1) for c, e in ((.5, 1e-3), (.75, 2e-3))]))
    D = M(s, p0, nn)[:, None] - q; D[D == 0] = 1e-300; W = b / D
    return np.abs((W @ y) / W.sum(1) - f(s)).max() / np.abs(f(s)).max()


b = 1e-3; one = lambda s: 1 / ((s - .5) ** 2 + b * b); two = lambda s: one(s) + 1 / ((s - .75) ** 2 + 4 * b * b)
for name, f, p0, nn in (('one peak, share 0.9995', one, .0005, [(.5, b, .9995)]), ('one peak, share 0.7', one, .3, [(.5, b, .7)]), ('one peak, width b / 100', one, .0005, [(.5, b / 100, .9995)]),
                        ('two peaks, one neuron', two, .0005, [(.5, b, .9995)]), ('two peaks, two neurons', two, .001, [(.5, b, .4995), (.75, 2 * b, .4995)])):
    r = math.asinh(min(p * pi / (math.asinh((1 - c) / e) + math.asinh(c / e)) for c, e, p in nn)); E = [error(f, N, p0, nn) for N in (40, 80, 120, 160)]
    print(f'   {name:24s} ln rho = {r:.3f}{" (assumption violated)" if name == "two peaks, one neuron" else ""}  measured between N = 40 and 120: {math.log(E[0] / E[2]) / 80:.3f}  errors', ['%.0e' % v for v in E])

rng, single = np.random.default_rng(0), lambda v: error(two, 160, 1 - v[2], [(v[0], 10 ** v[1], v[2])])                # two peaks: best single neuron with 160 nodes
start = sorted((single(v), v) for v in [(c, k, p) for c in (.4, .5, .6, .7, .75) for k in (-4, -3, -2, -1) for p in (.3, .7, .97)])[:4]; best = start[0]
for e, v in start:
    size = np.array([.05, .5, .2])
    for i in range(100):
        u = v + size * rng.standard_normal(3); u = (min(max(u[0], .01), .99), u[1], min(max(u[2], .01), .9999)); t = single(u)
        e, v, size = (t, u, size * 1.2) if t < e else (e, v, size * .97)
    best = min(best, (e, v))
print(f'   two peaks, best single neuron found with N = 160: error {best[0]:.3f} with centre {best[1][0]:.4f}, width {10 ** best[1][1]:.1e}, share {best[1][2]:.3f}')
