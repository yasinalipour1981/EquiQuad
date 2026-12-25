"""Ready-made equations: one-dimensional Bose gas and slab transport."""
import math
import torch
from torch.nn.functional import softplus
from .network import EquilibriumNet
from .quadrature import DT
from .special import expint1

pi = math.pi


def lieb(lam, N=24, **kw):
    """Lieb equation for the density of quasi-momenta on [-1, 1]; coordinate y = 1 - |x| in [0, 1]."""
    ker = lambda y, t, d: lam / pi * (1 / (lam ** 2 + d ** 2) + 1 / (lam ** 2 + (2 - y - t) ** 2))
    kw.setdefault('sources', [(1.0, min(1.0, 3 * lam))])
    return EquilibriumNet((0, 1), lambda o, v, z: v[0] - 1 / (2 * pi) - o.fredholm(ker, v[0], source=0), N=N, **kw)


def lieb_observables(net, lam):
    """Coupling gamma, energy e(gamma) and capacitance C / (4 pi eps0 R) of the equivalent disk capacitor."""
    op = net._op(net.theta)
    r = op.field(net._unpack(net.state)[0][0])
    I0, I2 = 2 * float(op.total(r)), 2 * float(op.total((1 - op.x) ** 2 * r))
    return dict(gamma=lam / I0, energy=I2 / I0 ** 3, capacitance=I0)


def _lorentz(c):
    """Kernel of the Yang-Yang equation for even functions on k >= 0."""
    return lambda k, q, d: c / pi * (1 / (c ** 2 + d ** 2) + 1 / (c ** 2 + (k + q) ** 2))


def yangyang(mu, c, N=24, **kw):
    """Yang-Yang equation for the dressed energy at temperature 1 (units hbar = 2m = k_B = 1), k >= 0."""
    K, ker = math.sqrt(2 * max(mu, 0.0) + 45), _lorentz(c)
    res = lambda o, v, z: v[0] - o.x ** 2 + mu + o.fredholm(ker, softplus(-v[0]), source=0)
    kw.setdefault('sources', [(1.0, 3 * c)])
    return EquilibriumNet((0, K), res, N=N, guess=lambda o: ([o.x.n ** 2 - mu], []), **kw)


def yangyang_observables(net, c, factor=2):
    """Pressure p, density n = dp/dmu, dp/dc, local pair correlation g2 = -(dp/dc) / n^2, and the derivatives of n.

    The Fermi function in these integrals is steeper than the dressed energy, so they use factor * N nodes
    on which the energy is interpolated."""
    M = (factor * net.N[0],)
    with torch.no_grad():
        op = net._op(net.theta, M)
        e = op.field(net.lift(net.state, M))
        L, f = softplus(-e), torch.sigmoid(-e.n)
        op.fredholm(_lorentz(c), L, source=0)
        W = op.store[0][0]
        dk = lambda k, q, d: (1 / (c ** 2 + d ** 2) + 1 / (c ** 2 + (k + q) ** 2)) / pi \
            - 2 * c ** 2 / pi * (1 / (c ** 2 + d ** 2) ** 2 + 1 / (c ** 2 + (k + q) ** 2) ** 2)
        rhs = torch.stack([torch.ones_like(f), op.fredholm(dk, L, source=0).n], 1)
        a, b = torch.linalg.solve(torch.eye(len(f), dtype=DT) - W * f, rhs).T       # -d e / d mu and -d e / d c
        total = lambda g: float((op.weights * g).sum()) / pi
        p, n, pc = total(L.n), total(f * a), total(f * b)
        df = f * (1 - f) * a ** 2
        return dict(p=p, n=n, pc=pc, g2=-pc / n ** 2, n_mu=total(df * a), n_c=total(df * b + f * a * (op.store[1][0] @ (f * a))))


def slab(a, N=24, **kw):
    """One-speed slab of half-thickness a (mean free paths); the unknown number is the critical c(a)."""
    ker = lambda y, t, d: expint1(a * d.clamp_min(1e-300)) + expint1(a * (2 - y - t).clamp_min(1e-300))
    res = lambda o, v, z: (v[0] - 0.5 * a * z[0] * o.fredholm(ker, v[0], source=0), [o.total(v[0]) - 1])
    kw.setdefault('sources', [(4.0, 10.0)])
    return EquilibriumNet((0, 1), res, scalars=1, N=N, guess=lambda o: ([1 + 0 * o.x.n], [1 + 1 / a ** 1.5]), **kw)


def critical_half_thickness(c, a=None, tol=1e-12):
    """Secant iteration for c(a) = c in the variables log a and log(c - 1); the maps are trained once and reused."""
    a0 = a or pi / 2 / math.sqrt(3 * (c - 1)) - 0.7104 / c
    net = slab(a0).run(tol)
    f = lambda n: math.log((float(n.z) - 1) / (c - 1))
    f0, a1, best = f(net), a0 * 1.01, (math.inf, a0, net)
    for _ in range(12):
        n1 = slab(a1).warm(net).finalize()
        f1 = f(n1)
        best = min(best, (abs(float(n1.z) - c), a1, n1), key=lambda b: b[0])
        if best[0] < 3e-14 * c or abs(a1 / a0 - 1) < 1e-13 or f1 == f0:
            break
        a0, a1, f0 = a1, a1 * (a1 / a0) ** (-f1 / (f1 - f0)), f1
    return best[1], best[2]


def h_function(omega=1.0, N=16, **kw):
    """Chandrasekhar H-function for isotropic scattering with albedo omega."""
    res = lambda o, v, z: 1 / v[0] - math.sqrt(1 - omega) - omega / 2 * o.fredholm(lambda x, t: t / (x + t), v[0])
    return EquilibriumNet((0, 1), res, N=N, guess=lambda o: ([1 + 2 * o.x.n], []), **kw)
