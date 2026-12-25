"""Classical solvers written without the package (NumPy and SciPy), used as references and for the comparison in the paper.

lieb_product    Lieb equation, product integration with closed moments of the Lorentzian on Gauss panels, bisected where the solution needs it
yangyang_fft    Yang-Yang equation, trapezoidal rule on a uniform grid, FFT convolution, Newton iteration with conjugate gradients
front_panels    equation (17) of the paper, composite Gauss rule on bisected panels
delay_reference  control problem with delay, optimality conditions as a linear boundary value problem, matrix exponentials"""
import math
import numpy as np
from numpy.polynomial.legendre import leggauss, legvander
from scipy.fft import irfft, next_fast_len, rfft
from scipy.linalg import expm
pi = math.pi


def lorentz_matrix(x, edges, lam, p):
    """Matrix of int lam / (pi (lam^2 + (x - t)^2)) f(t) dt for f given at p Gauss nodes on every panel, exact for polynomials of degree p - 1."""
    s, w = leggauss(p); a, b = edges[:-1], edges[1:]; c, h = (a + b) / 2, (b - a) / 2
    zeta = (x[:, None] + 1j * lam - c) / h; rho = np.abs(zeta + np.sqrt(zeta - 1) * np.sqrt(zeta + 1)); rho = np.maximum(rho, 1 / rho)
    P = legvander(s, p - 1); C = (np.arange(p) + 0.5)[:, None] * (P * w[:, None]).T                 # values -> Legendre coefficients
    W = np.empty(zeta.shape + (p,)); ker = lambda z, q: np.imag(1 / (q - z[:, None])) / pi
    far, near = rho > 3.2, rho < 1.3; mid = ~far & ~near
    W[far] = ker(zeta[far], s) * w
    S, V = leggauss(64); W[mid] = (ker(zeta[mid], S) * V) @ legvander(S, p - 1) @ C                   # 64 nodes for panels close to the target
    z = zeta[near]; Q = np.empty((p, len(z)), complex); Q[0] = 0.5 * (np.log(z + 1) - np.log(z - 1)); Q[1] = z * Q[0] - 1
    for k in range(1, p - 1): Q[k + 1] = ((2 * k + 1) * z * Q[k] - k * Q[k - 1]) / (k + 1)
    W[near] = (-2 / pi * Q.imag).T @ C                                                               # Legendre functions of the second kind
    return W.reshape(len(x), -1)


def nodes(edges, p):
    s, w = leggauss(p); h = np.diff(edges) / 2
    return ((edges[:-1] + edges[1:])[:, None] / 2 + h[:, None] * s).ravel(), (h[:, None] * w).ravel()


def bisect(edges, u, p, tol):
    """Halve every panel whose last Legendre coefficients are above tol."""
    s, w = leggauss(p); C = np.abs(u.reshape(-1, p) @ (legvander(s, p - 1) * w[:, None])) * (np.arange(p) + 0.5)
    bad = C[:, -2:].max(1) > tol * np.abs(u).max()
    return np.sort(np.concatenate([edges, (edges[:-1] + edges[1:])[bad] / 2])), bool(bad.any())


def lieb_product(lam, tol=1e-12, p=16, edges=None, rounds=40):
    """Coordinate y = 1 - |x| in [0, 1]. With edges given there is no adaptation, otherwise it starts from one panel."""
    fixed, edges, n = edges is not None, np.array([0.0, 1.0]) if edges is None else np.asarray(edges), 0
    while True:
        y, w = nodes(edges, p); n += 1
        A = lorentz_matrix(y, edges, lam, p) + lorentz_matrix(2 - y, edges, lam, p)
        u = np.linalg.solve(np.eye(len(y)) - A, np.full(len(y), 1 / (2 * pi)))
        if fixed or n >= rounds: break
        new, more = bisect(edges, u, p, tol)
        if not more: break
        edges = new
    I0, I2 = 2 * w @ u, 2 * w @ ((1 - y) ** 2 * u)
    return dict(y=y, u=u, edges=edges, gamma=lam / I0, energy=I2 / I0 ** 3, capacitance=I0, solves=n)


def graded(lam):
    """Panels that halve towards the edge layer of width lam at y = 0."""
    return np.concatenate([[0.0], 2.0 ** -np.arange(math.ceil(math.log2(1 / lam)) + 1, -1, -1.0)])


def yangyang_fft(mu, c, m=None, derivatives=True, tol=1e-13):
    """Dressed energy on the uniform grid k = -K..K with 2 m + 1 points, with pressure, density, and pair correlation.

    The linear systems (1 - K f) x = b are symmetrised with sqrt(f) and solved by conjugate gradients, with a tolerance that follows
    the Newton residual. The default step resolves the kernel and the Fermi step to about 1e-13."""
    K, kF = math.sqrt(2 * max(mu, 0.0) + 45), math.sqrt(max(mu, 1.0))
    pole = min(c, pi / (4 * kF), (1.5 * pi * c) ** (2 / 3) / (4 * kF))                 # distance of the nearest singularity
    m = m or int(max(K * 34 / (2 * pi * pole), 200))
    h = K / m; k = np.arange(-m, m + 1) * h; n = 2 * m + 1; size = next_fast_len(2 * n, real=True); d = np.arange(n) * h
    count = [0]

    def conv(col):
        e = np.zeros(size); e[:n] = col; e[size - n + 1:] = col[:0:-1]; hat = rfft(e)
        def apply(v):
            count[0] += 1
            return irfft(hat * rfft(v, size), size)[:n]
        return apply
    A = conv(c * h / pi / (c * c + d * d))

    def solve(f, rhs, rtol):
        g = np.sqrt(f); b = g * rhs; y = np.zeros(n); r = b.copy(); p = r.copy(); rr = r @ r; stop = rtol ** 2 * rr
        for _ in range(5000):
            if rr <= stop: break
            q = p - g * A(g * p); a = rr / (p @ q); y += a * p; r -= a * q; new = r @ r; p = r + new / rr * p; rr = new
        return rhs + A(g * y)
    bare = k * k - mu; e = bare.copy(); old = math.inf
    for it in range(60):
        F, f = e - bare + A(np.logaddexp(0, -e)), 1 / (1 + np.exp(np.minimum(e, 700)))
        res = np.abs(F).max(); d1 = solve(f, -F, max(min(1e-2, res), tol)); e = e + d1; new = np.abs(d1).max() / (1 + np.abs(e).max())
        if new < tol or new < 1e-10 and new > 0.3 * old: break
        old = new
    f, L = 1 / (1 + np.exp(np.minimum(e, 700))), np.logaddexp(0, -e)
    tot = lambda g: h * g.sum() / (2 * pi)
    a = solve(f, np.ones(n), tol)
    out = dict(k=k, e=e, p=tot(L), n=tot(f * a), newton=it + 1, points=n, products=count[0])
    if derivatives:
        B = conv(h / pi * (1 / (c * c + d * d) - 2 * c * c / (c * c + d * d) ** 2))
        out['g2'] = -tot(f * solve(f, B(L), tol)) / out['n'] ** 2
    return out


def front_panels(k, tol=1e-10, p=16):
    """u = S + 1/2 int_0^1 u dt with a front of width 1 / k at x = 1/2 that is not known to the solver."""
    S = lambda x: np.sin(2 * pi * x) + 1 / (1 + np.exp(np.clip(-k * (x - 0.5), -700, 700))) - 0.25
    edges, n = np.array([0.0, 0.4, 1.0]), 0
    while True:
        x, w = nodes(edges, p); n += 1; u = np.linalg.solve(np.eye(len(x)) - 0.5 * w[None, :].repeat(len(x), 0), S(x))
        new, more = bisect(edges, u, p, tol)
        if not more or n > 60: return dict(x=x, u=u, edges=edges, solves=n)
        edges = new


def delay_reference():
    """Fourth control problem by its optimality conditions, a linear boundary value problem solved with matrix exponentials."""
    # y = (x1, x2, p1, p2, 1): x1' = 1 - p1, x2' = x1 - p2, p1' = -x1 - p2, p2' = -x2;  x1(0) = 1, x2(0) = x1(1), p1(1) = p2(0), p2(1) = 0
    A = np.array([[0, 0, -1, 0, 1], [1, 0, 0, -1, 0], [-1, 0, 0, -1, 0], [0, -1, 0, 0, 0], [0, 0, 0, 0, 0]], float); E = expm(A); I = np.eye(5)
    B = np.array([I[0], I[1] - E[0], E[2] - I[3], E[3], I[4]]); y0 = np.linalg.solve(B, [1, 0, 0, 0, 1])
    t, w = leggauss(40); Y = np.array([expm(A * (s + 1) / 2) @ y0 for s in t]); return float(w / 4 @ (Y[:, :4] ** 2).sum(1)), lambda s: expm(A * s) @ y0
