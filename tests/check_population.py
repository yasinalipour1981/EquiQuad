"""Independent check of the fractional population model (order 1/2): product-trapezoidal rule in the variable x = s^4 with Richardson extrapolation."""
import sys, math
import numpy as np
kap = float(sys.argv[1]); a, X = 0.5, float(sys.argv[2]) if len(sys.argv) > 2 else 1.6


def solve(n):
    x = X * (np.arange(n + 1) / n) ** 4
    g = math.gamma(a)
    u = np.zeros(n + 1); I = np.zeros(n + 1); f = np.zeros(n + 1)
    u[0] = .1; f[0] = (u[0] - u[0] ** 2) / kap
    for i in range(1, n + 1):
        A, B = x[i] - x[:i], x[i] - x[1:i + 1]; h = x[1:i + 1] - x[:i]
        m0 = (A ** a - B ** a) / a                             # int (x_i - t)^(a-1)
        m1 = A * m0 - (A ** (a + 1) - B ** (a + 1)) / (a + 1)   # int (x_i - t)^(a-1) (t - x_j)
        wl, wr = m0 - m1 / h, m1 / h
        hist = .1 + (wl @ f[:i] + (wr[:-1] @ f[1:i] if i > 1 else 0)) / g
        c, I0, y = wr[-1] / g, I[i - 1] + h[-1] * u[i - 1] / 2, u[i - 1]
        for _ in range(50):
            F = y - hist - c / kap * (y - y * y - y * (I0 + h[-1] * y / 2)); d = 1 - c / kap * (1 - 2 * y - I0 - h[-1] * y)
            y -= F / d
            if abs(F / d) < 1e-15: break
        u[i] = y; I[i] = I0 + h[-1] * y / 2; f[i] = (y - y * y - y * I[i]) / kap
    k = int(u.argmax()); s = (x / X) ** .25                  # maximum from a local quartic in s
    p = np.polyfit(s[k - 2:k + 3] - s[k], u[k - 2:k + 3], 4); r = np.roots(np.polyder(p)); r = r[abs(r.imag) < 1e-9].real; r = r[abs(r).argmin()]
    return np.polyval(p, r)


v = [solve(n) for n in (1000, 2000, 4000)]
e = [(4 * v[1] - v[0]) / 3, (4 * v[2] - v[1]) / 3]
print('kappa', kap, 'umax', ['%.10f' % t for t in v], 'extrapolated', ['%.10f' % t for t in e])
