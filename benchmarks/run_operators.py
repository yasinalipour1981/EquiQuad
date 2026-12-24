"""Accuracy and cost of the operator layer (counterpart of Figs. 2-4 of the reference)."""
import json, math, os, sys, time
from pathlib import Path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import mpmath as mp, numpy as np, torch
from equiquad import DT, EquilibriumNet
from problems import P
torch.set_num_threads(4)
OUT, pi, out = Path(__file__).parent / 'results' / 'operators.json', math.pi, {}

# (a) Riemann-Liouville integral of order 1/2 of cos x on [0, 1], maximum error over the nodes
exact = lambda x, a: np.array([float(mp.quad(lambda s: mp.cos(t * (1 - s ** (1 / a))), [0, 1]) * t ** a / mp.gamma(a + 1)) for t in x])
rows = []
for a in (0.5,):
    for N in (4, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64, 96, 128):
        t = np.linspace(0, 1, N + 1); h = 1 / N                      # L1-type rule: piecewise linear interpolant on N steps
        W = np.zeros((N + 1, N + 1)); c = h ** a / math.gamma(a + 2)
        for n in range(1, N + 1):
            W[n, 0] = c * ((n - 1) ** (a + 1) - (n - 1 - a) * n ** a); W[n, n] = c
            j = np.arange(1, n); W[n, j] = c * ((n - j + 1.) ** (a + 1) + (n - j - 1.) ** (a + 1) - 2 * (n - j) ** (a + 1.))
        e1 = np.abs(W @ np.cos(t) - exact(t, a)).max()
        row = dict(N=N, L1=float(e1))
        if N <= 48:
            net = EquilibriumNet((0, 1), lambda o, v, z: v[0], N=N, sources=[(1., 1.)], Q=8)
            op = net._op(net.theta); x = op.x.n.numpy(); ex = exact(x, a); f = op.field(torch.cos(op.x.n))
            row['known'] = float(np.abs(op.frac_int(f, a).n.numpy() - ex).max())
            res = lambda o, v, z: v[0] - o.volterra(lambda x, t, d: d ** (a - 1) / math.gamma(a), v[0], source=0)
            net.residual = res; net.fit_sources(); op = net._op(net.theta); f = op.field(torch.cos(op.x.n))
            row['learned'] = float(np.abs(op.volterra(lambda x, t, d: d ** (a - 1) / math.gamma(a), f, source=0).n.numpy() - ex).max())
            row['m'] = net.describe()['sources'][0][0]
        rows.append(row); print(row, flush=True)
out['caputo'] = rows

# (b) Lorentzian kernel: error of int_{-1}^{1} lam/pi/((x-t)^2+lam^2) cos(t) dt against the number of source nodes
rows = []
xs = np.linspace(-0.95, 0.95, 21)
for lam in (1e-1, 1e-2, 1e-4, 1e-6):
    mp.mp.dps = 20
    ex = np.array([float(mp.quad(lambda s: mp.cos(x + lam * mp.tan(s)) / mp.pi, [mp.atan((-1 - x) / lam), -1.5, -1, 0, 1, 1.5, mp.atan((1 - x) / lam)] if lam < .05 else [mp.atan((-1 - x) / lam), 0, mp.atan((1 - x) / lam)])) for x in xs])
    for Q in (4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128):
        s, w = np.polynomial.legendre.leggauss(2 * Q)
        g = np.abs((lam / pi / ((xs[:, None] - s) ** 2 + lam ** 2) * np.cos(s)) @ w - ex).max()
        s1, w1 = np.polynomial.legendre.leggauss(Q); s1, w1 = (s1 + 1) / 2, w1 / 2; tot = 0
        for sg, ell in ((-1, xs + 1), (1, 1 - xs)):
            A = np.arcsinh(ell / lam)[:, None]; d = lam * np.sinh(A * s1)
            tot = tot + (np.cos(xs[:, None] + sg * d) * lam / pi / (d ** 2 + lam ** 2) * lam * np.cosh(A * s1) * A) @ w1
        rows.append(dict(lam=lam, Q=2 * Q, gauss=float(g), source=float(np.abs(tot - ex).max())))
    print(lam, [f"{r['source']:.1e}" for r in rows if r['lam'] == lam], [f"{r['gauss']:.1e}" for r in rows if r['lam'] == lam], flush=True)
out['lorentz'] = rows

# (c) cost of one equilibrium solve against N, one and two dimensions
rows = []
for name, NS in (('F1', (4, 6, 8, 10, 20, 40, 80, 140)), ('V5', (4, 6, 8, 10, 20, 40, 80, 140)), ('M1', (4, 5, 6, 8, 10, 14, 20)), ('P5', (4, 5, 6, 8, 10, 14, 20))):
    p = P[name]; xg = [torch.linspace(l, h, 400 if len(p['dom']) == 1 else 40, dtype=DT) for l, h in p['dom']]
    ex = p['exact'][0](*torch.meshgrid(*xg, indexing='ij'))
    for N in NS:
        T = []
        for _ in range(15):
            net = p['build'](N=N); t = time.perf_counter(); net.finalize(); T.append(time.perf_counter() - t)
        e = float((net(*xg, fun=p['out'])[0] - ex).norm() / ex.norm())
        rows.append(dict(problem=name, N=N, time=float(np.median(T)), err=e))
    print(name, [(r['N'], f"{1e3 * r['time']:.1f}ms", f"{r['err']:.0e}") for r in rows if r['problem'] == name], flush=True)
out['cost'] = rows
OUT.write_text(json.dumps(out))
