"""Inverse problems of the reference: an unknown constant kappa from five observations of the solution (EX1, EX2),
and an unknown function kappa(x) from 50 noisy observations (EX3)."""
import json, math, os, sys, time
from pathlib import Path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np, torch
from equiquad import DT, ControlNet
torch.set_num_threads(4)
exp, cos = torch.exp, torch.cos
OUT = Path(__file__).parent / 'results' / 'inverse.json'
X = torch.tensor([0, .25, .5, .75, 1.], dtype=DT)
res = {}
# EX.1: u = S + kap int_0^1 e^{2t} u dt, u = x^3 + x; EX.2: u = S + kap int_0^x t^2 u dt, u = cos x
I1 = (math.e ** 2 + 3) / 8 + (math.e ** 2 + 1) / 4        # int e^{2t} (t^3 + t)
for name in ('EX1', 'EX2'):
    for kap in (1., 2., 3., 4., 5.):
        if name == 'EX1':
            u = lambda x: x ** 3 + x
            S = lambda x: x ** 3 + x - kap * I1
            act = lambda o, y: o.fredholm(lambda x, t: exp(2 * t) + 0 * x, y)
        else:
            u = cos
            S = lambda x: cos(x) - kap * (x ** 2 * torch.sin(x) + 2 * x * cos(x) - 2 * torch.sin(x))
            act = lambda o, y: o.volterra(lambda x, t: t ** 2 + 0 * x, y)
        def solve():
            return ControlNet((0, 1), lambda o, y, z: ((o.at(y[0], X) - u(X)) ** 2).sum() / 2, lambda o, y, z: [y[0] - S(o.x) - z[0] * act(o, y[0])],
                             1, 1, scalars=1, N=16, guess=lambda o: ([0 * o.x.n + 0.5, 0 * o.x.n], [0.5])).finalize()
        T = []
        for _ in range(6):                        # the first repetition loads libraries and is not counted
            t0 = time.perf_counter(); net = solve(); T.append(time.perf_counter() - t0)
        t = float(np.median(T[1:]))
        x = torch.linspace(0, 1, 500, dtype=DT)
        k = float(net.z[0]); e = float((net(x)[0] - u(x)).norm() / u(x).norm())
        res[f'{name}/{kap:g}'] = dict(kappa=k, dk=abs(k - kap), err=e, time=t, newton=net.stats['newton'])
        print(f'{name} kap={kap:g} |dk|={abs(k - kap):.1e} err={e:.1e} t={1e3 * t:.1f}ms newton={net.stats["newton"]}', flush=True)

# EX3: D^{1/2} u = S + kappa(x) int_0^x t u'(t)^2 dt on [0, 4]; the state is w = u', and u(0) is unknown as well.
# The reference does not state kappa(x); here kappa(x) = cos x, written as a Chebyshev series with m terms.
y = np.polynomial.Polynomial([-2, 1])
U = -3 + 2 * np.polynomial.Polynomial([0, 1]) - 4 * y ** 3 / 3 + 4 * y ** 5 / 15 - 8 * y ** 7 / 315 + y ** 9 / 945
I3 = (np.polynomial.Polynomial([0, 1]) * U.deriv() ** 2).integ()
poly = lambda p, x: sum(float(a) * x ** k for k, a in enumerate(p.coef))
half = lambda x: sum(float(a) * math.gamma(k + 1) / math.gamma(k + .5) * x ** (k - .5) for k, a in enumerate(U.coef) if k)
S3 = lambda x: half(x) - cos(x) * poly(I3, x)
grid = torch.linspace(0, 4, 401, dtype=DT)
rel = lambda a, b: float((a - b).norm() / b.norm())


def terms(m, x):                                  # Chebyshev polynomials on [0, 4]
    t = x / 2 - 1
    T = [0 * t + 1, t]
    while len(T) < m:
        T.append(2 * t * T[-1] - T[-2])
    return T[:m]


def series(c, x):
    return sum(a * t for a, t in zip(c, terms(len(c), x)))


def identify(X, d, m, N=20, start=None):
    """Least squares for u(0) and the m coefficients of kappa, with the equation as a constraint."""
    X, d = torch.as_tensor(X, dtype=DT), torch.as_tensor(d, dtype=DT)
    P = np.polynomial.Polynomial.fit(X.numpy(), d.numpy(), 7).convert()

    def guess(o):                                 # a polynomial through the data, or the fit with fewer terms
        if start is not None:
            return list(start(o.x.n)), start.z.tolist() + [0.0] * (m + 1 - len(start.z))
        w = poly(P.deriv(), o.x.n)
        f = o.field(w)
        A = (torch.stack(terms(m, o.x.n)) * o.int(o.x * f ** 2).n).T
        c = torch.linalg.lstsq(A, (o.frac_int(f, .5) - S3(o.x)).n[:, None]).solution[:, 0]
        o.k = 0
        return [w, 0 * w], [float(P(0.)), *c.tolist()]
    net = ControlNet((0, 4), lambda o, y, z: ((o.at(z[0] + o.int(y[0]), X) - d) ** 2).sum() / 2,
                     lambda o, y, z: [o.frac_int(y[0], .5) - S3(o.x) - series(z[1:], o.x) * o.int(o.x * y[0] ** 2)],
                     1, 1, scalars=m + 1, N=N, guess=guess).finalize()
    n, misfit = len(X), 2 * net.objective() / len(X)
    ok = float(net._F(net._op(net.theta), net.state).abs().max()) < 1e-8
    return net, dict(m=m, misfit=misfit ** .5, bic=n * math.log(misfit) + (m + 1) * math.log(n), newton=net.stats['newton'], ok=ok)


def recover(X, d, sizes=range(3, 8)):             # number of terms from the Bayesian information criterion
    fits, last = [], None
    for m in sizes:
        t0 = time.perf_counter()
        f = identify(X, d, m)
        if not f[1]['ok'] and last is not None:   # second attempt from the fit with fewer terms
            f = identify(X, d, m, start=last)
        f[1]['time_fit'] = time.perf_counter() - t0
        fits.append(f)
        last = f[0] if f[1]['ok'] else last
    net, q = min((f for f in fits if f[1]['ok']), key=lambda f: f[1]['bic'])
    u, k = net.z[0] + net(grid, fun=lambda o, v, z: o.int(v[0])), series(net.z[1:], grid)
    s2 = q['misfit'] ** 2 * len(X) / (len(X) - q['m'] - 1)
    C = s2 * torch.linalg.inv(net.J)[-q['m']:, -q['m']:]
    T = torch.stack(terms(q['m'], grid))
    return q | dict(err_u=rel(u, poly(U, grid)), err_kappa=rel(k, cos(grid)), err_kappa1=rel(k[100:], cos(grid)[100:]), u=u.tolist(), kappa=k.tolist(), failed=sum(not f[1]['ok'] for f in fits),
                    sd=torch.einsum('ix,ij,jx->x', T, C, T).clamp(min=0).sqrt().tolist(), sigma=s2 ** .5)


ref = json.loads((Path(__file__).parent / 'data' / 'pinnies_fig9.json').read_text())
xp = torch.tensor(ref['xp'], dtype=DT)
T = []
for _ in range(4):
    t0 = time.perf_counter(); r = recover(ref['x'], ref['u']); T.append(time.perf_counter() - t0)
r |= dict(time=float(np.median(T[1:])), pinnies=rel(torch.tensor(ref['up'], dtype=DT), poly(U, xp)), x=grid.tolist(),
          noise=float(np.sqrt(np.mean((np.array(ref['u']) - U(np.array(ref['x']))) ** 2))))
print('EX3 published data: ' + ', '.join(f'{k}={r[k]:.4g}' for k in ('m', 'misfit', 'noise', 'err_u', 'pinnies', 'err_kappa', 'err_kappa1', 'sigma', 'newton', 'time', 'time_fit')), flush=True)
rng, runs = np.random.default_rng(0), []
for _ in range(int(os.environ.get('SETS', 100))):  # synthetic data sets with the same number of points and the same noise
    X3 = np.sort(rng.uniform(0, 4, 50)); q = recover(X3, U(X3) + .08 * rng.standard_normal(50)); runs.append([q['err_u'], q['err_kappa'], q['err_kappa1'], q['m'], q['failed']])
r['runs'] = runs
X3 = np.sort(rng.uniform(0, 4, 50)); q = identify(X3, U(X3), 12, 32)[0]
r['exact_data'] = [rel(q.z[0] + q(grid, fun=lambda o, v, z: o.int(v[0])), poly(U, grid)), rel(series(q.z[1:], grid), cos(grid))]
a = np.array(runs)
print('EX3 random data: median errors of u, kappa, and kappa on [1, 4]: %.4f %.4f %.4f; 90%% below %.4f %.4f %.4f; terms %s; failed fits %d'
      % (*np.median(a[:, :3], 0), *np.quantile(a[:, :3], .9, 0), np.bincount(a[:, 3].astype(int)), a[:, 4].sum()), flush=True)
print('EX3 exact data: err_u %.1e err_kappa %.1e' % tuple(r['exact_data']))
res['EX3'] = r
OUT.write_text(json.dumps(res))
