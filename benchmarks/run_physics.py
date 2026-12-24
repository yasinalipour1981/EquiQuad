"""Lieb, Love, Chandrasekhar, and critical slab problems: python run_physics.py lieb|slab|hfun|ablation"""
import json, math, os, sys, time
from pathlib import Path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np, torch
from equiquad import DT, EquilibriumNet, gauss
from equiquad import physics as ph
torch.set_num_threads(4)
RES = Path(__file__).parent / 'results'
job, pi = sys.argv[1], math.pi


def save(d, name=job):
    (RES / f'{name}.json').write_text(json.dumps(d))


def brute_lieb(lam, n):
    """Plain Gauss-Legendre Nystrom solution on [0, 1] with the even kernel."""
    x, w = (a.numpy() for a in gauss(n))
    X = 1 - x
    K = lam / pi * (1 / (lam ** 2 + (X[:, None] - X) ** 2) + 1 / (lam ** 2 + (X[:, None] + X) ** 2))
    r = np.linalg.solve(np.eye(n) - K * w, np.full(n, 1 / (2 * pi)))
    I0, I2 = 2 * w @ r, 2 * w @ (X ** 2 * r)
    return dict(gamma=lam / I0, energy=I2 / I0 ** 3, capacitance=I0)


def timed(f, n=3):
    """Result of f() and the median time of n runs."""
    T = []
    for _ in range(n):
        t = time.perf_counter(); r = f(); T.append(time.perf_counter() - t)
    return r, float(np.median(T))


COEF = [1, -0.4244131815783875620504, 0.06534548302432889522279, -0.00158769986550594498929, -0.00016846018782773903545, -0.0000208649733584017408, -3.16321421853736662e-6]
if job == 'lieb':
    out = {}
    CJ = {.01: 80.43451, .005: 159.14179, .002: 394.98607, .001: 787.85672, .0005: 1573.42718, .0002: 3929.85005}
    for lam in (1e2, 10., 1., .1, .01, .005, .002, .001, .0005, .0002, 1e-4, 1e-5, 1e-6):
        net, t = timed(lambda: ph.lieb(lam).run(1e-10))
        o, c = ph.lieb_observables(net, lam), net.error_estimate()
        t1 = timed(lambda: net.solve(net.theta), 9)[1]
        g = o['gamma']
        ref = brute_lieb(lam, 400)['energy'] if lam >= .1 else sum(a * g ** (1 + k / 2) for k, a in enumerate(COEF))
        out[lam] = o | dict(ref=ref, err=abs(o['energy'] / ref - 1), N=net.N[0], time=t, solve=t1, estimate=c['estimate'] / c['size'], residual=c['residual'] / c['size'], maps=net.describe(),
                            Chat=pi * o['capacitance'], NJ=CJ.get(lam))
        print(f"lam={lam:g} N={net.N[0]} gamma={g:.12e} e={o['energy']:.14e} rel.err={out[lam]['err']:.1e} Chat={pi * o['capacitance']:.6f} NJ={CJ.get(lam)} est={out[lam]['estimate']:.1e} t={t:.2f}s solve={1e3 * t1:.1f}ms {net.describe()}", flush=True)
        save(out)
if job == 'slab':
    REF = {1.01: 8.3295, 1.02: 5.6655054562, 1.3: .93772556, 1.4: .73660355, 1.5: .605055}
    out = {}
    for c in (1.001, 1.01, 1.02, 1.05, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 2.0):
        (a, net), t = timed(lambda: ph.critical_half_thickness(c))
        q = net.error_estimate()
        phi = net(torch.tensor([0., 1.], dtype=DT))[0]
        out[c] = dict(a=a, ref=REF.get(c), N=net.N[0], estimate=q['estimate'] / q['size'], time=t, face=float(phi[0] / phi[1]), maps=net.describe())
        print(f"c={c} a={a:.12f} ref={REF.get(c)} face/centre={out[c]['face']:.8f} N={net.N[0]} est={out[c]['estimate']:.1e} t={t:.2f}s {net.describe()}", flush=True)
    save(out)
if job == 'hfun':
    KW = {1.: 2.907810529078606, .5: 2.012778769997181, .1: 1.247350442494436, .01: 1.034262589374882}
    out = {}
    for om in (0.5, 0.9, 0.99, 1 - 1e-6, 1.0):
        net, t = timed(lambda: ph.h_function(om).run(1e-13))
        x = torch.tensor(list(KW), dtype=DT); h = net(x)[0].tolist(); q = net.error_estimate()
        op = net._op(net.theta); al0 = float((op.weights * net.state).sum())
        out[om] = dict(H=h, N=net.N[0], time=t, estimate=q['estimate'], moment0=al0, moment0_exact=2 / om * (1 - math.sqrt(1 - om)), maps=net.describe())
        extra = [f'{a - b:.1e}' for a, b in zip(h, KW.values())] if om == 1 else ''
        print(f"omega={om} N={net.N[0]} H(1)={h[0]:.15f} zeroth moment error {al0 - out[om]['moment0_exact']:.1e} {extra} est={q['estimate']:.1e} t={t:.2f}s {net.describe()}", flush=True)
    save(out)
if job == 'ablation':                      # N = 64 state nodes, four variants of the network
    N, out = 64, []
    def shared(lam):
        ker = lambda y, t: lam / pi * (1 / (lam ** 2 + (y - t) ** 2) + 1 / (lam ** 2 + (2 - y - t) ** 2))
        return EquilibriumNet((0, 1), lambda o, v, z: v[0] - 1 / (2 * pi) - o.fredholm(ker, v[0]), N=N)
    def capacitance(lam):                      # expansion for a small gap (Reichert and Ristivojevic), or a finer solution
        if lam > 5e-4:
            return ph.lieb_observables(ph.lieb(lam, N=54).run(1e-12, max_N=81), lam)['capacitance']
        L = math.log(16 * pi / lam)
        return 1 / (4 * lam) + (L - 1) / (4 * pi) + lam / (16 * pi ** 2) * (L ** 2 - 2) + lam ** 2 / (64 * pi ** 3) * (2 * L ** 2 - 1 - 3 * 1.2020569031595942)
    for lam in 10.0 ** np.arange(0, -6.1, -0.5):
        ref = capacitance(lam)
        row = dict(lam=float(lam))
        fixed = shared(lam).finalize(); row['fixed'] = abs(ph.lieb_observables(fixed, lam)['capacitance'] / ref - 1)
        s = shared(lam); s.run(1e-12, max_N=N); row['one map'] = abs(ph.lieb_observables(s, lam)['capacitance'] / ref - 1)
        s = ph.lieb(lam, N=N).fit_sources().finalize(); row['source only'] = abs(ph.lieb_observables(s, lam)['capacitance'] / ref - 1)
        s = ph.lieb(lam, N=N); s.run(1e-12, max_N=N); row['both'] = abs(ph.lieb_observables(s, lam)['capacitance'] / ref - 1)
        s = ph.lieb(lam, N=N, neurons=[(0., lam, 4.)], sources=[(1.0, lam)]).finalize(); row['by hand'] = abs(ph.lieb_observables(s, lam)['capacitance'] / ref - 1)
        row['big'] = abs(brute_lieb(lam, 1024)['capacitance'] / ref - 1)
        out.append(row); save(out)
        print({k: float('%.1e' % v) for k, v in row.items()}, s.describe(), flush=True)
