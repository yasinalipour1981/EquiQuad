"""Yang-Yang thermodynamics with the conditioning network: python run_gas.py map|limits|dense|fit|outside"""
import json, math, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, '..'), HERE]
import numpy as np, torch
import classical as cl
from eval_maps import load
from equiquad import physics as ph
from equiquad.parametric import member
RES, pi = Path(HERE) / 'results', math.pi
_net = {}


def state(mu, c, N=54, tol=1e-7, ladder=(54, 81, 121)):
    """Observables with maps from the network; N is raised until the relative estimate is below tol."""
    torch.set_num_threads(1)
    if 'f' not in _net:
        _net['f'], _net['n'], _ = load('yy')
    f, n = _net['f'], _net['n']
    th = n(torch.tensor([f['features'](mu, c)], dtype=torch.float64))[0].detach()
    for N in ladder:
        net = member(f['build'], (mu, c), th, N).finalize()
        q = net.error_estimate()
        if q['estimate'] < tol * q['size']:
            break
    trained = q['estimate'] > tol * q['size']
    if trained:                                   # maps of this member are trained, starting from the prediction
        net = member(f['build'], (mu, c), th, ladder[0]).run(tol / 10)
        q, N = net.error_estimate(), net.N[0]
    return ph.yangyang_observables(net, c) | dict(est=q['estimate'] / q['size'], N=N, mu=mu, c=c, trained=trained)


def _st(a):
    return state(*a)


def _fft(a):
    torch.set_num_threads(1)
    return cl.yangyang_fft(*a, derivatives=False)['n']


def dense(mu, c, n, tol=1e-13):
    """Reference method: Gauss-Legendre Nystrom discretisation on shared nodes with Newton iteration."""
    K = math.sqrt(2 * max(mu, 0) + 45)
    x, w = np.polynomial.legendre.leggauss(n); x, w = K * (x + 1) / 2, K * w / 2
    A = c / pi * (1 / (c * c + (x[:, None] - x) ** 2) + 1 / (c * c + (x[:, None] + x) ** 2)) * w
    e = x * x - mu
    for it in range(60):
        F = e - x * x + mu + A @ np.logaddexp(0, -e); f = 1 / (1 + np.exp(np.clip(e, -700, 700)))
        J = np.eye(n) - A * f
        d = np.linalg.solve(J, -F); s = 1.0
        while s > 1e-3:
            en = e + s * d; Fn = en - x * x + mu + A @ np.logaddexp(0, -en)
            if np.linalg.norm(Fn) < (1 - .1 * s) * np.linalg.norm(F) or np.abs(F).max() < 1e-10: break
            s /= 2
        e = en
        if np.abs(d).max() < tol * (1 + np.abs(e).max()): break
    f = 1 / (1 + np.exp(np.clip(e, -700, 700)))
    dm = np.linalg.solve(np.eye(n) - A * f, -np.ones(n))
    return dict(p=w @ np.logaddexp(0, -e) / pi, n=-(w * f) @ dm / pi, it=it + 1)


class Trap:
    """87Rb on an atom chip in the local density approximation: transverse 3280 Hz, axial 8.5 Hz, scattering length 5.24 nm.

    Atoms in the transverse ground state follow the Yang-Yang equation, the transverse excited states are independent ideal Bose gases."""
    hb, kB, m = 1.054571817e-34, 1.380649e-23, 86.909180527 * 1.66053906660e-27
    wt, wz, a = 2 * pi * 3280., 2 * pi * 8.5, 5.24e-9

    def __init__(self, pool):
        self.pool, self.count = pool, 0
        self.z = np.linspace(-150, 150, 121)                                             # micrometres
        self.c = 2 * self.a * self.m * self.wt / self.hb                                 # m g / hbar^2 with g = 2 hbar w a
        self.V = 0.5 * self.m * self.wz ** 2 * (self.z * 1e-6) ** 2 / self.kB * 1e9      # nK
        self.E = self.hb * self.wt / self.kB * 1e9                                       # transverse level spacing in nK

    def kT(self, T):
        return math.sqrt(2 * self.m * self.kB * T * 1e-9) / self.hb                      # T in nK

    def excited(self, T, mu):
        """Density of the transverse levels j >= 1, with weight j + 1 and chemical potential mu - j E, and its derivatives in T and mu."""
        j, l = np.arange(1.0, 81)[:, None, None], np.arange(1.0, 401)[None, :, None]
        a = np.minimum((mu - j * self.E) / T, -0.05); e = np.exp(l * a) * (j + 1) * self.kT(T) / (2 * math.sqrt(pi)) * 1e-6
        n, s = (e / np.sqrt(l)).sum((0, 1)), (e * np.sqrt(l)).sum(1)
        return n, (n / 2 - (s * a[:, 0]).sum(0)) / T, s.sum(0) / T

    def profile(self, T, mu0, grad=False):
        return self.profiles([(T, mu0)], grad)[0]

    def profiles(self, par, grad=False):
        """Profiles for a list of pairs (T, mu0); all solutions are distributed to the processes at once."""
        jobs = [(float(v), self.c / self.kT(T)) for T, mu0 in par for v in np.maximum((mu0 - self.V[:61]) / T, -6.0)]
        R = list(self.pool.map(_st, jobs, chunksize=4 if len(par) == 1 else 16)); self.count += len(R)
        return [self._profile(T, mu0, R[61 * i:61 * i + 61], grad) for i, (T, mu0) in enumerate(par)]

    def _profile(self, T, mu0, R, grad):
        """k_T n(mu0 / T - V / T, c / k_T) plus the excited states in atoms per micrometre; with grad also dn/dT and dn/dmu0."""
        k, u = self.kT(T), (mu0 - self.V[:61]) / T                                       # the profile is symmetric
        c, uc = self.c / k, np.maximum(u, -6.0)                                          # dilute wings: n proportional to exp(mu / T)
        n, dm, dc = (np.array([r[q] for r in R]) * np.exp(u - uc) * k * 1e-6 for q in ('n', 'n_mu', 'n_c'))
        dm = np.where(u < uc, n, dm)
        both = lambda a: np.concatenate([a, a[-2::-1]])
        x, xT, xm = self.excited(T, mu0 - self.V[:61])
        return both(n + x) if not grad else (both(n + x), both((n / 2 - dm * u - dc * c / 2) / T + xT), both(dm / T + xm))

    def independent(self, T, mu0):
        """The same profile from the solver in classical.py, also in the dilute wings."""
        k = self.kT(T); n = np.array(list(self.pool.map(_fft, [((mu0 - v) / T, self.c / k) for v in self.V[:61]], chunksize=4))) * k * 1e-6
        n = n + self.excited(T, mu0 - self.V[:61])[0]
        return np.concatenate([n, n[-2::-1]])

    def coverage(self, clean, sig, p, s, rng, samples=5000, m=6, subset=100):
        """Fits to many noise samples with a Chebyshev interpolant of the profile on p +- 6 s, of degree m - 1 in T and in mu0.

        Returns the fitted parameters in units of s, the share of samples whose 95% region contains p, and two differences from the complete
        solution for the first samples: of the profile, relative to the peak, and of the fitted parameters, in units of s (one more Gauss-Newton step)."""
        ch = np.polynomial.chebyshev; t = np.cos(np.pi * (np.arange(m) + 0.5) / m); V = np.linalg.inv(ch.chebvander(t, m - 1)); D = ch.chebder(np.eye(m))
        G = np.array(self.profiles([(p[0] + 6 * s[0] * a, p[1] + 6 * s[1] * b) for a in t for b in t])).reshape(m, m, -1); C = np.einsum('ai,bj,ijz->abz', V, V, G)
        ev = lambda A, B: np.einsum('na,nb,abz->nz', A, B, C, optimize=True); van = lambda x: (ch.chebvander(x, m - 1), ch.chebvander(x, m - 2) @ D)
        data, X = clean + sig * rng.standard_normal((samples, len(clean))), np.zeros((samples, 2))
        for it in range(8):
            (A, dA), (B, dB) = van(X[:, 0]), van(X[:, 1]); J = np.stack([ev(dA, B), ev(A, dB)], 2) / sig; r = (data - ev(A, B)) / sig
            X = np.clip(X + np.linalg.solve(np.einsum('nzi,nzj->nij', J, J), np.einsum('nzi,nz->ni', J, r)[..., None])[..., 0], -1, 1)
        (A, _), (B, _) = van(X[:subset, 0]), van(X[:subset, 1]); E, diff = ev(A, B), []
        for (n, dT, dm), d, n0 in zip(self.profiles(p + 6 * s * X[:subset], grad=True), data, E):
            step = np.linalg.lstsq(np.stack([dT, dm], 1) / sig, (d - n) / sig, rcond=None)[0]
            diff.append((np.abs(n - n0).max() / clean.max(), np.abs(step / s).max()))
        return 6 * X, float((np.einsum('nzi,ni->nz', J, X) ** 2).sum(1).__le__(5.991).mean()), np.max(diff, 0).tolist()

    def fit(self, data, sig, p, verbose=False):
        """Damped Gauss-Newton iteration for (T, mu0); a step that raises chi^2 is halved. Stops at 1% of the standard errors."""
        for it in range(20):
            n, dT, dm = self.profile(*p, grad=True); J = np.stack([dT, dm], 1) / sig; r = (data - n) / sig
            d = np.linalg.lstsq(J, r, rcond=None)[0]
            d *= min(1.0, .4 * p[0] / max(abs(d[0]), 1e-12), .5 * p[0] / max(abs(d[1]), 1e-12))
            if verbose:
                print(it, p, 'chi2', r @ r, 'step', d, flush=True)
            self.cov = np.linalg.inv(J.T @ J); err = np.sqrt(np.diag(self.cov))
            if np.abs(d / err).max() < 1e-2:
                break
            while np.abs(d / err).max() > 1e-2 and ((data - self.profile(*(p + d))) ** 2).sum() / sig ** 2 > r @ r:
                d = d / 2
            p = p + d
        return p + d, err, float(r @ r / (len(data) - 2)), n, it + 1


if __name__ == '__main__':
    job = sys.argv[1]
    if job == 'map':
        M = np.sinh(np.linspace(math.asinh(-6), math.asinh(100), 72)); C = 10 ** np.linspace(-2, 2, 61)
        t = time.perf_counter()
        with ProcessPoolExecutor(10) as pool:
            R = list(pool.map(_st, [(float(m), float(c)) for m in M for c in C], chunksize=16))
        t = time.perf_counter() - t
        out = {k: np.array([r[k] for r in R]).reshape(len(M), len(C)).tolist() for k in ('p', 'n', 'g2', 'est', 'N', 'trained')}
        e = np.array(out['est']); N = np.array(out['N'])
        print(f"{e.size} states in {t:.1f}s wall; estimate median {np.median(e):.1e} 99% {np.quantile(e, .99):.1e} worst {e.max():.1e}; N=54:{(N == 54).mean():.3f} 81:{(N == 81).mean():.3f} other:{(N > 81).mean():.3f}; trained individually {np.sum(out['trained'])}; g2 range {np.min(out['g2']):.3e} {np.max(out['g2']):.4f}")
        (RES / 'gas_map.json').write_text(json.dumps(dict(mu=M.tolist(), c=C.tolist(), wall=t, **out)))
    if job == 'limits':                           # known limits: thermal Bose gas, Tonks gas, Luttinger liquid at low temperature
        from scipy.integrate import quad
        from scipy.optimize import brentq
        out = []

        def add(name, mu, c, value, ref, s, check):
            assert not s['trained']; r = cl.yangyang_fft(mu, c)
            out.append(dict(limit=name, mu=mu, c=c, gamma=c / s['n'], tau=1 / s['n'] ** 2, value=value, ref=ref, check=check(r), est=s['est'], N=s['N'], n=s['n'], p=s['p'], dn=s['n'] / r['n'] - 1, dp=s['p'] / r['p'] - 1))
            print(f"{name} mu={mu} c={c} gamma={c / s['n']:.3g} tau={1 / s['n'] ** 2:.3g} value {value:.10g} independent {out[-1]['check']:.10g} limit {ref:.10g} difference {value / ref - 1:.2e} N={s['N']} estimate {s['est']:.1e} relative differences of n {out[-1]['dn']:.1e} and p {out[-1]['dp']:.1e}", flush=True)

        def ground(g):                                # e(gamma) by product integration, without the package
            f = lambda l: cl.lieb_product(math.exp(l), edges=cl.graded(math.exp(l)) if l < 0 else np.linspace(0, 1, 3), p=20)
            l = brentq(lambda l: math.log(f(l)['gamma'] / g), math.log(.3 * math.sqrt(g) + .1 * g), math.log(1.5 * math.sqrt(g) + g), xtol=1e-15, rtol=1e-15)
            return f(l)['energy']
        solve_ = lambda mu, c: state(mu, c, tol=1e-11, ladder=(121,))      # predicted maps with 121 nodes
        for mu, c in ((-1., .01), (-3., .01)):        # n = n_Bose(mu - 4 c n), Hartree-Fock shift
            s = solve_(mu, c); nb = lambda m: quad(lambda k: 1 / np.expm1(k * k - m) / pi, 0, 12, epsabs=1e-13)[0]
            add('bose', mu, c, s['n'], brentq(lambda n: nb(mu - 4 * c * n) - n, 1e-6, 1), s, lambda r: r['n'])
        for mu, c in ((5., 100.), (50., 100.)):       # p = p_Fermi(mu + 2 p / c), n = n_F / (1 - 2 n_F / c): first correction in 1 / c
            s = solve_(mu, c); K = math.sqrt(2 * mu + 45); pt = [math.sqrt(mu)]
            pf = lambda m: quad(lambda k: np.logaddexp(0, m - k * k) / pi, 0, K, points=pt, limit=400, epsabs=1e-13)[0]
            nf = lambda m: quad(lambda k: 1 / (1 + math.exp(min(k * k - m, 700))) / pi, 0, K, points=pt, limit=400, epsabs=1e-13)[0]
            m = mu + 2 * brentq(lambda q: pf(mu + 2 * q / c) - q, 0, 1e4) / c
            add('fermi', mu, c, s['n'], nf(m) / (1 - 2 * nf(m) / c), s, lambda r: r['n'])
        for mu, c in ((100., .1), (100., 1.), (100., 10.)):      # thermal part of f / n^3 against -pi / (6 v n^3), T = 1
            s = solve_(mu, c); g, n = c / s['n'], s['n']
            L = lambda l: ph.lieb_observables(ph.lieb(math.exp(l)).run(1e-12), math.exp(l))
            l = brentq(lambda l: math.log(L(l)['gamma'] / g), math.log(.3 * math.sqrt(g) + .1 * g), math.log(1.5 * math.sqrt(g) + g), xtol=1e-9)
            q = [L(l + h) for h in (-.02, -.01, 0, .01, .02)]
            cf = np.polyfit(np.array([v['gamma'] for v in q]) / g - 1, [v['energy'] for v in q], 4); e0, e1, e2 = cf[-1], cf[-2] / g, 2 * cf[-3] / g ** 2
            v = math.sqrt(2 * n * (6 * n * e0 - 4 * c * e1 + c * c * e2 / n))
            add('luttinger', mu, c, (mu * n - s['p']) / n ** 3 - e0, -pi / 6 / v / n ** 3, s, lambda r: (mu * r['n'] - r['p']) / r['n'] ** 3 - ground(c / r['n']))
        (RES / 'gas_limits.json').write_text(json.dumps(out))
    if job == 'dense':
        torch.set_num_threads(4); out = []
        for mu, c in ((1., 1.), (1., .1), (1., .01), (20., 1.), (20., .1), (20., .01)):
            net = ph.yangyang(mu, c); t0 = time.perf_counter(); net.run(1e-10); t_ind = time.perf_counter() - t0
            ref = cl.yangyang_fft(mu, c)
            t0 = time.perf_counter(); s = state(mu, c, tol=1e-7); s = state(mu, c, tol=1e-7); torch.set_num_threads(4)
            T = []
            for _ in range(5): t0 = time.perf_counter(); s = state(mu, c, tol=1e-7); torch.set_num_threads(4); T.append(time.perf_counter() - t0)
            row = dict(mu=mu, c=c, n=ref['n'], N=s['N'], err=abs(s['n'] / ref['n'] - 1), time=float(np.median(T)), t_individual=t_ind, err_individual=abs(ph.yangyang_observables(net, c)['n'] / ref['n'] - 1), est=s['est'], dense=[])
            for n in (50, 100, 200, 400, 800, 1600, 3200, 6400):
                t0 = time.perf_counter(); d = dense(mu, c, n); t = time.perf_counter() - t0
                row['dense'].append((n, abs(d['n'] / ref['n'] - 1), t))
                if row['dense'][-1][1] < 1e-9: break
            out.append(row)
            print(f"mu={mu} c={c} net N={s['N']} err={row['err']:.1e} est={s['est']:.1e} {1e3 * row['time']:.0f}ms individual {t_ind:.1f}s err={row['err_individual']:.0e} | dense", [(n, '%.0e' % e, '%.2fs' % t) for n, e, t in row['dense']], flush=True)
            (RES / 'gas_dense.json').write_text(json.dumps(out))
    if job == 'fit':                              # data from the independent solver, fits with predicted maps
        with ProcessPoolExecutor(8) as pool, ProcessPoolExecutor(16) as large:
            list(pool.map(_st, [(0., 1.)] * 8)); list(large.map(_st, [(0., 1.)] * 16))
            trap, big, rng, out = Trap(pool), Trap(large), np.random.default_rng(7), []
            z = trap.z
            for T, mu0 in ((140., 45.), (75., 60.), (300., -30.)):
                clean = big.independent(T, mu0); sig = .03 * clean.max(); own = trap.profile(T, mu0)
                data = clean + sig * rng.standard_normal(len(z))
                t0 = time.perf_counter(); trap.count = 0
                p, s, chi2, n, it = trap.fit(data, sig, np.array([200., 0.])); t, solves = time.perf_counter() - t0, trap.count
                p0, s0 = trap.fit(clean, sig, p)[:2]; cov = trap.cov.tolist()      # without noise the exact values must come back
                D, share, check = big.coverage(clean, sig, np.array([T, mu0]), s0, rng)
                out.append(dict(T=T, mu0=mu0, fit=p.tolist(), sigma=s.tolist(), chi2=chi2, it=it, solves=solves, time=t, data=data.tolist(), model=n.tolist(), clean=clean.tolist(), excited=trap.excited(T, mu0 - trap.V)[0].tolist(),
                                c=trap.c / trap.kT(T), cov=cov, exact=p0.tolist(), scaled=np.round(D, 5).tolist(), share=share, interpolant=check, rms=np.sqrt((D ** 2).mean(0)).tolist(), profile=float(np.abs(own - clean).max() / clean.max())))
                print(f"T={T} mu0={mu0} c/k_T={out[-1]['c']:.4f} fit T={p[0]:.2f}+-{s[0]:.2f} mu0={p[1]:.2f}+-{s[1]:.2f} chi2={chi2:.2f} iterations={it} solves={solves} time={t:.1f}s excited {out[-1]['excited'][60] / clean[60]:.2f}"
                      f" | profile against independent solver {out[-1]['profile']:.1e} | without noise {p0[0] - T:.1e} {p0[1] - mu0:.1e} | {len(D)} samples: exact values in the 95% region {100 * share:.1f}%, scaled errors mean {D.mean(0).round(2)} rms {np.sqrt((D ** 2).mean(0)).round(3)}, interpolant against complete solution: profile {check[0]:.1e} of the peak, parameters {check[1]:.1e} standard errors", flush=True)
                (RES / 'gas_fit.json').write_text(json.dumps(dict(z=z.tolist(), cases=out)))
    if job == 'outside':                          # parameters outside the trained range: the estimate must notice it
        out = []
        f, n = load('yy')[:2]
        for mu, c in ((100., .01), (150., .01), (300., .01), (100., .005), (100., .002), (20., .002), (1., .001), (300., 1.), (1000., 1.), (20., 1000.)):
            th = n(torch.tensor([f['features'](mu, c)], dtype=torch.float64))[0].detach()
            q = member(f['build'], (mu, c), th, 54).finalize().error_estimate(); t0 = time.perf_counter(); s = state(mu, c)
            out.append(dict(mu=mu, c=c, first=q['estimate'] / q['size'], final=s['est'], trained=bool(s['trained']), N=s['N'], time=time.perf_counter() - t0))
            print({k: (float('%.2g' % v) if isinstance(v, float) else v) for k, v in out[-1].items()}, flush=True)
        (RES / 'gas_outside.json').write_text(json.dumps(out))
