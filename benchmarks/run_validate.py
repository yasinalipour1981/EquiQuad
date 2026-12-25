"""Independent checks of the results: python run_validate.py classical|states|lieb|control|gas|parallel

classical   computing times of the solvers in classical.py for the Lieb equation, the steep front, and the Yang-Yang equation
states      relative maximum-norm error of the state against the error estimate, for all problems with a known or independent solution
lieb        errors at fixed kernel width, error of the state, and source nodes against the integral of the kernel in closed form
control     residual of the dynamics on fresh nodes and second-order conditions for the control problems
gas         random states of the Bose gas that are not in the training set, against the uniform grid with FFT
parallel    times of EquiQuad under the conditions of the PINNIES runs: two threads, four processes at once"""
import json, math, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, '..'), HERE]
import numpy as np, torch
import classical as cl
from problems import DT, P
from equiquad import physics as ph
RES, pi = Path(HERE) / 'results', math.pi
LAM = (10., 1., .1, .01, .005, .002, .001, .0005, .0002, 1e-4, 1e-5, 1e-6)


def save(name, d):
    (RES / f'{name}.json').write_text(json.dumps(d))


def median_time(f, n=5):
    T = []
    for _ in range(n):
        t = time.perf_counter(); r = f(); T.append(time.perf_counter() - t)
    return r, float(np.median(T))


SERIES = [1, -0.4244131815783875620504, 0.06534548302432889522279, -0.00158769986550594498929, -0.00016846018782773903545, -0.0000208649733584017408, -3.16321421853736662e-6]


def lieb_reference(lam):
    """gamma and energy at given lam, without the package: expansion for a small gap with the weak-coupling series, or product integration."""
    if lam <= 1e-3:
        L = math.log(16 * pi / lam)
        C = 1 / (4 * lam) + (L - 1) / (4 * pi) + lam / (16 * pi ** 2) * (L ** 2 - 2) + lam ** 2 / (64 * pi ** 3) * (2 * L ** 2 - 1 - 3 * 1.2020569031595942)
        g = lam / C
        return dict(gamma=g, energy=sum(a * g ** (1 + k / 2) for k, a in enumerate(SERIES)), capacitance=C)
    ed = cl.graded(lam) if lam < 1 else np.linspace(0, 1, 3)
    return cl.lieb_product(lam, edges=np.sort(np.concatenate([ed, (ed[1:] + ed[:-1]) / 2])), p=20)


def job_classical():
    torch.set_num_threads(4); f = RES / 'classical.json'; out = json.loads(f.read_text()) if f.exists() else {}; parts = sys.argv[2:] or ['lieb', 'front', 'gas']
    if 'lieb' in parts:
        out['lieb'] = []
        for lam in LAM:
            ref = lieb_reference(lam); ed = cl.graded(lam) if lam < 1 else np.linspace(0, 1, 3); row = dict(lam=lam, **{k: float(ref[k]) for k in ('gamma', 'energy', 'capacitance')})
            for key, g in (('graded', lambda: cl.lieb_product(lam, edges=ed)), ('adaptive', lambda: cl.lieb_product(lam))):
                r, t = median_time(g, 3); row[key] = dict(N=len(r['y']), time=t, err=float(abs(r['energy'] / ref['energy'] - 1)), solves=r['solves'])
            out['lieb'].append(row); print(lam, row['graded'], row['adaptive'], flush=True)
    if 'front' in parts:
        out['front'] = []
        for k in (1e2, 1e3, 1e4, 1e5, 1e6):
            r, t = median_time(lambda: cl.front_panels(k), 3); x, w = cl.nodes(r['edges'], 16)
            ex = np.sin(2 * pi * x) + 1 / (1 + np.exp(np.clip(-k * (x - 0.5), -700, 700)))
            out['front'].append(dict(k=k, N=len(x), time=t, solves=r['solves'], err=float(np.sqrt(w @ (r['u'] - ex) ** 2 / (w @ ex ** 2))))); print(out['front'][-1], flush=True)
    if 'gas' in parts:
        out['gas'] = []
        for mu, c in ((1., 1.), (1., .1), (1., .01), (20., 1.), (20., .1), (20., .01)):
            ref = cl.yangyang_fft(mu, c); m = (ref['points'] - 1) // 2
            while m > 40:                                             # smallest grid with an error of the density below 1e-9
                r = cl.yangyang_fft(mu, c, m=int(m / 1.15), derivatives=False, tol=1e-11)
                if abs(r['n'] / ref['n'] - 1) > 1e-9: break
                m = int(m / 1.15)
            r, t = median_time(lambda: cl.yangyang_fft(mu, c, m=m, derivatives=False, tol=1e-11))
            out['gas'].append(dict(mu=mu, c=c, n=float(ref['n']), g2=float(ref['g2']), points=r['points'], products=r['products'], time=t, err=float(abs(r['n'] / ref['n'] - 1)))); print(out['gas'][-1], flush=True)
    save('classical', out)


def derivative(f, order, axis=0):
    """Derivative of an exact solution given as a torch function."""
    def g(*x):
        x = [a.clone().requires_grad_() for a in torch.broadcast_tensors(*x)]; y = f(*x)
        for _ in range(order):
            y, = torch.autograd.grad(y.sum(), x[axis], create_graph=True)
        return y.detach()
    return g


ORDER = dict(ID1=2, ID2=1, ID3=2, ID4=1, ID5=1, ID6=1, ID7=2, ID8=1, ID9=1, ID10=1, S4=2, S5=1)


def exact_state(name, p):
    """Exact fields of the network (highest derivatives, control and state densities) or None."""
    ex = p['exact']; r = math.sqrt(pi)
    if name in ('C1', 'C2', 'C5', 'C6'): return [derivative(ex[1], 1), ex[0]]
    if name == 'C3': return [lambda t: 0.75 * r * t, lambda t: 15 / 16 * r * t ** 2, ex[0]]
    if name == 'C7': return [lambda s, t: 4 * t ** 3 * torch.cos(s), ex[0]]
    if name[0] == 'P': return [derivative(ex[0], 1, 1)]
    return [derivative(f, ORDER[name]) if name in ORDER else f for f in ex] if ex else None


def job_states():
    torch.set_num_threads(4); out = {}
    for name, p in P.items():
        ex = exact_state(name, p)
        if ex is None or name == 'E3': continue
        d = len(p['dom']); net = p['build'](**({'N': 8} if d > 1 else {})).run(1e-11); c = net.error_estimate()
        if d == 1:                                                    # a third set of points: equally spaced in x, dense in q, and the ends
            a, b = p['dom'][0]; x = torch.linspace(a, min(b, 20.0), 1001, dtype=DT); q = net._op(net.theta, N=(997,)).xn
            xs = [torch.cat([x, q[q < 40]])]
        else:
            xs = [torch.linspace(l, h, {2: 61, 3: 21}[d], dtype=DT) for l, h in p['dom']]
        v = net(*xs); g = torch.meshgrid(*xs, indexing='ij')
        err = max(float((v[i] - f(*g)).abs().max()) for i, f in enumerate(ex)) / c['size']
        r = net.report(); out[name] = dict(table=p['table'], err=err, estimate=c['estimate'] / c['size'], status=r['status'], converged=bool(r['converged']), N=net.N, Q=r['Q'])
        print(f"{name:5s} state error {err:.1e} estimate {out[name]['estimate']:.1e} ratio {out[name]['estimate'] / max(err, 1e-17):.1f} {r['status']}", flush=True)
    save('states', out)
    z = [(k, v['estimate'] / max(v['err'], 1e-17)) for k, v in out.items()]
    print('estimate below state error:', [(k, float('%.2g' % r), float('%.1e' % out[k]['err'])) for k, r in z if r < 1])


def job_lieb():
    """Lieb equation: errors at fixed lam against independent solutions, and the source nodes against the closed form of the kernel integral."""
    torch.set_num_threads(4); out = {}; todo = [float(a) for a in sys.argv[2:]] or LAM
    for lam in todo:
        net = ph.lieb(lam).run(1e-10); o, c, ref = ph.lieb_observables(net, lam), net.error_estimate(), lieb_reference(lam)
        ed = cl.graded(lam) if lam < 1 else np.linspace(0, 1, 3); r = cl.lieb_product(lam, edges=np.sort(np.concatenate([ed, (ed[1:] + ed[:-1]) / 2])), p=20)
        err = float(np.abs(net(torch.tensor(r['y']))[0].numpy() - r['u']).max() / np.abs(r['u']).max())
        op = net._op(net.theta, net.fine()); y = op.xn; ker = lambda y, t, d: lam / pi * (1 / (lam ** 2 + d ** 2) + 1 / (lam ** 2 + (2 - y - t) ** 2))
        mass = op.fredholm(ker, op.field(torch.ones_like(y)), source=0).n; exact = (torch.atan(y / lam) + torch.atan((2 - y) / lam)) / pi
        q = net.report(); out[str(lam)] = dict(energy=o['energy'], gamma=o['gamma'], err_energy=float(abs(o['energy'] / ref['energy'] - 1)), err_gamma=float(abs(o['gamma'] / ref['gamma'] - 1)), err=err, estimate=c['estimate'] / c['size'],
                                              kernel=float((mass - exact).abs().max()), status=q['status'], converged=bool(q['converged']), N=net.N[0], Q=q['Q'], history=net.history)
        print(lam, {k: (float('%.2g' % v) if isinstance(v, float) else v) for k, v in out[str(lam)].items() if k != 'history'}, flush=True)
        f = RES / 'lieb_check.json'; save('lieb_check', (json.loads(f.read_text()) if f.exists() else {}) | out)


def job_control():
    """Residual of the dynamics on fresh nodes and second-order conditions of the discrete problems.

    primal: nodal values of the highest derivatives of the states and of the controls, and unknown numbers. The Hessian of the Lagrangian with
    respect to them is projected onto the null space of the Jacobian of the constraints. The inertia of the whole matrix is a second test:
    with as many positive eigenvalues as primal variables and as many negative ones as constraints both conditions hold.
    shift: relative change of the Hessian at another state. If it is zero, the problem is a quadratic program, and with cost >= 0, the smallest
    eigenvalue of the Hessian of the cost, it is convex, so its minimum is global."""
    torch.set_num_threads(4); out = {}
    for name in ('C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7'):
        p = P[name]; d = len(p['dom']); net = p['build'](**({'N': 8} if d > 1 else {})).run(1e-11); M = net.fine()
        op = net._op(net.theta, M); w = net.lift(net.state, M); op.k = 0; v, z = net._unpack(w, M)
        dyn = net.dyn(op, [op.field(a) for a in v[:net.ny]], z[:net.ns]); eqs = dyn[0] if isinstance(dyn, tuple) else dyn
        res = max(float(e.n.abs().max()) for e in eqs) / float(v[:net.ny].abs().max())
        op = net._op(net.theta); hess = lambda w, o: torch.func.hessian(lambda a: net._lagrangian(o, a, net.N))(w); H = hess(net.state, op)
        shift = float((hess(net.state + torch.sin(torch.arange(len(net.state), dtype=DT)), net._op(net.theta)) - H).abs().max() / H.abs().max())      # zero for linear dynamics and a quadratic cost
        W = net._weights(op).reshape(-1); D = torch.cat([W.repeat(net.nf), torch.ones(net.nz, dtype=DT)]) ** -0.5
        H = D[:, None] * (H + H.T) / 2 * D; ev = torch.linalg.eigvalsh(H); n = len(W); pos, neg = int((ev > 0).sum()), int((ev < 0).sum())
        a = torch.zeros(len(D), dtype=torch.bool); a[:net.ny * n] = True; a[net.nf * n:net.nf * n + net.ns] = True      # primal variables
        A = H[~a][:, a]; assert float(H[~a][:, ~a].abs().max()) == 0; _, sv, Vh = torch.linalg.svd(A); Z = Vh[len(sv):].T
        red = torch.linalg.eigvalsh(Z.T @ H[a][:, a] @ Z)                                                               # Hessian on the null space
        out[name] = dict(residual=res, primal=net.ny * n + net.ns, constraints=net.nc * n + net.nm, rank=int((sv > 1e-10 * sv[0]).sum()), jacobian=[float(sv[-1]), float(sv[0])], reduced=[float(red[0]), float(red[-1])], positive=pos, negative=neg, smallest=float(ev.abs().min()), shift=shift, cost=float(torch.linalg.eigvalsh(H[a][:, a])[0]), J=net.objective(), estimate=net.report()['estimate'])
        print(name, out[name], flush=True)
    J, f = cl.delay_reference(); net = P['C4']['build']().run(1e-11); s = torch.linspace(0, 1, 101, dtype=DT); y = net(s); Y = np.array([f(float(a)) for a in s])
    ex = np.stack([1 - Y[:, 2], Y[:, 0] - Y[:, 3], -Y[:, 2], -Y[:, 3]]); out['C4'].update(J_ref=J, err=float(np.abs(y[:4].numpy() - ex).max() / np.abs(ex).max()))
    s = torch.linspace(0, 1, 1001, dtype=DT); y = [a.numpy() for a in net(s, fun=P['C4']['out'])]; Y = np.array([f(float(a)) for a in s]).T      # relative L2 errors
    r = lambda a, b: float(np.linalg.norm(np.concatenate(a) - np.concatenate(b)) / np.linalg.norm(b)); out['C4']['l2'] = [r(y[:2], -Y[2:4]), r(y[2:], Y[:2])]
    print('delay problem: cost', out['C4']['J'], 'reference', J, 'state error', out['C4']['err'], 'relative L2 errors of control and state', out['C4']['l2']); save('control_check', out)


def _gas(a):
    from run_gas import state
    torch.set_num_threads(1); mu, c = a
    t = time.perf_counter(); s = state(mu, c); t = time.perf_counter() - t; t1 = time.perf_counter(); r = cl.yangyang_fft(mu, c); t1 = time.perf_counter() - t1
    return dict(mu=mu, c=c, est=s['est'], N=s['N'], trained=bool(s['trained']), time=t, time_fft=t1, points=r['points'], **{k: float(abs(s[k] / r[k] - 1)) for k in ('p', 'n', 'g2')}, g2_abs=float(abs(s['g2'] - r['g2'])))


def job_gas(n=1000):
    """Random states drawn from the parameter range with a new seed, solved with predicted maps and with the uniform grid."""
    from train_maps import YY
    rng = np.random.default_rng(2026); S = [YY['sampler'](rng) for _ in range(n)]
    members = {tuple(p) for p, _ in json.loads((RES / 'members_yy.json').read_text())}; assert not members & set(S)
    with ProcessPoolExecutor(12) as pool: R = list(pool.map(_gas, S, chunksize=8))
    save('gas_check', R); near = min(min(math.hypot(math.asinh(a) - math.asinh(m), math.log10(b / c)) for m, c in members) for a, b in S)
    print(n, 'states,', len(members), 'members in the training set, none in common; smallest distance', near)
    for sel, lab in ((lambda q: not q['trained'], 'predicted maps'), (lambda q: q['trained'], 'extra training')):
        r = [q for q in R if sel(q)]; print(lab, len(r), 'N', {k: sum(q['N'] == k for q in r) for k in sorted({q['N'] for q in r})})
        for k in ('p', 'n', 'g2', 'g2_abs', 'est'):
            if r: v = np.array([q[k] for q in r]); print(f'   {k:6s} median {np.median(v):.1e} 90% {np.quantile(v, .9):.1e} 99% {np.quantile(v, .99):.1e} largest {v.max():.1e} at', [(round(q['mu'], 3), round(q['c'], 4)) for q in r if q[k] == v.max()][0])


def _four(name):
    torch.set_num_threads(2); f = (lambda: ph.lieb(.1, N=16).run(1e-11)) if name == 'L0.1' else (lambda: P[name]['build']().run(1e-11)); f()
    return name, median_time(f, 15 if name != 'L0.1' else 3)[1]


def job_parallel():
    out = {}
    with ProcessPoolExecutor(4) as pool:
        for name in ('F3', 'V5', 'ID7', 'L0.1'):
            T = [t for _, t in pool.map(_four, [name] * 4)]; out[name] = float(np.median(T)); print(name, ['%.4f' % t for t in T], flush=True)
    save('parallel', out)


if __name__ == '__main__':
    globals()['job_' + sys.argv[1]]()
