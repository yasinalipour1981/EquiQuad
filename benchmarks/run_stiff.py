"""Steep front of the reference (Fig. 5 there) with k = 1e2 ... 1e6, and the wall times used in Fig. 6 of this paper."""
import json, math, statistics, time
from pathlib import Path
import numpy as np, torch
from problems import DT, P
from equiquad import physics as ph
torch.set_num_threads(4)
RES = Path(__file__).parent / 'results'
x = torch.linspace(0, 1, 1001, dtype=DT)
out = dict(x=x.tolist(), curves={}, nodes={}, conv={}, width={}, time={}, err={}, N={}, estimate={})
P['F1']['build']().run()
for k in (1e2, 1e3, 1e4, 1e5, 1e6):
    p = P[f'K{k:.0e}'.replace('+0', '')]; t0 = time.perf_counter(); net = p['build']().run(1e-11); t0 = time.perf_counter() - t0
    ex = p['exact'][0](x); u = net(x)[0]; key = str(k)
    out['curves'][key], out['nodes'][key], out['width'][key] = u.tolist(), net._op(net.theta).x.n.tolist(), net.describe()['neurons'][0][1]
    out['time'][key], out['err'][key], out['N'][key], out['estimate'][key] = t0, float((u - ex).norm() / ex.norm()), net.N[0], net.error_estimate()['estimate']
    r = dict(N=[], trained=[], identity=[])
    # fine sampling of the front for the error, so that narrow layers are seen
    s = torch.cat([x, 0.5 + torch.tensor(np.concatenate([-np.logspace(-9, -0.4, 300), np.logspace(-9, -0.4, 300)]), dtype=DT)]).sort()[0]; es = p['exact'][0](s)
    for N in (16, 24, 36, 54, 81, 121, 181, 271):
        a = p['build'](N=N); a.maps, a.theta = list(net.maps), net.theta.clone(); a.finalize(); b = p['build'](N=N).finalize()
        r['N'].append(N); r['trained'].append(float((a(s)[0] - es).norm() / es.norm())); r['identity'].append(float((b(s)[0] - es).norm() / es.norm()))
    out['conv'][key] = r
    print(f"k={k:g} N={net.N[0]} err={out['err'][key]:.1e} est={out['estimate'][key]:.1e} t={t0:.2f}s width={out['width'][key]:.2e} pi/k={math.pi / k:.2e}", ['%.0e' % v for v in r['trained']], flush=True)
(RES / 'stiff.json').write_text(json.dumps(out))
tim = {}
jobs = {n: P[n]['build'] for n in ('F1', 'F3', 'V4', 'V5', 'ID7', 'E3', 'K1e2')} | {'L1': lambda: ph.lieb(1.), 'L0.1': lambda: ph.lieb(.1), 'L0.01': lambda: ph.lieb(.01)}
for n, b in jobs.items():
    T = []
    for _ in range(9 if n[0] not in 'KL' else 3): t = time.perf_counter(); net = b().run(1e-11); T.append(time.perf_counter() - t)
    if n[0] == 'L':
        q = ph.lieb(float(n[1:]), N=81, neurons=[(0., float(n[1:]), 4.)]); q.fit_sources(); q.finalize(); f = lambda n_: n_(x)[0]; ex = f(q); u = f(net)
    else:
        p = P[n]; g = torch.linspace(*p['dom'][0], 1000, dtype=DT); ex = p['exact'][0](g); u = net(g, fun=p['out'])[0]
    tim[n] = dict(time=statistics.median(T), err=float((u - ex).norm() / ex.norm()), N=net.N[0]); print(n, tim[n], flush=True)
(RES / 'timing.json').write_text(json.dumps(tim))
