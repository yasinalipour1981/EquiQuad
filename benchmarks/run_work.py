"""Error against computing time for the four problems of Fig. 6: fixed N for the smooth problems, decreasing tolerance for the Lieb equation."""
import json, time
from pathlib import Path
import numpy as np, torch
from problems import DT, P
from equiquad import physics as ph
torch.set_num_threads(4)
RES = Path(__file__).parent / 'results'
out = {}


def timed(f, n):
    T = []
    for _ in range(n):
        t = time.perf_counter(); net = f(); T.append(time.perf_counter() - t)
    return net, float(np.median(T))


P['F1']['build']().run()                          # loads libraries before the clock starts
for name in ('F3', 'V5', 'ID7'):
    p = P[name]; g = torch.linspace(*p['dom'][0], 1000, dtype=DT); ex = p['exact'][0](g); out[name] = []
    for N in (4, 5, 6, 7, 8, 10, 12, 14, 16, 20):
        def solve():
            net = p['build'](N=N); net.error_estimate(); return net.finalize()
        net, t = timed(solve, 9); u = net(g, fun=p['out'])[0]
        out[name].append(dict(N=N, time=t, err=float((u - ex).norm() / ex.norm())))
    print(name, [(q['N'], '%.1fms' % (1e3 * q['time']), '%.0e' % q['err']) for q in out[name]], flush=True)
x = torch.linspace(0, 1, 1001, dtype=DT)
q = ph.lieb(.1, N=81, neurons=[(0., .1, 4.)]); q.fit_sources(); ex = q.finalize()(x)[0]; out['L0.1'] = []
for k in range(1, 12):
    net, t = timed(lambda: ph.lieb(.1, N=16).run(10.0 ** -k), 3); u = net(x)[0]
    out['L0.1'].append(dict(tol=10.0 ** -k, N=net.N[0], time=t, err=float((u - ex).norm() / ex.norm()), estimate=net.error_estimate()['estimate']))
    print(out['L0.1'][-1], flush=True)
(RES / 'work.json').write_text(json.dumps(out))
