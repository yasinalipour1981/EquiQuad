"""Run all benchmark problems with one common setting; results are stored after every problem."""
import argparse
import json
import statistics
import time
from pathlib import Path
import torch
from problems import DT, P

ap = argparse.ArgumentParser()
ap.add_argument('names', nargs='*')
ap.add_argument('--force', action='store_true')
ap.add_argument('--tol', type=float, default=1e-11)
ap.add_argument('--repeat', type=int, default=5)
ap.add_argument('--out', default=str(Path(__file__).parent / 'results' / 'tables.json'))
a = ap.parse_args()
torch.set_num_threads(4)
out = Path(a.out)
out.parent.mkdir(exist_ok=True)
done = json.loads(out.read_text()) if out.exists() else {}
P['F1']['build']().run()                                      # library warm-up
for name, p in P.items():
    if a.names and not any(name.startswith(n) for n in a.names) or name in done and not a.force:
        continue
    d = len(p['dom'])
    times = []
    for _ in range(a.repeat):
        t0 = time.perf_counter()
        net = p['build'](**({'N': 8} if d > 1 else {})).run(a.tol)
        times.append(time.perf_counter() - t0)
        if sum(times) > 20:
            break
    xs = [torch.linspace(l, h if h < 1e9 else 20.0, {1: 1000, 2: 60, 3: 20}[d], dtype=DT) for l, h in p['dom']]
    u = net(*xs, fun=p['out'])
    err = [float((ui - f(*torch.meshgrid(*xs, indexing='ij'))).norm() / f(*torch.meshgrid(*xs, indexing='ij')).norm()) for ui, f in zip(u, p['exact'])]
    c = net.error_estimate()
    done[name] = dict(table=p['table'], err=err, ref=p['ref'], N=net.N, estimate=c['estimate'], residual=c['residual'], stability=c['stability'], size=c['size'],
                      time=statistics.median(times), stats=net.stats, maps=net.describe())
    if 'J' in p:
        done[name].update(J=net.objective(), J_ref=p['J'])
    out.write_text(json.dumps(done, indent=1))
    print(f"{name:5s} N={net.N} err={['%.1e' % x for x in err]} ref={p['ref']} est={c['estimate']:.1e} t={1e3 * done[name]['time']:.1f}ms {('J=%.12f' % done[name]['J']) if 'J' in p else ''} {net.describe()}", flush=True)
