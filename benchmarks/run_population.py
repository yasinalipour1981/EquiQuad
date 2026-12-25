"""Volterra population model kap D^a u = u - u^2 - u int_0^x u, u(0) = 0.1 on [0, 5] (Table 4, Table 5, and Fig. 6 of the reference)."""
import json, math, os, sys, time
from pathlib import Path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np, torch
from numpy.polynomial.chebyshev import Chebyshev
from equiquad import EquilibriumNet
torch.set_num_threads(4)
OUT = Path(__file__).parent / 'results' / f'population_{sys.argv[1] if len(sys.argv) > 1 else "all"}.json'
REF1 = {.1: 9.6e-6, .2: 7.3e-6, .3: 1.8e-5, .4: 1.9e-5, .5: 1.3e-5, .6: 4.5e-6, .7: 2.9e-5}
REFH = {.1: (.1505153, .7588335), .2: (.3030323, .6357329), .3: (.4845465, .5483516), .4: (.6625668, .4766913), .5: (.8500853, .4233439), .6: (1.0031014, .3807871), .7: (1.1596169, .3481352)}


def build(kap, a, **k):
    u = lambda o, w: 0.1 + (o.int(w) if a == 1 else o.frac_int(w, a))
    def res(o, v, z):
        y = u(o, v[0])
        return kap * v[0] - y + y ** 2 + y * o.int(y)
    return EquilibriumNet((0, 5), res, N=24, edge=None if a == 1 else 'left', r=1.0 if a == 1 else 1 / a, **k), lambda o, v, z: u(o, v[0])


done = json.loads(OUT.read_text()) if OUT.exists() else {}
prev = None
for a in (1.0, 0.5) if len(sys.argv) < 2 else (float(sys.argv[1]),):
    for kap in (.7, .6, .5, .4, .3, .2, .1, .05, .02, .01):
        key = f'{a}/{kap}'
        if key in done and '--force' not in sys.argv: continue
        T = []
        for _ in range(3):
            t = time.perf_counter(); net, u = build(kap, a)
            if prev is not None: net.warm(prev)
            net.run(1e-11); T.append(time.perf_counter() - t)
        prev, t = net, float(np.median(T))
        x = np.linspace(0, 5, 2001); y = net(x, fun=u).numpy(); m = float(x[y.argmax()])
        r = Chebyshev.interpolate(lambda s: net(s, fun=u).numpy(), 16, domain=[.85 * m, 1.15 * m]).deriv().roots()      # position from the zero of the derivative:
        s = float(min(r[abs(r.imag) < 1e-9].real, key=lambda v: abs(v - m))); top = float(net(np.array([s]), fun=u))   # comparing values finds only half of its digits
        c = net.error_estimate()
        done[key] = dict(xmax=s, umax=top, N=net.N[0], time=t, estimate=c['estimate'], maps=net.describe(), u=y[::10].tolist())
        ex = 1 + kap * math.log(kap / (1 + kap - .1))
        extra = f"exact {ex:.12f} err {abs(done[key]['umax'] - ex):.1e} PINNIES {REF1.get(kap)}" if a == 1 else f'PINNIES {REFH.get(kap)}'
        print(f"a={a} kap={kap} N={net.N[0]} xmax={s:.12f} umax={top:.12f} {extra} est={c['estimate']:.1e} t={t:.2f}s {net.describe()}", flush=True)
        OUT.write_text(json.dumps(done))
