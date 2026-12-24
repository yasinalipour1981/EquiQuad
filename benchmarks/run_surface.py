"""Pointwise errors of EquiQuad for two two-dimensional equations of the reference (Table B.4), on the grid of the PINNIES runs."""
import json, time
from pathlib import Path
import numpy as np, torch
from problems import DT, P
torch.set_num_threads(4)
RES = Path(__file__).parent / 'results'
x, y = torch.linspace(0, 1, 41, dtype=DT), torch.linspace(0, 2, 41, dtype=DT)
X, Y = torch.meshgrid(x, y, indexing='ij'); out = dict(x=x.tolist(), y=y.tolist())
P['M1']['build']().run()                          # loads libraries before the clock starts
for name in ('M1', 'M3'):
    T = []
    for _ in range(5):
        t = time.perf_counter(); net = P[name]['build'](N=8).run(1e-11); T.append(time.perf_counter() - t)
    u, ex = net(x, y)[0], P[name]['exact'][0](X, Y)
    out[name] = dict(error=(u - ex).tolist(), time=float(np.median(T)), N=net.N, err=float((u - ex).norm() / ex.norm()))
    print(name, out[name]['N'], f"error {out[name]['err']:.1e}, largest {float((u - ex).abs().max()):.1e}, {1e3 * out[name]['time']:.1f} ms", flush=True)
(RES / 'surface.json').write_text(json.dumps(out))
