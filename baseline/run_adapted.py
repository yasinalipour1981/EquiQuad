"""The released PINNIES package on the nine equations that were adapted (benchmarks/ADAPTED.md), in the same form as in our benchmark.

usage: python run_adapted.py            27 runs, four at a time with two threads each, about three minutes
Classes, multilayer perceptrons, and the order Adam, L-BFGS follow the released notebook; results: results/adapted.json"""
import json, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).parent
NAMES = 'ID2', 'S1', 'S4', 'M2', 'M3', 'M4', 'M5', 'M6', 'M7'
if len(sys.argv) == 1:
    with ThreadPoolExecutor(4) as pool:
        out = list(pool.map(lambda j: subprocess.run([sys.executable, '-W', 'ignore', __file__, *map(str, j)], capture_output=True, text=True).stdout, [(n, s) for n in NAMES for s in (42, 1, 2)]))
    R = {}
    for q in map(json.loads, out): R.setdefault(q['name'], []).append(q)
    (HERE / 'results' / 'adapted.json').write_text(json.dumps(R))
    for n, q in R.items(): print(n, ['%.1e in %.0fs' % (v['err'], v['time']) for v in q])
    sys.exit()
sys.path.insert(0, str(HERE / 'pinnies_upstream'))
import torch
from torch import nn
from pinnies import *
from pinnies.utils import seed_everything
torch.set_num_threads(2)
name, seed, limit = sys.argv[1], int(sys.argv[2]), 20.0
E, pi, sin, cos, out = torch.exp, torch.pi, torch.sin, torch.cos, 2 if name[0] == 'S' else 1


class One(Fredholm1D):                            # ID2: u' = S + int u;  S1 and S4: systems with two outputs of the network
    def residual(s):
        u, I = s.predict(s.x), lambda K, v: s.quad(K.T * v, s.a, s.b)
        z = torch.zeros(1, 1, requires_grad=True); u0 = s.predict(z); one = torch.ones_like(s.X)
        if name == 'ID2':
            return [s.diff(u, s.x) - I(one, u) - (cos(s.x) - 1 + cos(torch.tensor(1.0))), u0]
        a, b = u[:, :1], u[:, 1:]
        if name == 'S1':
            return [a - (sin(s.x) + cos(s.x) - 4 * s.x) - I(s.X, a) - I(s.X, b), b - (sin(s.x) - cos(s.x)) - I(one, a) + I(one, b)]
        d = lambda v, n: torch.autograd.grad(d(v, n - 1) if n > 1 else v, s.x, torch.ones_like(v), create_graph=True)[0]
        d0 = [torch.autograd.grad(u0[:, i], z, torch.ones(1), create_graph=True)[0] for i in (0, 1)]
        return [d(a, 2) + cos(s.x) + 2 - pi / 2 - I(s.X - s.T, a) + I(s.X - s.T, b), d(b, 2) + sin(s.x) - 2 + pi / 2 - I(s.X + s.T, a) + I(s.X + s.T, b),
                (u0 - torch.tensor([[1.0, 0.0]])).T, d0[0], d0[1] - 1]

    def exact(s, X):
        x = X[:, 0]
        return {'ID2': lambda: sin(x)[:, None], 'S1': lambda: torch.stack([sin(x) + cos(x), sin(x) - cos(x)], 1), 'S4': lambda: torch.stack([cos(x), sin(x)], 1)}[name]()


class Three(Fredholm3D):
    def residual(s):
        x, n = s.x, s.N; y = s.predict(x).reshape(n, n, n); C = (E(torch.tensor(2.0)) - E(torch.tensor(1.0))) / E(torch.tensor(1.0)) / 2
        I = s.quad(s.quad(s.quad(E(s.S) * s.R * y, 1, 2), -1, 1), 0, 1)
        return [y - I - (x[:, 0] ** 2 * x[:, 1] * E(x[:, 2]) - C).reshape(n, n, n)]

    def exact(s, X): return (X[:, 0] ** 2 * X[:, 1] * E(X[:, 2]))[:, None]


class Two(Volterra2D):
    def residual(s):
        x, y, n = s.x[:, 0], s.x[:, 1], s.N; k = {'M3': E(s.X + s.Y + s.S + s.T), 'M4': E(s.X + s.Y), 'M5': E(s.Y), 'M6': E(s.X), 'M7': 1.0}[name]
        F = E(x + y) * ((x + y - 2) * E(x + y) - (x - 2) * E(x) - (y - 2) * E(y) - 2) if name == 'M3' else {'M4': E(x + y), 'M5': E(y), 'M6': E(x), 'M7': 1.0}[name] * x * y * (x + y) / 2
        I = s.quad(k * s.predict_on_ST(), 0, s.bdy)
        return [s.predict(s.x).reshape(n, n) + s.quad(I.permute(2, 1, 0), 0, s.bdx.reshape(1, -1)) - (x + y + F).reshape(n, n)]

    def exact(s, X): return (X[:, 0] + X[:, 1])[:, None]


seed_everything(seed)
dom = {'ID2': (0.0, 1.0), 'S1': (0.0, pi), 'S4': (0.0, pi / 2), 'M2': [(0, 1), (-1, 1), (1, 2)]}.get(name, [(0, 1), (0, 2)])
p = One(dom, 30) if name[0] != 'M' else Three(dom, 10) if name == 'M2' else Two(dom, 15)
if name[0] != 'M': p.a, p.b = dom
box = [dom] if name[0] != 'M' else dom
p.model = nn.Sequential(nn.Linear(len(box), 10), nn.Tanh(), nn.Linear(10, 10), nn.Tanh(), nn.Linear(10, out))
g = torch.stack(torch.meshgrid(*[torch.linspace(a, b, {1: 1000, 2: 60, 3: 20}[len(box)]) for a, b in box], indexing='ij'), -1).reshape(-1, len(box)); ex = p.exact(g)
rel = lambda: float(((p.predict(g).detach() - ex).norm(dim=0) / ex.norm(dim=0)).max())           # for systems the larger of the two errors
best, start = (rel(), 0.0), time.perf_counter()
for stage, opt in enumerate((torch.optim.Adam(p.model.parameters(), lr=0.01), torch.optim.LBFGS(p.model.parameters(), lr=0.1), torch.optim.LBFGS(p.model.parameters(), lr=1.0))):
    p.optimizer = opt
    while time.perf_counter() - start < (0.1, 0.5, 1.0)[stage] * limit:
        for _ in range(20 if stage == 0 else 2): opt.step(p.closure)
        r = rel(); t = time.perf_counter() - start
        if r < best[0]: best = r, t
        if r != r: break
print(json.dumps(dict(name=name, seed=seed, err=best[0], time=best[1])))
