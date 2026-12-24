"""Runs of the released PINNIES package (CPU) on selected problems; error history against wall time.

usage: python run_pinnies.py <problem> <mlp|kan> <epochs> <seed> <32|64>      results: results/pinnies_<problem>_<net>_<seed>_<bits>.json
The package works in single precision; with 64 the nodes, the weights, and the network are recomputed in double precision."""
import json, math, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'pinnies_upstream'))
import torch
from torch import nn
from pinnies import *
from pinnies.utils import seed_everything

torch.set_num_threads(2)
name, net, epochs = sys.argv[1], sys.argv[2], int(sys.argv[3])
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 42
bits = int(sys.argv[5]) if len(sys.argv) > 5 else 32
OUT = Path(__file__).parent / 'results' / f'pinnies_{name}_{net}_{seed}_{bits}.json'
if OUT.exists():
    sys.exit()
E, pi = torch.exp, math.pi
if bits == 64:
    torch.set_default_dtype(torch.float64)
    from numpy.polynomial.legendre import leggauss
    def fred(s):
        r, w = map(torch.tensor, leggauss(s.N)); a, b = s.domain[0]
        x = ((b - a) / 2 * r + (a + b) / 2).reshape(-1, 1).requires_grad_()
        return (x,) + torch.meshgrid(x.flatten(), x.flatten(), indexing='ij') + (w.reshape(-1, 1),)
    def volt(s):
        x, X, _, w = fred(s); r = torch.tensor(leggauss(s.N)[0])
        return x, X, (x / 2 * r + x / 2).detach(), w
    Fredholm1D.compute_matrices, Volterra1D.compute_matrices = fred, volt


class F(Fredholm1D):
    def __init__(s, dom, N, S, K, zeta, exact):
        super().__init__(dom, N); s.a, s.b = dom; s.S, s.k, s.z, s.ex = S(s.x).detach(), K(s.X, s.T).detach(), zeta, exact
    def residual(s):
        u = s.predict(s.x)
        return [u - s.quad(s.k.T * s.z(u), s.a, s.b) - s.S]
    def exact(s, x): return s.ex(x)


class V(Volterra1D):
    def __init__(s, dom, N, S, K, zeta, exact, order=0, ic=()):
        super().__init__(dom, N); s.a, s.b = dom; s.S, s.k, s.z, s.ex, s.order, s.ic = S(s.x).detach(), K(s.X, s.T).detach(), zeta, exact, order, ic
    def residual(s):
        u = s.predict(s.x)
        d = s.diff(u, s.x, s.order) if s.order else u
        extra = s.linear(u) if hasattr(s, 'linear') else 0
        out = [d + extra - s.quad(s.k * s.z(s.predict_on_T()), s.a, s.x) - s.S]
        if s.order:
            z = torch.zeros(1, 1, requires_grad=True); u0 = s.predict(z)
            out += [u0 - s.ic[0]] + ([s.diff(u0, z, 1) - s.ic[1]] if s.order == 2 else [])
        return out
    def exact(s, x): return s.ex(x)


one = lambda x, t: torch.ones_like(t)
def lieb(l):
    from numpy import load
    ref = load(Path(__file__).parent / 'lieb_ref.npz'); import numpy as np
    x, r = ref['x'], ref[f'r{l:g}']
    return F((-1., 1.), 100, lambda x: 0 * x + 1 / (2 * pi), lambda x, t: l / pi / (l * l + (x - t) ** 2), lambda u: u,
             lambda y: torch.tensor(np.interp(y.detach().numpy(), x, r), dtype=torch.get_default_dtype()))
def make():
    if name == 'F1': return F((0., 1.), 30, lambda x: E(x) + x - 4 / 3, lambda x, t: t, lambda u: u, lambda x: x + E(x))
    if name == 'F3': return F((0., 1.), 30, lambda x: x * math.e, lambda x, t: -x, E, lambda x: x)
    if name == 'V4': return V((0., 1.), 30, lambda x: 0 * x + 1, one, lambda u: u, E)
    if name == 'V5': return V((0., 1.), 30, lambda x: E(x) - (E(2 * x) - 1) / 2, one, lambda u: u ** 2, E)
    if name == 'ID7': return V((0., 1.), 30, lambda x: 1 + x, lambda x, t: x - t, lambda u: u, E, 2, (1., 1.))
    if name == 'E3':
        p = V((0., 5.), 10, lambda x: 0 * x, lambda x, t: E(t - x), lambda u: u, lambda x: E(-x) * torch.cosh(x), 1, (1.,)); p.linear = lambda u: u; return p
    if name == 'K1e2': return F((0., 1.), 600, lambda x: torch.sin(2 * pi * x) + torch.sigmoid(100 * (x - .5)) - .25, lambda x, t: 0.5 * one(x, t), lambda u: u,
                                lambda x: torch.sin(2 * pi * x) + torch.sigmoid(100 * (x - .5)))
    if name.startswith('L'): return lieb(float(name[1:]))
seed_everything(seed)
p = make()
if net == 'mlp':
    p.model = nn.Sequential(nn.Linear(1, 10), nn.Tanh(), nn.Linear(10, 10), nn.Tanh(), nn.Linear(10, 1))
else:
    from kan import KAN
    a, b = p.domain[0]
    k = KAN(width=[1, 5, 1], grid=10 if name != 'K1e2' else 30, k=3, grid_range=[a, b], symbolic_enabled=False, save_act=False, auto_save=False, seed=seed)
    k.speed(); p.model = k.double() if bits == 64 else k
grid = torch.linspace(p.domain[0][0], p.domain[0][1], 1000).reshape(-1, 1)
hist, t_used, steps = [], 0.0, 0
_c = p.closure
def closure():
    global steps
    steps += 1
    return _c()
rel = lambda: float((p.predict(grid).detach() - p.exact(grid)).norm() / p.exact(grid).norm())
lr = 0.3 if name == 'E3' else 0.1
opts = [torch.optim.Adam(p.model.parameters(), lr=0.01 if net == 'kan' else lr), torch.optim.LBFGS(p.model.parameters(), lr=1.0 if net == 'kan' else lr)]
t_end = time.perf_counter() + 100
for stage, opt in enumerate(opts):            # same order as BaseIE.solve: Adam, then L-BFGS
    p.optimizer = opt
    for i in range(epochs):
        t0 = time.perf_counter()
        if stage == 0:
            loss = p.get_loss(); opt.zero_grad(); loss.backward(retain_graph=True); opt.step(); steps += 1
        else:
            opt.step(closure)
        t_used += time.perf_counter() - t0
        if i % max(1, epochs // 50) == 0 or i == epochs - 1:
            hist.append((stage, i + 1, t_used, rel()))
        if time.perf_counter() > t_end: break
OUT.parent.mkdir(exist_ok=True)
best = min(h[3] for h in hist if h[3] == h[3])
OUT.write_text(json.dumps(dict(problem=name, net=net, seed=seed, bits=bits, best=best, final=hist[-1][3], time=t_used, evaluations=steps, hist=hist, params=sum(q.numel() for q in p.model.parameters()))))
print(f'{name:6s} {net} seed={seed} f{bits} best={best:.2e} final={hist[-1][3]:.2e} time={t_used:.1f}s evaluations={steps}', flush=True)
