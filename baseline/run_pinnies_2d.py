"""Pointwise errors of the released PINNIES package for its two two-dimensional examples (examples/usage.ipynb), stored on a grid.

usage: python run_pinnies_2d.py <M1|M3> <mlp|kan> <lr> <seed> <32|64>      M1: Fredholm, u = x^2 y (N = 25);  M3: Volterra, u = x + y (N = 15)
Equations, nodes, and the network 2-10-10-1 are those of the notebook, with Adam followed by L-BFGS with step length lr. The state with the
smallest error reached within one minute is kept.  Results: results/surface_<problem>_<net>_<lr>_<seed>_<bits>.json"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'pinnies_upstream'))
import torch
from torch import nn
from pinnies import *
from pinnies.utils import seed_everything
torch.set_num_threads(4)
name, net, lr, seed, bits, limit = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), 60.0
OUT = Path(__file__).parent / 'results' / f'surface_{name}_{net}_{lr:g}_{seed}_{bits}.json'
if OUT.exists():
    sys.exit()
E = torch.exp


class M1(Fredholm2D):
    def setup(self):
        x, y = self.x[:, 0], self.x[:, 1]
        self.F = ((x ** 2 * y) + ((4 / 9) * x)).reshape(self.N, self.N); self.K = -(1 / 2 * self.X * self.T)

    def residual(self):
        y = self.predict(self.x).reshape(self.N, self.N)
        return [y - self.quad(self.quad(self.K * y, self.c, self.d), self.a, self.b) - self.F]

    def exact(self, X): return X[:, 0] ** 2 * X[:, 1]


class M3(Volterra2D):
    def setup(self):
        x, y = self.x[:, 0], self.x[:, 1]
        self.F = (x + y + E(x + y) * (x * E(x + y) + y * E(x + y) - 2 * E(x + y) - E(x) * x - E(y) * y + 2 * E(x) + 2 * E(y) - 2)).reshape(self.N, self.N)
        self.K = E(self.S + self.T) * E(self.X + self.Y)

    def residual(self):
        y = self.predict(self.x).reshape(self.N, self.N)
        I = self.quad(self.K * self.predict_on_ST(), self.c, self.bdy)
        return [y + self.quad(I.permute(2, 1, 0), self.a, self.bdx.reshape(1, -1)) - self.F]

    def exact(self, X): return X[:, 0] + X[:, 1]


seed_everything(seed); single, cast = torch.float32, torch.Tensor.float
if bits == 64:                                    # the package names single precision explicitly when it builds its nodes and weights
    torch.set_default_dtype(torch.float64); torch.float32 = torch.float = torch.float64; torch.Tensor.float = torch.Tensor.double
p = dict(M1=M1, M3=M3)[name]([(0, 1), (0, 2)], dict(M1=25, M3=15)[name]); torch.float32 = torch.float = single; torch.Tensor.float = cast
if net == 'mlp':
    p.model = nn.Sequential(nn.Linear(2, 10), nn.Tanh(), nn.Linear(10, 10), nn.Tanh(), nn.Linear(10, 1))
else:
    from kan import KAN
    k = KAN(width=[2, 5, 1], grid=5, k=3, grid_range=[0, 2], symbolic_enabled=False, save_act=False, auto_save=False, seed=seed); k.speed(); p.model = k.double() if bits == 64 else k
(p.a, p.b), (p.c, p.d) = p.domain; p.setup(); assert p.F.dtype == p.weights.dtype == torch.get_default_dtype()


def on(n):
    x, y = torch.linspace(0, 1, n).double(), torch.linspace(0, 2, n).double(); X = torch.stack(torch.meshgrid(x, y, indexing='ij'), -1).reshape(-1, 2)
    return p.predict(X.to(torch.get_default_dtype())).detach().flatten().double(), p.exact(X)


def rel():
    u, e = on(60); return float((u - e).norm() / e.norm())


best, t_used, start, n = (float('inf'),), 0.0, time.perf_counter(), 0
for stage, opt in enumerate((torch.optim.Adam(p.model.parameters(), lr=0.01), torch.optim.LBFGS(p.model.parameters(), lr=lr))):
    p.optimizer = opt
    while time.perf_counter() - start < (0.1 if stage == 0 else 1.0) * limit:
        t = time.perf_counter()
        for _ in range(20 if stage == 0 else 2): opt.step(p.closure)
        t_used += time.perf_counter() - t; n += 1; r = rel()
        if r < best[0]: best = (r, t_used, n, [q.detach().clone() for q in p.model.parameters()])
        if r != r: break
with torch.no_grad():
    for q, v in zip(p.model.parameters(), best[3]): q.copy_(v)
v, ev = on(41); err = rel()
OUT.write_text(json.dumps(dict(problem=name, net=net, lr=lr, seed=seed, bits=bits, err=err, time=best[1], error=(v - ev).reshape(41, 41).tolist())))
print(f'{name} {net} lr={lr:g} seed={seed} {bits} bit relative L2 error {err:.2e} after {best[1]:.1f}s of {t_used:.1f}s', flush=True)
