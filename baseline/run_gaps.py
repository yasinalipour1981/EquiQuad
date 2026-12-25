"""The released PINNIES package on cases for which the reference paper prints no error: the population model with kappa < 0.1 and the
fourth control problem (delay). kappa = 0.1 and the published cost of the control problem show that the settings are comparable.

usage: python run_gaps.py            all runs, four at a time with two threads each, about three minutes
Classes, multilayer perceptrons, and the order Adam, L-BFGS follow the released notebook; results: results/gaps.json"""
import json, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent
CASES = 'P0.1', 'P0.05', 'P0.02', 'P0.01', 'C4'
if len(sys.argv) == 1:
    with ThreadPoolExecutor(4) as pool:
        out = list(pool.map(lambda j: subprocess.run([sys.executable, '-W', 'ignore', __file__, *map(str, j)], capture_output=True, text=True).stdout, [(n, s) for n in CASES for s in (42, 1, 2)]))
    R = {}
    for q in map(json.loads, out): R.setdefault(q['name'], []).append(q)
    (HERE / 'results' / 'gaps.json').write_text(json.dumps(R))
    for n, q in R.items(): print(n, q)
    sys.exit()
sys.path[:0] = [str(HERE / 'pinnies_upstream'), str(HERE.parent / 'benchmarks')]
import torch
from torch import nn
from pinnies import *
from pinnies.utils import seed_everything
torch.set_num_threads(2)
name, seed, limit = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]) if len(sys.argv) > 3 else 20.0
net = lambda out: nn.Sequential(nn.Linear(1, 10), nn.Tanh(), nn.Linear(10, 10), nn.Tanh(), nn.Linear(10, out))


class Population(Volterra1D):
    """kappa u' = u - u^2 - u int_0^x u, u(0) = 0.1, in the form kappa v' = 1 - e^v - int_0^x e^v with v = ln u.

    In the original form the runs end in the trivial solution u = 0; the logarithm excludes it."""
    def predict(s, x): return np.log(0.1) + x * s.model(x)

    def residual(s):
        v = s.predict(s.x)
        return [s.kappa * s.diff(v, s.x) - 1 + v.exp() + s.quad(s.predict_on_T().exp(), 0, s.x)]

    def errors(s):                                 # maximum on a fine grid with a parabola through the three highest values
        x = torch.cat([torch.linspace(0, 0.5, 5001), torch.linspace(0.5, 5, 4501)[1:]]).double(); s.model.double(); u = s.predict(x[:, None]).exp().detach().numpy()[:, 0]; s.model.float()
        i = int(np.clip(np.argmax(u), 1, len(u) - 2)); p = np.polyfit(x[i - 1:i + 2].numpy() - float(x[i]), u[i - 1:i + 2], 2); k = s.kappa
        return dict(err=abs(float(p[2] - p[1] ** 2 / 4 / p[0]) - (1 + k * np.log(k / (0.9 + k)))) if p[0] < 0 else abs(float(u.max()) - (1 + k * np.log(k / (0.9 + k)))))


class Delay(Fredholm1D):                           # J = int_0^2 (u^2 + x^2) / 2,  x' = u + x(t - 1),  x = 1 for t <= 0, penalty weight 750
    def cost(s):
        x, u = s.model[0](s.x), s.model[1](s.x)
        return s.quad((u ** 2 + x ** 2) / 2, 0.0, 2.0).reshape(()), x, u

    def get_loss(s):
        J, x, u = s.cost(); past = torch.where(s.x > 1, s.model[0]((s.x - 1).clamp(min=0)), torch.ones_like(x))
        return J + 750 * (((s.diff(x, s.x) - u - past) ** 2).mean() + (s.model[0](torch.zeros(1, 1)) - 1).pow(2).mean())

    def residual(s): pass

    def errors(s):
        t = torch.linspace(0, 2, 1001)[:, None]; r = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))
        x, u = (m(t).detach().numpy()[:, 0] for m in s.model)
        return dict(cost=float(s.cost()[0]), state=r(x, REF[0]), control=r(u, REF[1]), loss=float(s.get_loss()))


if name == 'C4':
    from classical import delay_reference
    f = delay_reference()[1]; Y = np.array([f(v) for v in np.linspace(0, 1, 501)])       # state and control are x1, -p1 on [0, 1] and x2, -p2 on [1, 2]
    REF = np.concatenate([Y[:, 0], Y[1:, 1]]), np.concatenate([-Y[:, 2], -Y[1:, 3]])
seed_everything(seed)
if name == 'C4': p = Delay((0.0, 2.0), 200); p.model = nn.ModuleList([net(1), net(1)])
else: p = Population((0.0, 5.0), 100); p.kappa = float(name[1:]); p.model = net(1)
start, n = time.perf_counter(), [0, 0, 0]
for stage, opt in enumerate((torch.optim.Adam(p.model.parameters(), lr=0.01), torch.optim.LBFGS(p.model.parameters(), lr=0.1), torch.optim.LBFGS(p.model.parameters(), lr=1.0))):
    p.optimizer = opt; keep, low = {k: v.clone() for k, v in p.model.state_dict().items()}, float(p.get_loss())
    while time.perf_counter() - start < (0.2, 0.5, 1.0)[stage] * limit:
        for _ in range(20 if stage == 0 else 2): opt.step(p.closure); n[stage] += 1
        v = float(p.get_loss())
        if v < low: keep, low = {k: a.clone() for k, a in p.model.state_dict().items()}, v
        if v != v: break
    p.model.load_state_dict(keep)                  # the state with the smallest loss, not the one with the smallest error
print(json.dumps(dict(name=name, seed=seed, loss=low, steps=n, time=time.perf_counter() - start) | p.errors()))
