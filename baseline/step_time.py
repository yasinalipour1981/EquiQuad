"""Median time of one L-BFGS step of the released PINNIES package, and of one evaluation of loss and gradient, against the number of nodes."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'pinnies_upstream'))
import numpy as np, torch
from torch import nn
from pinnies import *
torch.set_num_threads(4)


class F(Fredholm1D):
    def residual(s):
        u = s.predict(s.x)
        return [u - s.quad(s.T.T * u, 0, 1) - torch.exp(s.x)]


class V(Volterra1D):
    def residual(s):
        return [s.predict(s.x) - s.quad(s.predict_on_T() ** 2, 0, s.x) - 1]


out = []
for name, C in (('F1', F), ('V5', V)):
    for N in (10, 20, 40, 80, 140):
        torch.manual_seed(0)
        p = C((0., 1.), N); p.model = nn.Sequential(nn.Linear(1, 10), nn.Tanh(), nn.Linear(10, 10), nn.Tanh(), nn.Linear(10, 1))
        p.optimizer = torch.optim.LBFGS(p.model.parameters(), lr=0.1)
        for _ in range(10): p.closure()
        T = []
        for _ in range(60): t = time.perf_counter(); p.closure(); T.append(time.perf_counter() - t)
        S = []
        for _ in range(20): t = time.perf_counter(); p.optimizer.step(p.closure); S.append(time.perf_counter() - t)
        out.append(dict(problem=name, N=N, evaluation=float(np.median(T)), step=float(np.median(S)))); print(out[-1], flush=True)
(Path(__file__).parent / 'step_time.json').write_text(json.dumps(out))
