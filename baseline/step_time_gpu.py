"""Time of one L-BFGS step of PINNIES on processor and graphics card, and with two or four threads (settings of step_time.py)."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'pinnies_upstream'))
import numpy as np, torch
from torch import nn
from pinnies import *


class V(Volterra1D):
    def residual(s):
        return [s.predict(s.x) - s.quad(s.predict_on_T() ** 2, 0, s.x) - 1]


for dev, th in (('cpu', 2), ('cpu', 4), ('cuda', 4)):
    torch.set_num_threads(th)
    for N in (30, 140):
        with torch.device(dev):                 # nodes, weights, and network on the device; no overhead in the steps below
            torch.manual_seed(0); p = V((0., 1.), N); p.model = nn.Sequential(nn.Linear(1, 10), nn.Tanh(), nn.Linear(10, 10), nn.Tanh(), nn.Linear(10, 1))
        assert all(q.device.type == dev for q in list(p.model.parameters()) + [p.x, p.T])
        opt = p.optimizer = torch.optim.LBFGS(p.model.parameters(), lr=0.1); T = []
        for _ in range(25):
            t = time.perf_counter(); opt.step(p.closure)
            if dev == 'cuda': torch.cuda.synchronize()
            T.append(time.perf_counter() - t)
        print(dev, th, 'threads, N =', N, f'{1e3 * np.median(T[5:]):.1f} ms per step', flush=True)
