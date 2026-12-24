"""Time of one L-BFGS step of PINNIES with two threads: one process alone, and four processes at the same time as in retime.py."""
import subprocess, sys, time
from pathlib import Path

if len(sys.argv) == 1:
    for n in (1, 4):
        jobs = [subprocess.Popen([sys.executable, '-W', 'ignore', __file__, str(n)]) for _ in range(n)]
        for p in jobs:
            p.wait()
    sys.exit()

sys.path.insert(0, str(Path(__file__).parent / 'pinnies_upstream'))
import numpy as np, torch
from torch import nn
from pinnies import *
torch.set_num_threads(2)


class V(Volterra1D):
    def residual(s):
        return [s.predict(s.x) - s.quad(s.predict_on_T() ** 2, 0, s.x) - 1]


for N in (30, 100):
    torch.manual_seed(0)
    p = V((0., 1.), N); p.model = nn.Sequential(nn.Linear(1, 10), nn.Tanh(), nn.Linear(10, 10), nn.Tanh(), nn.Linear(10, 1))
    opt = p.optimizer = torch.optim.LBFGS(p.model.parameters(), lr=0.1)
    T, start = [], time.time()
    while time.time() - start < 6:
        t = time.perf_counter(); opt.step(p.closure); T.append(time.perf_counter() - t)
    print(sys.argv[1], f'at the same time, N = {N}: {1e3 * np.median(T[5:]):.1f} ms per step', flush=True)
