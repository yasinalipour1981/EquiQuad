import sys, os, math, torch, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from equiquad import *
x = torch.linspace(0, 1, 4001, dtype=DT); out = {}
for lam in (1., .1, .01):
    ker = lambda x, t, d: lam/math.pi*(1/(lam**2+d**2)+1/(lam**2+(2-x-t)**2))
    n = EquilibriumNet((0, 1), lambda o, v, z: v[0]-1/(2*math.pi)-o.fredholm(ker, v[0], source=0), sources=[(1., 1.)], N=24).run(1e-11)
    r = n(x)[0].numpy(); out[f'r{lam:g}'] = np.concatenate([r, r[-2::-1]]); print(lam, n.error_estimate())
y = x.numpy(); np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lieb_ref.npz'), x=np.concatenate([-1+y, 1-y[-2::-1]]), **out)
