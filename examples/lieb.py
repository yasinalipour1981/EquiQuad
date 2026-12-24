"""Lieb equation in the coordinate y = 1 - |x|: the example printed in Section 3.8 of the paper."""
import os
import sys
from math import pi
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import torch
from equiquad import EquilibriumNet

torch.set_num_threads(4)
lam = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-3


def kernel(y, t, d):               # d = |y - t| without cancellation
    return lam/pi*(1/(lam**2 + d**2) + 1/(lam**2 + (2-y-t)**2))


def equation(op, v, z):
    return v[0] - 1/(2*pi) - op.fredholm(kernel, v[0], source=0)


net = EquilibriumNet((0, 1), equation, sources=[(1.0, 1.0)])
net.run(tol=1e-10)
print(net([0.0, 1.0]), net.error_estimate())

op = net.operators
mass = 2*float(op.total(op.field(net.state)))
print(f'lambda = {lam:g}, state nodes = {net.N[0]}, trained maps: {net.describe()}')
print(f'coupling gamma = {lam/mass:.12e}')
