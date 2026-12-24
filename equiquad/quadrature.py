"""Reference rules on [0, 1] and barycentric interpolation (double precision)."""
from functools import lru_cache
import numpy as np
import torch
from scipy.special import roots_jacobi, roots_legendre

DT = torch.float64


@lru_cache(maxsize=None)
def gauss(n, mu=0.0):
    """n-point Gauss rule on [0, 1] for the weight s^(-mu)."""
    s, w = roots_legendre(n) if mu == 0.0 else roots_jacobi(n, 0.0, -mu)
    return torch.tensor((s + 1) / 2, dtype=DT), torch.tensor(w / 2 ** (1 - mu), dtype=DT)


@lru_cache(maxsize=None)
def _bary(n):
    s, w = roots_legendre(n)
    b = (-1.0) ** np.arange(n) * np.sqrt((1 - s ** 2) * w)
    return torch.tensor(b / np.abs(b).max(), dtype=DT)


def lagrange(n, z):
    """Lagrange basis of the n Gauss nodes at the points z, shape z.shape + (n,)."""
    d = z.unsqueeze(-1) - gauss(n)[0]
    hit = d == 0
    c = _bary(n) / torch.where(hit, torch.ones_like(d), d)
    return torch.where(hit.any(-1, keepdim=True), hit.to(DT), c / c.sum(-1, keepdim=True))


@lru_cache(maxsize=None)
def transfer(n, m):
    """Interpolation matrix from n to m Gauss nodes."""
    return lagrange(n, gauss(m)[0])
