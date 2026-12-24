"""Conditioning network: physical parameters -> parameters of the state map and of the source map."""
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from .quadrature import DT


class MapNetwork(torch.nn.Module):
    """Small tanh network with a linear path; inputs are scaled to [-1, 1].

    Outputs per sample: centre of the neuron, log width, logit, and log width of the source map.
    The centre is free in the domain, or tied to the left end in units of the width (edge=True)."""

    def __init__(self, lo, hi, hidden=16, seed=0, edge=False):
        super().__init__()
        torch.manual_seed(seed)
        self.register_buffer('lo', torch.tensor(lo, dtype=DT))
        self.register_buffer('hi', torch.tensor(hi, dtype=DT))
        self.edge = edge
        n = len(lo)
        self.skip = torch.nn.Linear(n, 4, dtype=DT)
        self.net = torch.nn.Sequential(torch.nn.Linear(n, hidden, dtype=DT), torch.nn.Tanh(), torch.nn.Linear(hidden, hidden, dtype=DT),
                                       torch.nn.Tanh(), torch.nn.Linear(hidden, 4, dtype=DT))

    def raw(self, p):
        z = 2 * (p - self.lo) / (self.hi - self.lo) - 1
        return self.skip(z) + self.net(z)

    def forward(self, p):
        """p: rows of input features; returns theta = (offset, log e, logit, log m = 0, log w)."""
        y = self.raw(p)
        off = y[:, 0] if self.edge else (1.02 * torch.sigmoid(y[:, 0]) - 0.01) * torch.exp(-y[:, 1])
        return torch.stack([off, y[:, 1], y[:, 2], torch.zeros_like(off), y[:, 3]], 1)

    def misfit(self, X, Y):
        """Distance to individually trained maps (rows c, e, logit, log w); centres are compared in units of the width."""
        y, (c, e, logit, logw) = self.raw(X), Y.T
        d = y[:, 0] - (c / e).clamp(-3, 3) if self.edge else (1.02 * torch.sigmoid(y[:, 0]) - 0.01 - c) / e.clamp_min(2e-3)
        D = torch.stack([d, y[:, 1] - torch.log(e), 0.3 * (y[:, 2] - logit.clamp(3.0, 8.0)), 0.3 * (y[:, 3] - logw)])
        return torch.nn.functional.smooth_l1_loss(D, torch.zeros_like(D), beta=0.3)


def member(build, p, theta, N):
    """Member of the family with maps taken from the network."""
    off, loge, logit, logm, logw = (float(t) for t in theta)
    net = build(*p, N=N, neurons=[(off * math.exp(loge), math.exp(loge), logit)])
    net.theta[-2:] = torch.tensor([logm, logw], dtype=DT)
    return net


def _init():
    torch.set_num_threads(1)


def _anchor(job):
    """Maps trained for one member; None when the member needs no neuron or chose another map."""
    build, p, N, tol = job
    try:
        net = build(*p, N=N).run(tol, max_neurons=1, max_N=N)
    except RuntimeError:
        return None
    c = net.error_estimate()
    if len(net.map.ref) != 1 or net.map.edge or c['residual'] > 1e-6 * max(c['size'], 1.0):
        return None
    t, e = net.theta, float(torch.exp(net.theta[1]))
    return net.map.ref[0] + e * float(t[0]), e, float(t[2]), float(t[4])


def _score(job):
    """log10 of the relative off-node residual with the maps of the network."""
    build, p, theta, N = job
    net = member(build, p, torch.tensor(theta, dtype=DT), N)
    try:
        with torch.no_grad():
            r, w, _ = net.offnode(net.theta)
        v = float(r.abs().max() / w.abs().max().clamp_min(1.0))
        return math.log10(max(v, 1e-14)) if math.isfinite(v) else 9.0
    except RuntimeError:
        return 9.0


def _refine(job):
    """Maps of one member trained from the prediction of the network; None when the descent brings no gain."""
    build, p, theta, N = job
    net = member(build, p, torch.tensor(theta, dtype=DT), N)
    try:
        before = net.try_loss(net.theta)
        net.fit(40)
        net.fit_sources(scan=False)
        c = net.error_estimate()
    except RuntimeError:
        return None
    if net.try_loss(net.theta) > before - 1.0 or c['residual'] > 1e-6 * max(c['size'], 1.0):
        return None
    t, e = net.theta, float(torch.exp(net.theta[1]))
    return net.map.ref[0] + e * float(t[0]), e, float(t[2]), float(t[4])


def train(build, features, sampler, lo, hi, edge=False, N=54, anchors=64, rounds=4, add=96, workers=12, hidden=16, log=print, seed=0,
          save=None, focus=None, cache=None):
    """Fit the network to maps trained for sampled members of the family, then add the members it serves worst.

    focus(rng), if given, supplies one half of the first samples from the region where the maps matter most.
    In every round 6 * add new members are scored with the maps of the network, the maps of the worst ones are
    trained from the prediction, and the network is fitted again; the version with the smallest 90% quantile
    of the residual over 128 validation members is kept. The trained maps are stored in the file cache after
    every round, and a restarted run continues from them."""
    rng = np.random.default_rng(seed)
    F = lambda P: torch.tensor([features(*p) for p in P], dtype=DT)
    net = MapNetwork(lo, hi, hidden, seed, edge)
    hist, best = [], math.inf
    with ProcessPoolExecutor(workers, initializer=_init) as pool:
        score = lambda P: np.array(list(pool.map(_score, [(build, p, t, N) for p, t in zip(P, net(F(P)).detach().numpy())], chunksize=4)))
        val = [sampler(rng) for _ in range(128)]
        P = [(focus or sampler)(rng) if i % 2 else sampler(rng) for i in range(anchors)]
        if cache and os.path.exists(cache):
            data = [(tuple(p), r) for p, r in json.load(open(cache))]
        else:
            data = [(p, r) for p, r in zip(P, pool.map(_anchor, [(build, p, N, 1e-10) for p in P])) if r is not None]
        for k in range(rounds + 1):
            if k:
                P = [sampler(rng) for _ in range(6 * add)]
                P = [P[i] for i in np.argsort(-score(P))[:add]]
                R = pool.map(_refine, [(build, p, t, N) for p, t in zip(P, net(F(P)).detach().numpy())])
                data += [(p, r) for p, r in zip(P, R) if r is not None]
            if cache:
                json.dump(data, open(cache, 'w'))
            X, Y = F([p for p, _ in data]), torch.tensor([r for _, r in data], dtype=DT)
            adam, lbfgs = torch.optim.Adam(net.parameters(), lr=1e-2 if k == 0 else 1e-3), torch.optim.LBFGS(
                net.parameters(), max_iter=3000, max_eval=4000, history_size=50, line_search_fn='strong_wolfe')
            for opt, n in ((adam, 3000 if k == 0 else 1000), (lbfgs, 1)):
                def closure():
                    opt.zero_grad()
                    l = net.misfit(X, Y) + 1e-5 * sum((q ** 2).sum() for q in net.net.parameters())
                    l.backward()
                    return l
                for _ in range(n):
                    opt.step(closure)
            q = [float(a) for a in np.quantile(score(val), (0.5, 0.9, 1.0))]
            hist.append([len(data)] + q)
            log(f'round {k} members {len(data)} misfit {float(net.misfit(X, Y)):.2e} log10 relative residual on validation: median {q[0]:.2f}, 90% {q[1]:.2f}, worst {q[2]:.2f}')
            if q[1] < best:
                best = q[1]
                if save:
                    save(net, hist)
    return net, hist
