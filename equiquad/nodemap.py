"""State map: monotone network q -> x(q) that places the nodes of the unknown state."""
import math
import torch
from .quadrature import DT


class NodeMap:
    """x = E(M^{-1}(q)): a mixture layer M of arcsinh neurons followed by an edge layer E.

    M(s) = p_0 s + sum_m p_m A_m(s),  A_m(s) = normalised arcsinh((s - c_m) / e_m),  p = softmax
    E    : y = s^r ('left'), 1 - (1 - s)^r ('right') or s^r / (s^r + (1 - s)^r) ('both'),
           then x = a + (b - a) y, or a half line map of trained length L when b is infinite.
    Parameters: [log r] [log L] and (offset, log e, logit) per neuron with c = c0 + e * offset.
    """

    def __init__(self, a, b, edge=None, tail='exp', ref=()):
        self.a, self.b, self.edge, self.tail = float(a), float(b), edge, tail
        self.half = math.isinf(self.b)
        self.ref = list(ref)

    def like(self, edge, ref):
        """Same domain with another edge layer and other reference centres."""
        return NodeMap(self.a, self.b, edge, self.tail, ref)

    @property
    def head(self):
        return (self.edge is not None) + self.half

    @property
    def size(self):
        return self.head + 3 * len(self.ref)

    def init(self, r=1.0, scale=1.0, neurons=()):
        self.ref = [float(c) for c, _, _ in neurons]
        t = ([math.log(r)] if self.edge else []) + ([math.log(scale)] if self.half else [])
        for _, e, logit in neurons:
            t += [0.0, math.log(e), logit]
        return torch.tensor(t, dtype=DT)

    def bounds(self):
        b = ([(0.0, 2.5)] if self.edge else []) + ([(-9.0, 9.0)] if self.half else [])
        for _ in self.ref:
            b += [(-30.0, 30.0), (math.log(1e-13), 1.5), (-7.0, 12.0)]
        return b

    def _split(self, th):
        i = 1 if self.edge else 0
        r = torch.exp(th[0]) if self.edge else None
        L = torch.exp(th[i]) if self.half else None
        if not self.ref:
            return r, L, None
        w = th[i + self.half:self.size].reshape(-1, 3)
        ref = torch.tensor(self.ref, dtype=DT)
        e = torch.exp(w[:, 1])
        c = ref + e * w[:, 0]
        share = torch.softmax(torch.cat([w.new_zeros(1), w[:, 2]]), 0)
        return r, L, (c, e, share)

    # mixture layer --------------------------------------------------------
    @staticmethod
    def _mix(s, nn):
        c, e, share = nn
        lo, hi = torch.asinh(-c / e), torch.asinh((1 - c) / e)
        z = (s.unsqueeze(-1) - c) / e
        q = share[0] * s + ((torch.asinh(z) - lo) * (share[1:] / (hi - lo))).sum(-1)
        d = share[0] + (share[1:] / ((hi - lo) * e) / torch.sqrt(1 + z * z)).sum(-1)
        return q, d

    def _unmix(self, q, nn):
        """Inverse of the mixture layer with the gradient of the implicit function theorem."""
        with torch.no_grad():
            c, e, _ = nn
            u = torch.linspace(0, 1, 161, dtype=DT)[:, None]
            lo, hi = torch.asinh(-c / e), torch.asinh((1 - c) / e)
            g = torch.cat([torch.linspace(0, 1, 33, dtype=DT), (c + e * torch.sinh(lo + (hi - lo) * u)).reshape(-1)])
            g = g.clamp(0, 1).sort()[0]
            pg = self._mix(g, nn)[0]
            k = torch.searchsorted(pg.contiguous(), q.contiguous()).clamp(1, len(g) - 1)
            lo, hi, pl, ph = g[k - 1], g[k], pg[k - 1], pg[k]
            s = lo + (hi - lo) * ((q - pl) / (ph - pl).clamp_min(1e-300)).clamp(0, 1)
            for _ in range(4):
                f, d = self._mix(s, nn)
                s = torch.minimum(torch.maximum(s - (f - q) / d, lo), hi)
        f, d = self._mix(s, nn)
        return s - (f - q) / d.detach(), d

    # edge layer -----------------------------------------------------------
    def _edge(self, s, r, L):
        if r is None:
            y, dy, z = s, torch.ones_like(s), None
        elif self.edge == 'left':
            y = s ** r
            dy = r * y / s.clamp_min(1e-300)
        elif self.edge == 'right':
            z = (1 - s) ** r
            y, dy = 1 - z, r * z / (1 - s).clamp_min(1e-300)
        else:
            u, v = s ** r, (1 - s) ** r
            y = u / (u + v)
            dy = r * (s * (1 - s)).clamp_min(1e-300) ** (r - 1) / (u + v) ** 2
        if not self.half:
            return self.a + (self.b - self.a) * y, dy * (self.b - self.a)
        if self.tail == 'exp':
            return self.a - L * torch.log1p(-y), dy * L / (1 - y)
        return self.a + L * y / (1 - y), dy * L / (1 - y) ** 2

    def _unedge(self, x, r, L):
        if not self.half:
            y = (x - self.a) / (self.b - self.a)
        elif self.tail == 'exp':
            y = -torch.expm1(-(x - self.a) / L)
        else:
            y = (x - self.a) / (x - self.a + L)
        y = y.clamp(0, 1)
        if r is None:
            return y
        if self.edge == 'left':
            return y ** (1 / r)
        if self.edge == 'right':
            return 1 - (1 - y) ** (1 / r)
        u, v = y ** (1 / r), (1 - y) ** (1 / r)
        return u / (u + v)

    # public ---------------------------------------------------------------
    def x(self, q, th):
        """Transported points x(q) and the Jacobian dx/dq."""
        return self.point(q, th)[:2]

    def point(self, q, th):
        r, L, nn = self._split(th)
        if nn is None:
            return self._edge(q, r, L) + (q,)
        s, d = self._unmix(q, nn)
        x, dx = self._edge(s, r, L)
        return x, dx / d, s

    def gap(self, x, t, s, se, delta, th):
        """|x - t| for source points at the reference distance delta, free of cancellation."""
        r, L, nn = self._split(th)
        raw = (x - t).abs()
        near = delta < 1e-2
        if r is None and L is None and nn is None or not bool(near.any()):
            return delta * (self.b - self.a) if r is None and L is None and nn is None else raw
        x, s = x.expand_as(t)[near], s.expand_as(t)[near]
        dl, e = delta[near], se[near] - s
        ms = es = 0.0
        for c, g in ((0.06943184420297371, 0.17392742256872693), (0.33000947820757187, 0.32607257743127307),
                     (0.6699905217924281, 0.32607257743127307), (0.9305681557970263, 0.17392742256872693)):
            z = s + c * e
            ms = ms + g * (self._mix(z, nn)[1] if nn is not None else 1.0)
            es = es + g * self._edge(z, r, L)[1]
        return raw.masked_scatter(near, dl * es / ms)

    def q(self, x, th):
        r, L, nn = self._split(th)
        s = self._unedge(x, r, L)
        return s if nn is None else self._mix(s, nn)[0]

    def s_of_q(self, q, th):
        nn = self._split(th)[2]
        return q if nn is None else self._unmix(q, nn)[0]

    def q_of_s(self, s, th):
        nn = self._split(th)[2]
        return s if nn is None else self._mix(s, nn)[0]

    def describe(self, th):
        with torch.no_grad():
            r, L, nn = self._split(th)
            out = {}
            if r is not None:
                out['r'] = float(r)
            if L is not None:
                out['L'] = float(L)
            if nn is not None:
                x, dx = self._edge(nn[0].clamp(0, 1), r, L)
                out['neurons'] = [(float(a), float(b), float(p)) for a, b, p in zip(x, nn[1] * dx, nn[2][1:])]
        return out
