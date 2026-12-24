"""Operator layer: kernels of the equation act on the state through target-conditioned source nodes."""
import math
import torch
from .quadrature import DT, _bary, gauss, lagrange


class Field:
    """Values at the state nodes (n) and, optionally, at extra target points (t).

    Every torch function and arithmetic operator acts on both parts."""
    __slots__ = ('n', 't')

    def __init__(self, n, t=None):
        self.n, self.t = n, t

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        part = lambda k: func(*[getattr(a, k) if isinstance(a, Field) else a for a in args], **kw)
        full = all(a.t is not None for a in args if isinstance(a, Field))
        return Field(part('n'), part('t') if full else None)

    def __add__(self, o): return torch.add(self, o)
    def __sub__(self, o): return torch.sub(self, o)
    def __mul__(self, o): return torch.mul(self, o)
    def __truediv__(self, o): return torch.div(self, o)
    def __pow__(self, o): return torch.pow(self, o)
    def __neg__(self): return torch.neg(self)
    def __rsub__(self, o): return torch.neg(torch.sub(self, o))
    def __rtruediv__(self, o): return torch.mul(torch.reciprocal(self), o)
    def __rpow__(self, o): return torch.pow(o, self)
    __radd__, __rmul__ = __add__, __mul__


def _call(kernel, x, t, d):
    return kernel(x, t, d) if kernel.__code__.co_argcount - len(kernel.__defaults__ or ()) == 3 else kernel(x, t)


class Operators:
    """One axis: n state nodes and the operators that act on nodal values."""

    def __init__(self, net, nmap, th, n, targets=None, phi=()):
        self.net, self.map, self.th, self.n, self.phi = net, nmap, th, n, phi
        self.q, self.w = gauss(n)
        self.xn, self.dn, sn = nmap.point(self.q, th)
        self.weights = self.w * self.dn
        self.sets = [(self.q, self.xn, self.dn, sn, n)]
        xt = None
        if targets is not None:
            xt, dt, st = nmap.point(targets, th)
            self.Lt = lagrange(n, targets)
            self.sets.append((targets, xt, dt, st, None))
        self.x = Field(self.xn, xt)
        self.store, self.k = [], 0

    # state ----------------------------------------------------------------
    def field(self, v):
        return Field(v, self.Lt @ v if len(self.sets) > 1 else None)

    def total(self, f):
        """Integral of f over the domain."""
        return (self.weights * f.n).sum()

    def end(self, f, right=True):
        """Value of f at an end point of the domain."""
        return (self.net.table(('e', self.n, right), lambda: lagrange(self.n, torch.tensor([float(right)], dtype=DT))) @ f.n)[0]

    def at(self, f, x):
        """Values of f at given physical points."""
        return lagrange(self.n, self.map.q(torch.as_tensor(x, dtype=DT), self.th)) @ f.n

    def diff(self, f):
        """Derivative of the interpolant of f with respect to x."""
        def make():
            q, b = self.q, _bary(self.n)
            D = b[None, :] / b[:, None] / (q[:, None] - q[None, :] + torch.eye(self.n, dtype=DT))
            D = D - torch.diag(torch.diagonal(D))
            return D - torch.diag(D.sum(1))
        g = self.net.table(('d', self.n), make) @ f.n
        return Field((g.T / self.dn).T)

    def _apply(self, build, f):
        if self.k == len(self.store):
            self.store.append([build(*s) for s in self.sets])
        W = self.store[self.k]
        self.k += 1
        return Field(W[0] @ f.n, W[1] @ f.n if len(W) > 1 else None)

    # source layer ---------------------------------------------------------
    def _side(self, q, x, dx, sq, key, upper, kernel, m=1.0, width=None, mu=0.0, Q=None):
        """Weights for the integral over one side of the target.

        Source coordinate: q -/+ delta(s) with delta = h sinh(arcsinh(l / h) s^m), h = width / x'(q),
        or delta = l s^m when no width is given (l is the length of the side)."""
        Q = Q or self.n + 8
        s, om = gauss(Q, mu)
        ell = (1 - q if upper else q)[:, None]
        fixed = width is None and not torch.is_tensor(m)
        if width is None:
            delta = ell * s ** m
            dd = ell * m * s ** (m - 1)
        else:
            h = width / dx[:, None]
            A = torch.asinh(ell / h)
            sm = s ** m
            delta = torch.minimum(h * torch.sinh(A * sm), ell)
            dd = h * torch.cosh(A * sm) * A * m * s ** (m - 1)
        eta = q[:, None] + delta if upper else q[:, None] - delta
        make = lambda: lagrange(self.n, eta)
        L = self.net.table(('s', self.n, key, Q, upper, m, mu), make) if fixed and key else make()
        t, dt, se = (a.reshape(eta.shape) for a in self.map.point(eta.reshape(-1).clamp(0, 1), self.th))
        X = x[:, None]
        d = self.map.gap(X, t, sq[:, None], se, delta, self.th)
        W = om * dd * dt * _call(kernel, X, t, d)
        if mu:
            W = W * (delta / d) ** mu * ell ** (-mu)
        return torch.einsum('tq,tqn->tn', W, L)

    def _shape(self, source):
        """Trained exponent and width of a source map."""
        return torch.exp(self.phi[source][0]), torch.exp(self.phi[source][1])

    # operators of the equation --------------------------------------------
    def volterra(self, kernel, f, mu=0.0, source=None, backward=False):
        """int_a^x (x - t)^(-mu) kernel(x, t) f(t) dt, or the integral from x to b if backward."""
        def build(q, x, dx, sq, key):
            m, w = (1.0, None) if source is None else self._shape(source)
            return self._side(q, x, dx, sq, key, backward, kernel, m, w, mu, self._Q(source))
        return self._apply(build, f)

    def fredholm(self, kernel, f, source=None, m=None):
        """int_a^b kernel(x, t) f(t) dt on the state nodes, or on source nodes centred at each target."""
        def build(q, x, dx, sq, key):
            if source is None and m is None:
                return self.weights * kernel(x[:, None], self.xn[None, :])
            mm, w = (float(m), None) if source is None else self._shape(source)
            Q = self._Q(source, m)
            return sum(self._side(q, x, dx, sq, key, up, kernel, mm, w, 0.0, Q) for up in (False, True))
        return self._apply(build, f)

    def _Q(self, source=None, m=None):
        base = self.net.Q if source is not None or m is not None else 8
        return self.n + base if source is None and m is None else base + self.n // 2

    def int(self, f, backward=False):
        return self.volterra(lambda x, t: torch.ones_like(t), f, backward=backward)

    def frac_int(self, f, alpha):
        """Riemann-Liouville integral of order alpha > 0."""
        g = 1 / math.gamma(alpha)
        if alpha >= 1:
            return self.volterra(lambda x, t, d: g * d ** (alpha - 1), f)
        return self.volterra(lambda x, t: torch.full_like(t, g), f, 1 - alpha)


class GridOperators:
    """Tensor-product domain: the one-axis operators act along the chosen axis."""

    def __init__(self, axes):
        self.ax = axes
        d = len(axes)
        self.x = tuple(Field(a.xn.reshape([-1 if i == k else 1 for i in range(d)])) for k, a in enumerate(axes))
        self.shape = tuple(a.n for a in axes)

    @property
    def k(self):
        return 0

    @k.setter
    def k(self, v):
        for a in self.ax:
            a.k = v

    def field(self, v):
        return Field(v)

    def total(self, f):
        g = f.n.expand(self.shape)
        for a in reversed(self.ax):
            g = g @ a.weights
        return g

    def _along(self, axis, name, f, *args, **kw):
        a, g = self.ax[axis], f.n.expand(self.shape).movedim(axis, 0)
        out = getattr(a, name)(*args[:1], Field(g.reshape(a.n, -1)), *args[1:], **kw) if args else \
            getattr(a, name)(Field(g.reshape(a.n, -1)), **kw)
        return Field(out.n.reshape(g.shape).movedim(0, axis))

    def int(self, f, axis, backward=False):
        return self._along(axis, 'int', f, backward=backward)

    def volterra(self, kernel, f, axis, **kw):
        return self._along(axis, 'volterra', f, kernel, **kw)

    def fredholm(self, kernel, f, axis, **kw):
        return self._along(axis, 'fredholm', f, kernel, **kw)

    def frac_int(self, f, alpha, axis):
        return self._along(axis, 'frac_int', f, alpha=alpha)

    def diff(self, f, axis):
        return self._along(axis, 'diff', f)

    def upto(self, f, axis, limit):
        """Integral of f along one axis of a two-dimensional domain, up to a limit given at the nodes of the other axis."""
        a, g = self.ax[axis], f.n.expand(self.shape).movedim(axis, 1)
        s, om = gauss(a.n + 8)
        ell = (limit.reshape(-1) - a.map.a)[:, None]
        L = lagrange(a.n, a.map.q((a.map.a + ell * s).reshape(-1), a.th)).reshape(g.shape[0], len(s), a.n)
        return Field((ell[:, 0] * torch.einsum('j,ijn,in->i', om, L, g)).unsqueeze(axis))

    def end(self, f, axis, right=True):
        a, g = self.ax[axis], f.n.expand(self.shape).movedim(axis, -1)
        L = lagrange(a.n, torch.tensor([float(right)], dtype=DT))[0]
        return Field((g @ L).unsqueeze(axis))
