"""Equilibrium network: the state solves the equation, the node maps are trained on the off-node residual."""
import math
import numpy as np
import torch
from scipy.optimize import minimize
from .nodemap import NodeMap
from .operators import Field, GridOperators, Operators
from .quadrature import DT, gauss, lagrange, transfer


class EquilibriumNet:
    """residual(op, v, z) -> field equations [, scalar equations].

    domain   : (a, b) or a list of such pairs for a tensor-product domain
    fields   : number of unknown functions v[0], v[1], ...
    scalars  : number of unknown numbers z (critical size, Lagrange constants, parameters)
    N        : state nodes per axis
    neurons  : initial (centre, width, logit) triples in the reference coordinate
    sources  : initial (exponent, width) pairs, one for every trained source map
    """

    def __init__(self, domain, residual, fields=1, scalars=0, N=16, edge=None, r=1.0, scale=1.0, tail='exp',
                 neurons=(), sources=(), guess=None, Q=24):
        self.dom = [domain] if np.isscalar(domain[0]) else list(domain)
        self.d = len(self.dom)
        self.N = (N,) * self.d if np.isscalar(N) else tuple(N)
        if sources and (self.d > 1 or residual is None):
            raise ValueError('trained source maps are available for EquilibriumNet in one dimension only')
        self.residual, self.nf, self.nz, self.guess, self.Q = residual, fields, scalars, guess, Q
        self.maps = [NodeMap(a, b, edge, tail) for a, b in self.dom]
        self.theta = torch.cat([m.init(r, scale, neurons) for m in self.maps] + [torch.tensor([math.log(m), math.log(w)], dtype=DT) for m, w in sources])
        self.nsrc = len(sources)
        self.state, self.w0, self._tab = None, None, {}
        self.stats = dict(solves=0, newton=0, grads=0)
        self.history, self.status = [], None

    @property
    def map(self):
        return self.maps[0]

    def table(self, key, make):
        if key not in self._tab:
            self._tab[key] = make()
        return self._tab[key]

    # discretisation -------------------------------------------------------
    def _op(self, th, N=None, targets=None):
        N = N or self.N
        i = sum(m.size for m in self.maps)
        phi = th[i:].reshape(self.nsrc, -1) if self.nsrc else ()
        ops, j = [], 0
        for m, n in zip(self.maps, N):
            ops.append(Operators(self, m, th[j:j + m.size], n, targets, phi))
            j += m.size
        return ops[0] if self.d == 1 else GridOperators(ops)

    def _unpack(self, w, N=None):
        N = N or self.N
        k = self.nf * math.prod(N)
        return w[:k].reshape((self.nf,) + tuple(N)), w[k:]

    def _equations(self, op, w, N=None):
        op.k = 0
        v, z = self._unpack(w, N)
        out = self.residual(op, [op.field(a) for a in v], z)
        eqs, sc = out if isinstance(out, tuple) else (out, ())
        return (eqs if isinstance(eqs, list) else [eqs]), sc

    def _F(self, op, w, N=None):
        eqs, sc = self._equations(op, w, N)
        shape = N or self.N
        return torch.cat([e.n.expand(shape).reshape(-1) for e in eqs] + [s.reshape(1) for s in sc])

    def _start(self, op):
        w = torch.zeros(self.nf * math.prod(self.N) + self.nz, dtype=DT)
        if self.guess is not None:
            v, z = self.guess(op)
            w = torch.cat([torch.as_tensor(getattr(a, 'n', a), dtype=DT).expand(self.N).reshape(-1) for a in v]
                          + [torch.as_tensor(z, dtype=DT).reshape(-1)])
        return w

    def _carry(self, op, snap):
        """Initial state read from an earlier solution that used another map or another N."""
        w, m, th, N = snap
        v, z = self._unpack(w, N)
        if self.d == 1:
            v = v @ lagrange(N[0], m.q(op.xn, th)).T
        elif N != self.N:
            return self.lift(w, self.N, N)
        return torch.cat([v.reshape(-1), z])

    def _snap(self, w, th):
        return w, self.map, th.detach().clone(), self.N

    # equilibrium layer ----------------------------------------------------
    def _jac(self, op, w):
        """Jacobian of the discrete equations at the state w by forward-mode differentiation."""
        eye = self.table('eye', lambda: torch.eye(len(w), dtype=DT))
        return torch.func.vmap(lambda e: torch.func.jvp(lambda a: self._F(op, a), (w,), (e,))[1], out_dims=1, chunk_size=512)(eye)

    def jacobian(self):
        """Jacobian at the final state, for derivatives with respect to physical parameters."""
        with torch.no_grad():
            return self._jac(self._op(self.theta), self.state)

    def solve(self, th=None, w0=None, maxit=60):
        """Newton iteration for the state; returns the state and the last Jacobian."""
        th = self.theta if th is None else th
        with torch.no_grad():
            op = self._op(th.detach())
            F = lambda w: self._F(op, w)
            w = self._start(op) if w0 is None else self._carry(op, w0)
            f = F(w)
            for _ in range(maxit):
                J = self._jac(op, w)
                dw = torch.linalg.solve(J, -f)
                step, nf = 1.0, float(f.norm())
                while True:
                    wn = w + step * dw
                    fn = F(wn)
                    if float(fn.norm()) <= (1 - 0.1 * step) * nf or nf < 1e-9 or step < 1e-4:
                        break
                    step *= 0.5
                w, f = wn, fn
                self.stats['newton'] += 1
                size = 1 + float(w.abs().max())
                if float(f.abs().max()) < 2e-14 * size or float((step * dw).abs().max()) < 1e-9 * size and step == 1.0:
                    break
        self.stats['solves'] += 1
        return w, J

    # training signal ------------------------------------------------------
    def fine(self):
        return tuple(n + n // 2 + 1 for n in self.N)

    def offnode(self, th, w0=None):
        """Residual on a finer, independent set of nodes and source nodes; differentiable in th."""
        w, J = self.solve(th, w0)
        if th.requires_grad:
            wa = w - torch.linalg.solve(J, self._F(self._op(th), w))
        else:
            wa = w
        return self._F(self._op(th, self.fine()), self.lift(wa, self.fine()), self.fine()), w, J

    def lift(self, w, M, N=None):
        """Interpolate the state from the solver nodes to M nodes."""
        N = N or self.N
        v, z = self._unpack(w, N)
        for k in range(self.d):
            v = torch.tensordot(v, transfer(N[k], M[k]), dims=([1], [1]))
        return torch.cat([v.reshape(-1), z])

    def loss(self, th, w0=None):
        r, w, J = self.offnode(th, w0)
        return 0.5 * torch.log((r ** 2).mean() + 1e-33), w

    def try_loss(self, th, w0=None):
        try:
            with torch.no_grad():
                l = float(self.loss(th, w0)[0])
            return l if math.isfinite(l) else 50.0
        except RuntimeError:
            return 50.0

    # training of the state map ----------------------------------------------
    @property
    def nmap(self):
        return sum(m.size for m in self.maps)

    def _descend(self, value, i0, i1, bounds, maxiter, floor):
        """L-BFGS-B on the entries i0:i1 of theta; value(theta) -> (loss, memo)."""
        best = [math.inf, self.theta.clone(), None]

        class Done(Exception):
            pass

        def fun(t):
            part = torch.tensor(t, dtype=DT, requires_grad=True)
            th = torch.cat([self.theta[:i0], part, self.theta[i1:]])
            try:
                l, memo = value(th, best[2])
                g, = torch.autograd.grad(l, part)
                l = float(l.detach())
            except RuntimeError:
                l = math.nan
            self.stats['grads'] += 1
            if not math.isfinite(l) or not torch.isfinite(g).all():
                return 50.0, np.zeros_like(t)
            if l < best[0]:
                best[:] = [l, th.detach().clone(), memo]
            if l < floor:
                raise Done
            return l, g.numpy()
        try:
            minimize(fun, self.theta[i0:i1].numpy().copy(), jac=True, method='L-BFGS-B', bounds=bounds,
                     options=dict(maxiter=maxiter, gtol=1e-3, ftol=1e-5, maxls=10))
        except Done:
            pass
        self.theta = best[1]
        return best[2]

    def fit(self, maxiter=30, floor=-31.0):
        """Quasi-Newton descent of the log off-node residual over the state map."""
        if self.nmap:
            def value(th, memo):
                l, w = self.loss(th, memo or self.w0)
                return l, self._snap(w, th)
            self.w0 = self._descend(value, 0, self.nmap, sum([m.bounds() for m in self.maps], []), maxiter, floor) or self.w0
        return self

    def tune(self, rounds=3):
        """Pattern search over the state map; a robust start for the descent."""
        m = self.map
        step = ([0.4] if m.edge else []) + ([0.7] if m.half else []) + [1.0, 1.1, 2.0] * len(m.ref)
        lo, hi = map(np.array, zip(*m.bounds())) if step else ((), ())
        best = self.try_loss(self.theta, self.w0)
        for _ in range(rounds):
            old = best
            for i, h in enumerate(step):
                for sgn in (1.0, -1.0):
                    moved = False
                    while True:
                        t = self.theta.clone()
                        t[i] = min(max(float(t[i]) + sgn * h, lo[i]), hi[i])
                        l = self.try_loss(t, self.w0)
                        if l > best - 0.05:
                            break
                        best, self.theta, moved = l, t, True
                    if moved:
                        break
            if best > old - 0.3:
                step = [0.4 * h for h in step]
        return self

    # training of the source maps ----------------------------------------------
    def rule_error(self, th, w):
        """Change of the operator matrices, applied to low-degree functions, when source nodes are added."""
        P = torch.stack([gauss(self.N[0])[0] ** k for k in range(4)], 1)
        out, Q = [], self.Q
        for q in (Q, Q + Q // 2 + self.N[0] // 4 + 1):
            self.Q = q
            op = self._op(th)
            self._equations(op, w)
            out.append([W[0] @ P for W in op.store])
        self.Q = Q
        return torch.stack([((A - B) ** 2).amax() for A, B in zip(*out)]).sum().sqrt()

    def fit_sources(self, scan=True):
        """Exponent and width of every source map: the widest rule whose error is close to the smallest one."""
        w = self._start(self._op(self.theta)) + 1.0
        for j in range(self.nsrc):
            i, cand, err = self.nmap + 2 * j, [], []
            m0, w0 = float(self.theta[i]), float(self.theta[i + 1])
            grid = [(math.log(m), v * math.log(10)) for m in (1.0, 2.0, 3.0, 4.0, 6.0) for v in np.arange(1.0, -9.5, -0.5)] if scan else \
                [(m0, w0 + v) for v in (0.0, 1.1, -1.1, 2.2, -2.2)]
            with torch.no_grad():
                for m, v in grid:
                    t = self.theta.clone()
                    t[i], t[i + 1] = m, v
                    cand.append(t)
                    err.append(float(self.rule_error(t, w)))
            err = np.maximum(np.nan_to_num(np.array(err), nan=1e30, posinf=1e30), 1e-13)
            m, v = min((float(t[i]), -float(t[i + 1])) for t, e in zip(cand, err) if e <= 5 * err.min())
            self.theta[i], self.theta[i + 1] = m, -v
        return self

    # growth ---------------------------------------------------------------
    def _iterated(self, q, w):
        """Field values obtained by inserting the operators back into the equation at x(q)."""
        op = self._op(self.theta, targets=q)
        eqs, _ = self._equations(op, w)
        v, _ = self._unpack(w)
        op.k = 0
        bump = [Field(a, op.Lt @ a + 1e-6) for a in v]
        out = self.residual(op, bump, w[self.nf * self.N[0]:])
        out = out[0] if isinstance(out, tuple) else out
        val = []
        for a, e, e1 in zip(v, eqs, out if isinstance(out, list) else [out]):
            slope = (e1.t - e.t) / 1e-6
            val.append(op.Lt @ a - e.t / torch.where(slope.abs() < 1e-6, torch.ones_like(slope), slope))
        return torch.stack(val)

    def _locate(self, w, order):
        """Zoom into the largest jump (order 0) or change of slope (order 1) of the iterated state."""
        lo, hi, total = 0.0, 1.0, None
        for _ in range(26):
            s = torch.linspace(lo, hi, 41, dtype=DT)
            v = self._iterated(self.map.q_of_s(s, self.theta).clamp(1e-15, 1 - 1e-15), w)
            h = float(s[1] - s[0])
            g = (v[:, 1:] - v[:, :-1]) / h
            g = g if order == 0 else (g[:, 1:] - g[:, :-1]) / h
            if total is None:
                total = (g.abs() * h).sum(1).clamp_min(1e-300)
            f, k = divmod(int((g.abs() / total[:, None]).argmax()), g.shape[1])
            c = float(s[k + order]) + (h / 2 if order == 0 else 0.0)
            e = 0.8 * float(total[f] / g[f, k].abs().clamp_min(1e-300))
            if h < 0.2 * e or h < 1e-14:
                break
            lo, hi = max(0.0, c - 4 * h), min(1.0, c + 4 * h)
        return c, e

    def grow(self):
        """Try one more neuron, a pair of end neurons or an edge layer; keep the best candidate, False if none helps."""
        base, m = self.try_loss(self.theta, self.w0), self.map
        w = self.solve(self.theta, self.w0)[0]
        head, tail, cand = self.theta[:m.size], self.theta[m.size:], []

        def add(*nn):
            extra = [x for c, e, share in nn for x in (0.0, math.log(min(max(e, 1e-12), 1.0)), share)]
            cand.append((m.like(m.edge, m.ref + [c for c, _, _ in nn]),
                         torch.cat([head, torch.tensor(extra, dtype=DT), tail])))
        if self.residual is not None:
            with torch.no_grad():
                for o in (0, 1):
                    c, e = self._locate(w, o)
                    for k in range(-3, 4):
                        add((c, e * 3.0 ** k, 4.0))
        for e in 10.0 ** np.arange(-0.5, -7, -1.0):
            for c in (0.0, 1.0):
                add((c, e, 2.0))
            add((0.0, e, 2.0), (1.0, e, 2.0))
        for c in np.linspace(0.1, 0.9, 9):
            for e in (0.2, 0.05, 0.0125):
                add((c, e, 2.0))
        if m.edge is None:
            cand += [(m.like(k, m.ref), torch.cat([torch.tensor([math.log(r)], dtype=DT), head, tail]))
                     for k in ('left', 'right', 'both') for r in (1.5, 2.0, 3.0, 4.0, 6.0)]
        L = []
        for mp, t in cand:
            self.maps[0] = mp
            L.append(self.try_loss(t, self.w0))
        j = int(np.argmin(L))
        if L[j] > base - 0.2:
            self.maps[0] = m
            return False
        self.maps[0], self.theta = cand[j]
        return True

    def run(self, tol=1e-11, max_neurons=3, max_N=None, maxiter=30, verbose=False):
        """Solve and read the error estimate; train or grow the maps and refine N until it is below tol.

        Stops early when the residual has reached rounding level or two refinements bring no gain;
        the solution with the smallest estimate is kept. After warm(other) the run starts from the maps of other.
        The attribute status then says why the run ended ('tolerance', 'rounding', 'stagnation', or 'node limit'),
        and history lists N, Q, Newton steps, residual, and estimate of every pass; report() collects both."""
        best, idle, trained, self.history, self.tol = None, 0, 0, [], tol
        max_N = max_N or (128 if self.nsrc else 288)
        if self.nsrc:
            self.fit_sources(scan=self.w0 is None)

        def check():
            c = self.error_estimate()
            c['relative'] = c['estimate'] / c['size']
            if verbose:
                print('    N', self.N, 'estimate %.1e' % c['relative'], 'residual %.1e' % c['residual'], self.describe(), flush=True)
            return c, (list(self.maps), self.theta.clone(), self.N, self.w0)

        while True:
            c, snap = check()
            open_ = self.d == 1 and c['relative'] > tol and c['residual'] > 5e-14 * c['size'] and self.N[0] >= 32
            if open_ and (trained < 2 or c['relative'] > 1e-4):
                before = self.try_loss(self.theta, self.w0)
                if self.nmap:
                    self.tune().fit(maxiter)
                if self.try_loss(self.theta, self.w0) > before - 2.5 and len(self.map.ref) < max_neurons and self.grow():
                    self.tune().fit(maxiter)
                if self.nsrc:
                    self.fit_sources(scan=False)
                c1, snap1 = check()
                if c1['relative'] < c['relative']:
                    trained += c1['relative'] < 0.1 * c['relative']
                    c, snap = c1, snap1
                self._restore(snap)
            idle = 0 if best is None or c['relative'] < 0.3 * best[0]['relative'] or c['relative'] > 1e-5 else idle + 1
            self.history.append(dict(N=self.N, Q=self.Q + self.N[0] // 2 if self.nsrc else None, newton=self.stats['newton'],
                                     residual=c['residual'] / c['size'], estimate=c['relative'], maps=self.describe()))
            if best is None or c['relative'] < best[0]['relative']:
                best = c, snap
            limit = 1.5 * max(self.N) > (max_N if self.d == 1 else 30)
            self.status = 'tolerance' if c['relative'] <= tol else 'rounding' if c['residual'] <= 5e-14 * c['size'] else \
                'stagnation' if idle >= 2 else 'node limit' if limit else None
            if self.status:
                break
            self.N = tuple(int(n * 1.5) if n > 11 else n + 4 for n in self.N)
            self._tab.pop('eye', None)
        self._restore(best[1])
        self._tab.pop('eye', None)
        return self.finalize()

    def report(self):
        """Why the last run ended, whether the tolerance was reached, and the numbers of the returned solution."""
        c = self.error_estimate()
        return dict(status=self.status, converged=c['estimate'] <= self.tol * c['size'], tolerance=self.tol, estimate=c['estimate'] / c['size'],
                    residual=c['residual'] / c['size'], N=self.N, Q=self.Q + self.N[0] // 2 if self.nsrc else None, **self.stats)

    def warm(self, other):
        """Take maps, N and the starting state from the solution of a neighbouring problem."""
        self.maps, self.theta, self.N = list(other.maps), other.theta.clone(), other.N
        self.w0 = self._snap(other.state, other.theta)
        return self

    def _restore(self, snap):
        maps, self.theta, self.N, self.w0 = snap
        self.maps = list(maps)            # a copy: growth replaces entries of the list in place

    # results --------------------------------------------------------------
    def finalize(self):
        self.state, self.J = self.solve(self.theta, self.w0)
        return self

    @property
    def operators(self):
        """Operators at the state nodes of the computed solution, for integrals and end values of the result."""
        return self._op(self.theta)

    @property
    def z(self):
        return self._unpack(self.state)[1]

    def error_estimate(self):
        """Off-node residual, norm of the inverse linearised operator and the error estimate."""
        with torch.no_grad():
            r, w, J = self.offnode(self.theta, self.w0)
        self.w0 = self._snap(w, self.theta)
        s = float(torch.linalg.matrix_norm(torch.linalg.inv(J), float('inf')))
        r = float(r.abs().max())
        return dict(residual=r, stability=s, estimate=r * s, size=max(float(w.abs().max()), 1e-300))

    def values(self, fun=None):
        """fun(op, v, z) at the solver nodes (default: the unknown fields)."""
        op = self._op(self.theta)
        op.k = 0
        v, z = self._unpack(self.state)
        out = [op.field(a) for a in v] if fun is None else fun(op, [op.field(a) for a in v], z)
        return torch.stack([a.n.expand(self.N) for a in out]) if isinstance(out, (list, tuple)) else out.n.expand(self.N)

    def __call__(self, *x, fun=None):
        """Evaluate on the tensor grid of the points x (one array per axis)."""
        u = self.values(fun)
        k0, j = u.dim() - self.d, 0
        for k, (m, p) in enumerate(zip(self.maps, x)):
            q = m.q(torch.as_tensor(p, dtype=DT), self.theta[j:j + m.size])
            j += m.size
            u = torch.tensordot(u, lagrange(self.N[k], q), dims=([k0], [1]))
        return u

    def describe(self):
        out = [m.describe(self.theta) for m in self.maps] if self.d == 1 else []
        i = sum(m.size for m in self.maps)
        src = [(math.exp(p[0]), math.exp(p[1])) for p in self.theta[i:].reshape(self.nsrc, -1)] if self.nsrc else []
        return (out[0] if out else {}) | ({'sources': src} if src else {})


class ControlNet(EquilibriumNet):
    """Optimal control: min cost(op, y, z) subject to dynamics(op, y) = 0.

    The unknown fields are y (state densities and controls) and one multiplier per constraint;
    the equations are the stationarity conditions of the discrete Lagrangian."""

    def __init__(self, domain, cost, dynamics, fields, constraints, scalars=0, scalar_constraints=0, **kw):
        self.cost, self.dyn, self.ny, self.nc = cost, dynamics, fields, constraints
        self.ns, self.nm = scalars, scalar_constraints
        super().__init__(domain, None, fields=fields + constraints, scalars=scalars + scalar_constraints, **kw)

    def _weights(self, op):
        if self.d == 1:
            return op.weights
        W = op.ax[0].weights
        for a in op.ax[1:]:
            W = W.unsqueeze(-1) * a.weights
        return W

    def _lagrangian(self, op, w, N):
        op.k = 0
        v, z = self._unpack(w, N)
        y, lam = [op.field(a) for a in v[:self.ny]], v[self.ny:]
        J = self.cost(op, y, z[:self.ns])
        out = self.dyn(op, y, z[:self.ns])
        eqs, sc = out if isinstance(out, tuple) else (out, ())
        W = self._weights(op)
        L = J + sum((W * l * (e.n if isinstance(e, Field) else e)).sum() for l, e in zip(lam, eqs))
        return L + sum(m * s for m, s in zip(z[self.ns:], sc))

    def _F(self, op, w, N=None):
        N = N or self.N
        g = torch.func.grad(lambda a: self._lagrangian(op, a, N))(w)
        v, z = self._unpack(g, N)
        return torch.cat([(v / self._weights(op)).reshape(-1), z])

    def objective(self):
        op = self._op(self.theta)
        op.k = 0
        v, z = self._unpack(self.state)
        return float(self.cost(op, [op.field(a) for a in v[:self.ny]], z[:self.ns]))
