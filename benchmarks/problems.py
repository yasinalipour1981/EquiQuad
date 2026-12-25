"""All benchmark problems of Afzal Aghaei et al., Comput. Phys. Commun. 327 (2026) 110255 (PINNIES).

Every entry: name -> (table, build(), outputs, exact solutions, printed relative L2 errors, printed optimum).
kap u^(v) = S + int K zeta(u); the unknown of the network is the highest derivative of u.

Nine equations are marked "Printed": there the printed form does not have the printed solution, and the form that has it is used.
ADAPTED.md lists both forms with the residual of the printed solution."""
import math
import os
import sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from equiquad import DT, ControlNet, EquilibriumNet

exp, sin, cos, e, pi, inf = torch.exp, torch.sin, torch.cos, math.e, math.pi, math.inf
one = lambda x, t: torch.ones_like(x + t)
P = {}


def lift(o, w, order, ic):
    """[u, u', ...] from the highest derivative w."""
    if order == 0:
        return [w]
    if order == 1:
        return [ic[0] + o.int(w), w]
    return [ic[0] + ic[1] * o.x + o.volterra(lambda x, t: x - t, w), ic[1] + o.int(w), w]


def single(name, table, exact, S, ref, Kf=None, Kv=None, zeta=lambda u: u[0], order=0, ic=(), kap=1.0, dom=(0, 1), mu=0.0, guess=None):
    def res(o, v, z):
        u = lift(o, v[0], order, ic)
        r = -S(o.x) if kap == 0 else kap * v[0] - S(o.x)
        if Kf is not None:
            r = r - o.fredholm(Kf, zeta(u))
        if Kv is not None:
            r = r - o.volterra(Kv, zeta(u), mu=mu)
        return r
    P[name] = dict(table=table, build=lambda **k: EquilibriumNet(dom, res, guess=guess, **k),
                   out=lambda o, v, z: [lift(o, v[0], order, ic)[0]], exact=[exact], ref=[ref], dom=[dom])


# Table B.1 ------------------------------------------------------------------
lin = lambda x: x + exp(x)
single('F1', 'B.1', lin, lambda x: exp(x) + x - 4 / 3, 4.45e-5, Kf=lambda x, t: t + 0 * x)
single('F2', 'B.1', lin, lambda x: exp(x) + x / 2 - 4 / 3 + x * e, 6.28e-5, Kf=lambda x, t: t - x)
single('F3', 'B.1', lambda x: x, lambda x: x * e, 6.87e-5, Kf=lambda x, t: -x + 0 * t, zeta=lambda u: exp(u[0]))
single('V1', 'B.1', lin, lambda x: 2 * exp(x) - 1 + x ** 3 / 6, 5.17e-5, Kv=lambda x, t: t - x)
single('V2', 'B.1', sin, lambda x: sin(x) - x * cos(x), 8.72e-3, Kv=lambda x, t: -t, kap=0)
single('V3', 'B.1', exp, lambda x: exp(2 * x) - exp(x), 7.91e-4, Kv=lambda x, t: -exp(x - t), zeta=lambda u: u[0] ** 2, kap=0,
       guess=lambda o: ([1 + o.x.n], []))
single('V4', 'B.1', exp, lambda x: 1 + 0 * x, 5.55e-5, Kv=one)
single('V5', 'B.1', exp, lambda x: exp(x) - (exp(2 * x) - 1) / 2, 1.18e-5, Kv=one, zeta=lambda u: u[0] ** 2)
single('VF1', 'B.1', lin, lambda x: 2 * exp(x) - x / 2 - 7 / 3 + x ** 3 / 6 + x * e, 5.73e-5, Kf=lambda x, t: t - x, Kv=lambda x, t: t - x)
single('VF2', 'B.1', lambda x: x * exp(x), lambda x: exp(x) - 1 - x, 6.90e-5, Kf=lambda x, t: x + 0 * t, Kv=one)
single('A1', 'B.1', lambda x: x, lambda x: 4 / 3 * x ** 1.5, 2.33e-3, Kv=lambda x, t: -one(x, t), kap=0, mu=0.5)
single('A2', 'B.1', lambda x: x, lambda x: 32 / 35 * x ** 3.5, 9.89e-4, Kv=lambda x, t: -one(x, t), zeta=lambda u: u[0] ** 3, kap=0, mu=0.5,
       guess=lambda o: ([0.2 + o.x.n], []))
single('F4', 'B.1', lambda x: 2 * exp(-x), lambda x: exp(-x), 3.71e-5, Kf=lambda x, t: exp(-(x + t)), dom=(0, inf))
# Table B.2 ------------------------------------------------------------------
single('ID1', 'B.2', exp, lambda x: 1 - e + exp(x), 5.97e-7, Kf=one, order=2, ic=(1, 1))
# Printed: second derivative; the solution sin x belongs to the first derivative.
single('ID2', 'B.2', sin, lambda x: cos(x) - 1 + math.cos(1), 1.94e-4, Kf=one, order=1, ic=(0,))
single('ID3', 'B.2', lin, lambda x: 0.5 - e + exp(x), 1.59e-5, Kf=one, order=2, ic=(1, 2))
single('ID4', 'B.2', lambda x: x, lambda x: 5 / 4 - x ** 2 / 3, 1.51e-6, Kf=lambda x, t: x ** 2 - t, zeta=lambda u: u[0] ** 2, order=1, ic=(0,))
single('ID5', 'B.2', lambda x: torch.cosh(x) + x, lambda x: exp(x) + x ** 2 / 2 - 1, 5.29e-6, Kv=lambda x, t: -(x - t + 1),
       zeta=lambda u: u[1], order=1, ic=(1,), kap=0)
single('ID6', 'B.2', sin, lambda x: 7 / 8 + x ** 2 / 4 - cos(x) + cos(2 * x) / 8, 1.41e-4, Kv=lambda x, t: -(x - t),
       zeta=lambda u: u[0] ** 2 + u[1], order=1, ic=(0,), kap=0)
single('ID7', 'B.2', exp, lambda x: 1 + x, 4.18e-3, Kv=lambda x, t: x - t, order=2, ic=(1, 1))
single('ID8', 'B.2', lambda x: 1 + exp(-x), lambda x: 9 / 4 - 5 * x / 2 - x ** 2 / 2 - 3 * exp(-x) - exp(-2 * x) / 4, 2.79e-6,
       Kv=lambda x, t: x - t, zeta=lambda u: u[0] ** 2, order=1, ic=(2,))
single('ID9', 'B.2', lambda x: 2 + 6 * x, lambda x: 9 - 5 * x - x ** 2 - x ** 3, 2.14e-6, Kf=lambda x, t: x - t, Kv=lambda x, t: x - t, order=1, ic=(2,))
single('ID10', 'B.2', lambda x: x * exp(x), lambda x: 2 * exp(x) - 2, 4.95e-7, Kf=one, Kv=one, order=1, ic=(0,))


# Table B.3: systems ---------------------------------------------------------
def system(name, exact, S, K, ref, vol, order=0, ic=((), ()), kap=1.0, dom=(0, 1), guess=None):
    def res(o, v, z):
        u = [lift(o, a, order, c)[0] for a, c in zip(v, ic)]
        act = o.volterra if vol else o.fredholm
        return [kap * v[i] - S[i](o.x) - act(K[i][0], u[0]) - act(K[i][1], u[1]) for i in range(2)]
    P[name] = dict(table='B.3', build=lambda **k: EquilibriumNet(dom, res, fields=2, guess=guess, **k),
                   out=lambda o, v, z: [lift(o, a, order, c)[0] for a, c in zip(v, ic)], exact=exact, ref=ref, dom=[dom])


xk = lambda x, t: x + 0 * t
# Printed: kernel +1 in the second column of the second equation; the solution belongs to -1.
system('S1', [lambda x: sin(x) + cos(x), lambda x: sin(x) - cos(x)], [lambda x: sin(x) + cos(x) - 4 * x, lambda x: sin(x) - cos(x)],
       [[xk, xk], [one, lambda x, t: -one(x, t)]], [1.53e-4, 1.34e-4], False, dom=(0, pi))
system('S2', [lambda x: x, lambda x: x ** 2], [lambda x: x - x ** 4 / 6, lambda x: x ** 2 - x ** 5 / 12],
       [[lambda x, t: (x - t) ** 2, lambda x, t: x - t], [lambda x, t: (x - t) ** 3, lambda x, t: (x - t) ** 2]], [1.55e-5, 3.71e-5], True)
system('S3', [lambda x: 1 + x, lambda x: 1 + x ** 2],
       [lambda x: x ** 2 / 2 + x ** 3 / 2 + x ** 4 / 12, lambda x: 1.5 * x ** 2 - x ** 3 / 6 + x ** 4 / 12],
       [[lambda x, t: -(x - t - 1), lambda x, t: -(x - t + 1)], [lambda x, t: -(x - t + 1), lambda x, t: -(x - t - 1)]], [4.99e-4, 6.64e-4], True, kap=0.0)
# Printed: kernels x - t and x + t in the second column; the solution belongs to the opposite signs.
system('S4', [cos, sin], [lambda x: -cos(x) - (2 - pi / 2), lambda x: -sin(x) + (2 - pi / 2)],
       [[lambda x, t: x - t, lambda x, t: -(x - t)], [lambda x, t: x + t, lambda x, t: -(x + t)]], [6.33e-5, 2.90e-5], False, order=2,
       ic=((1, 0), (0, 1)), dom=(0, pi / 2))
system('S5', [lambda x: 1 + x + x ** 2, lambda x: 1 - x - x ** 2],
       [lambda x: 1 + x - x ** 2 / 2 + x ** 3 / 3, lambda x: -1 - 3 * x - 1.5 * x ** 2 - x ** 3 / 3],
       [[lambda x, t: x - t, lambda x, t: x - t + 1], [lambda x, t: x - t + 1, lambda x, t: x - t]], [2.48e-6, 1.54e-5], True, order=1, ic=((1,), (1,)))


# Table B.4: several dimensions ----------------------------------------------
def multi(name, dom, exact, res, ref, table='B.4', out=lambda o, v, z: [v[0]]):
    P[name] = dict(table=table, build=lambda **k: EquilibriumNet(dom, res, **k), out=out, exact=[exact], ref=[ref], dom=dom)


multi('M1', [(0, 1), (0, 2)], lambda x, y: x ** 2 * y,
      lambda o, v, z: v[0] - (o.x[0] ** 2 * o.x[1] + 4 / 9 * o.x[0]) + 0.5 * o.fredholm(lambda y, t: t + 0 * y, o.fredholm(xk, v[0], 0), 1), 6.18e-7)
c3 = (e * e - e) / e / 2
# Printed: kernel exp(s r); the solution belongs to r exp(s).
multi('M2', [(0, 1), (-1, 1), (1, 2)], lambda x, y, z: x ** 2 * y * exp(z),
      lambda o, v, z: v[0] - o.x[0] ** 2 * o.x[1] * exp(o.x[2]) + c3
      - o.fredholm(one, o.fredholm(lambda y, s: exp(s + 0 * y), o.fredholm(lambda x, r: r + 0 * x, v[0], 0), 1), 2), 7.61e-4)
kx, ke = lambda x, t: exp(x + t), lambda x, t: exp(x + 0 * t)
# Printed for M3 to M7: u = S + int int K u; the solution x + y belongs to u = S - int int K u.
for name, K0, K1, S, ref in (
        ('M3', kx, kx, lambda x, y: (x + y - 2) * exp(2 * x + 2 * y) + (2 - y) * exp(x + 2 * y) + (2 - x) * exp(2 * x + y) + x + y - 2 * exp(x + y), 5.08e-3),
        ('M4', ke, ke, lambda x, y: x + y + exp(x + y) * (y * y * x + x * x * y) / 2, 6.18e-3),
        ('M5', one, ke, lambda x, y: x + y + exp(y) * (y * y * x + x * x * y) / 2, 2.99e-3),
        ('M6', ke, one, lambda x, y: x + y + exp(x) * (y * y * x + x * x * y) / 2, 1.72e-3),
        ('M7', one, one, lambda x, y: x + y + (y * y * x + x * x * y) / 2, 8.19e-4)):
    multi(name, [(0, 1), (0, 2)], lambda x, y: x + y, lambda o, v, z, K0=K0, K1=K1, S=S:
          v[0] - S(*o.x) + o.volterra(K1, o.volterra(K0, v[0], 0), 1), ref)


# Table B.5: partial integro-differential equations, axes (x, t) --------------
def pide(name, exact, u0, S, act, ref):
    u = lambda o, v: u0(o.x[0]) + o.int(v[0], 1)
    multi(name, [(0, 1), (0, 1)], exact, lambda o, v, z: v[0] - S(*o.x) - act(o, u(o, v)), ref, 'B.5', lambda o, v, z: [u(o, v)])


sxt, zero = lambda x, t: sin(x * t), lambda x: 0 * x
# d/dt u(x, t) = S(x, t) + int K(x, t, s) zeta(u(x, s)) ds over [0, 1], or over [0, x] in the Volterra case
pide('P1', sxt, zero, lambda x, t: x * cos(x * t) + (cos(x) - 1) / x, lambda o, u: o.fredholm(one, u, 1), 2.00e-4)
pide('P2', sxt, zero, lambda x, t: x * cos(x * t) - x + x * cos(x), lambda o, u: o.x[0] ** 2 * o.fredholm(one, u, 1), 1.02e-4)
pide('P3', sxt, zero, lambda x, t: x * cos(x * t) - x * sin(t) + x * sin(t) * cos(x), lambda o, u: o.x[0] ** 2 * sin(o.x[1]) * o.fredholm(one, u, 1), 1.12e-4)
pide('P4', sxt, zero, lambda x, t: x * cos(x * t) + t * (x * cos(x) - sin(x)) / x, lambda o, u: o.x[0] * o.x[1] * o.fredholm(lambda t, s: s + 0 * t, u, 1), 1.01e-4)
pide('P5', sxt, zero, lambda x, t: x * cos(x * t) + (cos(x) * sin(x) - x) / (2 * x), lambda o, u: o.fredholm(one, u ** 2, 1), 2.35e-4)
pide('P6', sxt, zero, lambda x, t: x * cos(x * t) + (cos(x ** 2) - 1) / x, lambda o, u: o.upto(u, 1, o.x[0].n), 2.35e-5)
pide('P7', lambda x, t: exp(x - t), exp, lambda x, t: -exp(x - t) + 1 - exp(x), lambda o, u: o.upto(u, 1, o.x[0].n), 2.77e-5)

# Fig. 5: stiff Fredholm equation --------------------------------------------
for k, ref in ((1e2, 2.51e-3), (1e3, None), (1e4, None), (1e5, None), (1e6, None)):
    single(f'K{k:.0e}'.replace('+0', ''), 'Fig. 5', lambda x, k=k: sin(2 * pi * x) + torch.sigmoid(k * (x - 0.5)),
           lambda x, k=k: sin(2 * pi * x) + torch.sigmoid(k * (x - 0.5)) - 0.25, ref, Kf=lambda x, t: 0.5 * one(x, t))

# package comparison, Eq. (3) of the reference --------------------------------
single('E3', 'Fig. 10', lambda x: exp(-x) * torch.cosh(x), lambda x: 0 * x, None, Kv=lambda x, t: exp(t - x), order=1, ic=(1,), dom=(0, 5))
P['E3']['build'] = lambda **k: EquilibriumNet((0, 5), lambda o, v, z: v[0] + 1 + o.int(v[0]) - o.volterra(lambda x, t: exp(t - x), 1 + o.int(v[0])), **k)


# Table 6: optimal control ----------------------------------------------------
def control(name, exact, ref, J, dom, cost, dyn, out, fields=2, constraints=1, sc=0, **opt):
    P[name] = dict(table='6', build=lambda **k: ControlNet(dom, cost, dyn, fields, constraints, scalar_constraints=sc, **(opt | k)),
                   out=out, exact=exact, ref=ref, dom=[dom] if not isinstance(dom, list) else dom, J=J)


ch, sh = torch.cosh, torch.sinh
control('C1', [lambda t: e * 2 * ch(t) / (2 * e * e - 2), lambda t: e * 2 * sh(t) / (2 * e * e - 2)], [5.05e-3, 8.53e-4], (0.328259, 0.326608), (0, 1),
        lambda o, y, z: o.total(y[1] ** 2 + o.int(y[0]) ** 2), lambda o, y, z: ([y[0] - y[1]], [o.total(y[0]) - 0.5]),
        lambda o, y, z: [y[1], o.int(y[0])], sc=1)
r2 = math.sqrt(2)
kq = (2 * r2 - 3) / (-math.exp(2 * r2) + 2 * r2 - 3)
control('C2', [lambda t: kq * (r2 + 1) * exp(r2 * t) - (1 - kq) * (r2 - 1) * exp(-r2 * t), lambda t: kq * exp(r2 * t) + (1 - kq) * exp(-r2 * t)],
        [4.04e-2, 9.25e-4], (0.192909, 0.192988), (0, 1), lambda o, y, z: o.total(y[1] ** 2 + (1 + o.int(y[0])) ** 2) / 2,
        lambda o, y, z: [y[1] - y[0] - 1 - o.int(y[0])], lambda o, y, z: [y[1], 1 + o.int(y[0])])
sp = math.sqrt(pi)
f1, f2, fu = (lambda t: 1 + t ** 1.5), (lambda t: t ** 2.5), (lambda t: 3 * sp / 4 * t - t ** 2.5)
control('C3', [fu, f1, f2], [2.70e-3, 7.78e-4, 8.79e-4], (0.0, 3e-6), (0, 1),
        lambda o, y, z: o.total((1 + o.frac_int(y[0], .5) - f1(o.x)) ** 2 + (o.frac_int(y[1], .5) - f2(o.x)) ** 2 + (y[2] - fu(o.x)) ** 2),
        lambda o, y, z: [y[0] - o.frac_int(y[1], .5) - y[2], y[1] - 1 - o.frac_int(y[0], .5) - 15 * sp / 16 * o.x ** 2 + o.x ** 1.5 + 1],
        lambda o, y, z: [y[2], 1 + o.frac_int(y[0], .5), o.frac_int(y[1], .5)], fields=3, constraints=2, edge='left', r=2.0)


def delay(o, y):
    return 1 + o.int(y[0]), 1 + o.total(y[0]) + o.int(y[1])


control('C4', [], [], (1.647874, 1.610533), (0, 1),
        lambda o, y, z: o.total(y[2] ** 2 + y[3] ** 2 + delay(o, y)[0] ** 2 + delay(o, y)[1] ** 2) / 2,
        lambda o, y, z: [y[0] - y[2] - 1, y[1] - y[3] - delay(o, y)[0]], lambda o, y, z: [y[2], y[3], *delay(o, y)], fields=4, constraints=2)
control('C5', [lambda t: -(torch.tanh(1 - t) + 0.5) * ch(1 - t) / math.cosh(1), lambda t: ch(1 - t) / math.cosh(1)], [9.99e-3, 5.87e-4],
        (math.tanh(1) / 2, None), (0, 1), lambda o, y, z: o.total(y[1] ** 2 + 1.25 * (1 + o.int(y[0])) ** 2 + y[1] * (1 + o.int(y[0]))) / 2,
        lambda o, y, z: [y[0] - 0.5 * (1 + o.int(y[0])) - y[1]], lambda o, y, z: [y[1], 1 + o.int(y[0])])
control('C6', [lambda t: 2 * t + 1, lambda t: exp(t ** 2)], [7.78e-5, 3.29e-6], (0.0, None), (0, 1),
        lambda o, y, z: o.total((1 + o.int(y[0]) - exp(o.x ** 2)) ** 2 + (y[1] - 2 * o.x - 1) ** 2),
        lambda o, y, z: [y[0] - y[1] + 1 + o.int(y[0]) - o.volterra(lambda t, s: t * (2 * t + 1) * exp(s * (t - s)), 1 + o.int(y[0]))],
        lambda o, y, z: [y[1], 1 + o.int(y[0])])


def c7(o, y, z):
    s, t, p, u = o.x[0], o.x[1], y[0], y[1]
    c, cs = o.int(o.int(p, 0), 1), o.int(p, 1)
    f = -cos(t ** 4 * sin(s)) - t ** 3 * (t * sin(2 * s) - t * sin(s) + 3 * sin(2 * s)) + 4 * sin(s) * t ** 3
    return [o.int(p, 0) - cos(c) - 2 * sin(s) * cs - o.diff(cs, 0) - 6 * sin(s) * u - f]


control('C7', [lambda s, t: t ** 3 * cos(s), lambda s, t: t ** 4 * sin(s)], [1.17e-4, 2.33e-4], (0.0, None), [(0, 1), (0, 1)],
        lambda o, y, z: o.total((o.int(o.int(y[0], 0), 1) - o.x[1] ** 4 * sin(o.x[0])) ** 2 + (y[1] - o.x[1] ** 3 * cos(o.x[0])) ** 2),
        c7, lambda o, y, z: [y[1], o.int(o.int(y[0], 0), 1)])
