"""The nine equations of the reference paper whose printed form does not have the printed solution: residual of the printed solution
in the printed form and in the form solved here. Gauss quadrature with NumPy only, without the package.  Output: ADAPTED.md"""
import json
from pathlib import Path
import numpy as np
from numpy import cos, exp, pi, sin
HERE = Path(__file__).parent
g, w = np.polynomial.legendre.leggauss(40); g, w = (g + 1) / 2, w / 2


def fred(K, u, a, b):
    t = a + (b - a) * g
    return lambda x: (b - a) * (w * K(x[:, None], t) * u(t)).sum(1)


def volt2(K, u):                                  # int_0^y int_0^x K(x, y, r, s) u(r, s) dr ds
    def I(x, y):
        r, s = x[:, None, None] * g[:, None], y[:, None, None] * g
        return x * y * (w[:, None] * w * K(x[:, None, None], y[:, None, None], r, s) * u(r, s)).sum((1, 2))
    return I


one, x1, x2, add = (lambda x, t: 1 + 0 * x * t), np.linspace(0, 1, 21), None, lambda x, y: x + y
X, Y = (a.ravel() for a in np.meshgrid(np.linspace(0, 1, 11), np.linspace(0, 2, 11)))
R = []


def row(name, table, printed, used, change, code, rp, ru):
    R.append(dict(id=name, table=table, printed=printed, used=used, change=change, code=code, printed_residual=float(max(np.abs(r).max() for r in rp)), used_residual=float(max(np.abs(r).max() for r in ru))))


I = fred(one, sin, 0, 1)(x1); S = cos(x1) - 1 + cos(1)
row('ID2', 'B.2, second row', "u'' = S + int_0^1 u dt", "u' = S + int_0^1 u dt", 'order of the derivative', 'not contained', [-sin(x1) - S - I], [cos(x1) - S - I])
x = pi * x1; u1, u2 = (lambda t: sin(t) + cos(t)), (lambda t: sin(t) - cos(t)); k = lambda x, t: x + 0 * t
a, b, c, d = fred(k, u1, 0, pi)(x), fred(k, u2, 0, pi)(x), fred(one, u1, 0, pi)(x), fred(one, u2, 0, pi)(x)
e1, e2 = u1(x) - (sin(x) + cos(x) - 4 * x) - a - b, u2(x) - (sin(x) - cos(x)) - c
row('S1', 'B.3, first system', 'second equation: ... + int_0^pi (u1 + u2) dt', 'second equation: ... + int_0^pi (u1 - u2) dt', 'sign of one kernel', 'not contained', [e1, e2 - d], [e1, e2 + d])
x = pi / 2 * x1; m, p = (lambda x, t: x - t), (lambda x, t: x + t)
a, b, c, d = (fred(K, u, 0, pi / 2)(x) for K, u in ((m, cos), (m, sin), (p, cos), (p, sin)))
s1, s2 = -cos(x) - (2 - pi / 2), -sin(x) + (2 - pi / 2)
row('S4', 'B.3, fourth system', "u1'' = S1 + int (x - t)(u1 + u2) dt, u2'' = S2 + int (x + t)(u1 + u2) dt", "u1'' = S1 + int (x - t)(u1 - u2) dt, u2'' = S2 + int (x + t)(u1 - u2) dt",
    'sign of the kernels of u2', 'not contained', [-cos(x) - s1 - a - b, -sin(x) - s2 - c - d], [-cos(x) - s1 - a + b, -sin(x) - s2 - c + d])
r, s, z = g, -1 + 2 * g, 1 + g; W = 2 * w[:, None] * w                  # solution x^2 y exp(z), constant in the source term
C, J = (exp(2) - exp(1)) / exp(1) / 2, lambda K: (W * K(r[:, None], s) * r[:, None] ** 2 * s).sum() * (w * exp(z)).sum()
row('M2', 'B.4, second row', 'kernel exp(r s)', 'kernel r exp(s)', 'form of the kernel', 'used form', [np.array(C - J(lambda r, s: exp(r * s)))], [np.array(C - J(lambda r, s: r * exp(s)))])
P = X * Y * (X + Y) / 2
for name, Ks, K, S in (('M3', 'exp(x + y + r + s)', lambda x, y, r, s: exp(x + y + r + s), X + Y + exp(X + Y) * ((X + Y - 2) * exp(X + Y) - (X - 2) * exp(X) - (Y - 2) * exp(Y) - 2)),
                       ('M4', 'exp(x + y)', lambda x, y, r, s: exp(x + y) + 0 * r * s, X + Y + exp(X + Y) * P), ('M5', 'exp(y)', lambda x, y, r, s: exp(y) + 0 * r * s, X + Y + exp(Y) * P),
                       ('M6', 'exp(x)', lambda x, y, r, s: exp(x) + 0 * r * s, X + Y + exp(X) * P), ('M7', '1', lambda x, y, r, s: 1 + 0 * r * s, X + Y + P)):
    I = volt2(K, add)(X, Y)
    row(name, f'B.4, row {int(name[1])}', f'u = S + int int K u, K = {Ks}', f'u = S - int int K u, K = {Ks}', 'sign of the integral', 'used form' if name == 'M3' else 'not contained', [X + Y - S - I], [X + Y - S + I])
runs = json.loads((HERE / '../baseline/results/adapted.json').read_text()) if (HERE / '../baseline/results/adapted.json').exists() else {}
pub = dict(ID2=1.94e-4, S1=1.53e-4, S4=6.33e-5, M2=7.61e-4, M3=5.08e-3, M4=6.18e-3, M5=2.99e-3, M6=1.72e-3, M7=8.19e-4)
L = ['# Equations solved in an adapted form', '', 'Nine of the 42 equations in Appendix B of Comput. Phys. Commun. 327 (2026) 110255 do not have the printed solution in their printed form.',
     'The form solved here has it. The table gives the largest residual of the printed solution in both forms (`check_adapted.py`, Gauss quadrature without the package).',
     'The released code of the reference (`examples/usage.ipynb`, commit 4800718) contains two of the nine equations, and both in the form used here.',
     'The last three columns are relative L2 errors of PINNIES: the published value, and the median and the smallest one of three runs of the released package on the form used here (`baseline/run_adapted.py`). They are the numbers of Table 3 of the paper.', '',
     '| Name | Place | Printed form | Form solved | Difference | Released code | Residual, printed | Residual, solved | PINNIES, published | PINNIES, median of the reruns | PINNIES, best rerun |', '|---|---|---|---|---|---|---|---|---|---|---|']
for q in R:
    E = sorted(v['err'] for v in runs.get(q['id'], [])); q['published'], q['rerun'], q['median'] = pub[q['id']], E[0] if E else None, E[len(E) // 2] if E else None
    L.append(f"| {q['id']} | {q['table']} | `{q['printed']}` | `{q['used']}` | {q['change']} | {q['code']} | {q['printed_residual']:.1e} | {q['used_residual']:.0e} | {q['published']:.1e} | {'' if q['median'] is None else '%.1e' % q['median']} | {'' if q['rerun'] is None else format(q['rerun'], '.1e')} |")
    print(q['id'], 'printed %.2e' % q['printed_residual'], 'used %.1e' % q['used_residual'], 'published', q['published'], 'rerun', q['rerun'])
(HERE / 'ADAPTED.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
(HERE / 'results' / 'adapted.json').write_text(json.dumps(R))
