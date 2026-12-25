"""Table rows of the paper from the stored results; output folder: environment variable EQUIQUAD_OUT, otherwise benchmarks/output."""
import json, math, os
from pathlib import Path
R = Path(__file__).parent / 'results'
load = lambda n: json.loads((R / f'{n}.json').read_text())
OUT = Path(os.environ.get('EQUIQUAD_OUT', Path(__file__).parent / 'output'))
OUT.mkdir(parents=True, exist_ok=True)


def e(x, d=1):
    if x is None: return '--'
    if x == 0: return '0'
    m, k = f'{x:.{d}e}'.split('e')
    return f'${m}{{\\times}}10^{{{int(k)}}}$'


def bold(x):
    """The more accurate value of a comparison."""
    return x if x in ('--', '') else '$\\boldsymbol{' + x[1:-1] + '}$' if x[0] == '$' else f'\\textbf{{{x}}}'


def flag(x, open_):
    """Estimates above the tolerance carry an asterisk."""
    return x + '\\rlap{$^*$}' if open_ else x


def dagger(x):                                         # not published, computed by us
    return x + '\\rlap{$^\\ddagger$}'


def near(x, tol, d=1):
    """An estimate above the tolerance is printed with enough digits to show this."""
    while x > tol and float(f'{x:.{d}e}') <= tol: d += 1
    return e(x, d)


ms = lambda t: f'{1e3 * t:.1f}' if t < 0.00995 else f'{1e3 * t:.0f}'
ADAPTED = 'ID2', 'S1', 'S4', 'M2', 'M3', 'M4', 'M5', 'M6', 'M7'
T = load('tables')
desc = {
 'F1': '$t\\,u$', 'F2': '$(t-x)u$', 'F3': '$-x\\,\\mathrm{e}^{u}$', 'V1': '$(t-x)u$', 'V2': '$-t\\,u$ (I)', 'V3': '$-\\mathrm{e}^{x-t}u^2$ (I)', 'V4': '$u$', 'V5': '$u^2$',
 'VF1': '$(t-x)u$ twice', 'VF2': '$x\\,u$ and $u$', 'A1': 'V: $(x-t)^{-1/2}u$ (I)', 'A2': 'V: $(x-t)^{-1/2}u^3$ (I)', 'F4': '$\\mathrm{e}^{-(x+t)}u$, $b=\\infty$',
 'ID1': '$u$', 'ID2': '$u$', 'ID3': '$u$', 'ID4': '$(x^2-t)u^2$', 'ID5': "$(x-t+1)u'$ (I)", 'ID6': "$(x-t)(u^2+u')$ (I)", 'ID7': '$(x-t)u$', 'ID8': '$(x-t)u^2$', 'ID9': '$(x-t)u$ twice', 'ID10': '$u$ twice',
 'S1': 'F: two fields', 'S2': 'V: two fields', 'S3': 'V: two fields (I)', 'S4': "F: with $u''$", 'S5': "V: with $u'$",
 'M1': 'F: $x\\,t\\,u$, 2D', 'M2': 'F: $r\\,\\mathrm{e}^{s}u$, 3D', 'M3': 'V: $\\mathrm{e}^{x+y+s+t}$$u$, 2D', 'M4': 'V: $\\mathrm{e}^{x+y}$$u$, 2D', 'M5': 'V: $\\mathrm{e}^{y}$$u$, 2D', 'M6': 'V: $\\mathrm{e}^{x}$$u$, 2D', 'M7': 'V: $u$, 2D',
 'P1': 'F: $u$', 'P2': 'F: $x^2u$', 'P3': 'F: $x^2\\sin(t)u$', 'P4': 'F: $xts\\,u$', 'P5': 'F: $u^2$', 'P6': 'V: $u$', 'P7': 'V: $u$'}
rows = []
for n, d in desc.items():
    q = T[n]
    pre = 'F: ' if n in ('F1', 'F2', 'F3', 'F4', 'ID1', 'ID2', 'ID3', 'ID4') else 'V: ' if n in ('V1', 'V2', 'V3', 'V4', 'V5', 'ID5', 'ID6', 'ID7', 'ID8') else 'VF: ' if n in ('VF1', 'VF2', 'ID9', 'ID10') else ''
    assert max(q['err']) < max(q['ref'])
    rows.append((q['table'], pre + d + ('$^\\dagger$' if n in ADAPTED else ''), e(max(q['ref']), 1), bold(e(max(max(q['err']), 1e-17))),
                 flag(near(q['estimate'] / q['size'], 1e-11), q['estimate'] > 1e-11 * q['size']), ms(q['time'])))
half = [('B.1', 'B.2'), ('B.3', 'B.4', 'B.5')]
name = {'B.1': 'Integral equations', 'B.2': 'Integro-differential equations', 'B.3': 'Systems', 'B.4': 'Several dimensions', 'B.5': 'Partial integro-differential equations'}
def block(ts):
    out = []
    for t in ts:
        out.append(f'\\multicolumn{{5}}{{HALF}}{{\\emph{{{name[t]} (Table {t})}}}}')
        out += [' & '.join(r[1:]) for r in rows if r[0] == t]
    return out
A, B = block(half[0]), block(half[1])
L = []
for i in range(max(len(A), len(B))):
    a = A[i] if i < len(A) else ' & & & & '
    b = B[i] if i < len(B) else ' & & & & '
    L.append(a.replace('HALF', '@{}l') + ' & ' + b.replace('HALF', 'l') + ' \\\\')
(OUT / 'tab_bench.tex').write_text('\n'.join(L) + '\n', encoding='utf-8')
# the nine adapted equations: released PINNIES package and EquiQuad on the same form
AD = json.loads((R.parent.parent / 'baseline' / 'results' / 'adapted.json').read_text()); L = []
for n in ADAPTED:
    E = sorted(q['err'] for q in AD[n]); q = T[n]; assert max(q['err']) < E[0] and len(E) == 3
    L.append(' & '.join([('F: ' if n == 'ID2' else '') + desc[n] + (' (Table B.2)' if n == 'ID2' else ''), e(max(q['ref'])), e(E[1]), e(E[0]), bold(e(max(q['err'])))]))
L = [a + ' & ' + b + ' \\\\' for a, b in zip(L[:5], L[5:] + [' & & & & '])]
(OUT / 'tab_adapted.tex').write_text('\n'.join(L) + '\n', encoding='utf-8')
all_ = [q for q in T.values() if q['table'].startswith('B')]
print('B tables: PINNIES', min(max(q['ref']) for q in all_), max(max(q['ref']) for q in all_), 'ours', min(max(q['err']) for q in all_), max(max(q['err']) for q in all_), 'time', min(q['time'] for q in all_), max(q['time'] for q in all_), 'median time', sorted(q['time'] for q in all_)[len(all_) // 2])
print('estimate below error in', [n for n, q in T.items() if q['err'] and q['estimate'] / q['size'] < max(q['err'])])

# population model -----------------------------------------------------------
p1, ph = load('population_1.0'), load('population_0.5')
PIN = {.1: 9.6e-6, .2: 7.3e-6, .3: 1.8e-5, .4: 1.9e-5, .5: 1.3e-5, .6: 4.5e-6, .7: 2.9e-5}
GAPS = json.loads((R.parent.parent / 'baseline' / 'results' / 'gaps.json').read_text())      # our runs of the released package, best of three
own = lambda n, k: dagger(e(min(q[k] for q in GAPS[n])))
L = []
for k in (.7, .6, .5, .4, .3, .2, .1, .05, .02, .01):
    a, h = p1[f'1.0/{k}'], ph[f'0.5/{k}']
    err, g = abs(a['umax'] - (1 + k * math.log(k / (1 + k - 0.1)))), load('population_check')[f'0.5/{k}']
    assert all(f'{h[n]:.{d}f}' == f'{g[n]:.{d}f}' for n, d in (('xmax', 7), ('umax', 10)))            # all printed digits agree with tests/check_population.py
    L.append(f"{k:g} & {e(PIN[k]) if k in PIN else own(f'P{k}', 'err')} & {bold(e(max(err, 1e-16)))} & {a['time']:.2f} & {h['xmax']:.7f} & {h['umax']:.10f} & {h['time']:.2f} \\\\")
(OUT / 'tab_population.tex').write_text('\n'.join(L) + '\n', encoding='utf-8')
print('population: largest |du_max|', max(abs(p1[f'1.0/{k}']['umax'] - (1 + k * math.log(k / (.9 + k)))) for k in (.7, .6, .5, .4, .3, .2, .1, .05, .02, .01)), 'largest estimate alpha=.5', max(v['estimate'] for v in ph.values()))

# optimal control ------------------------------------------------------------
l2 = load('control_check')['C4']['l2']               # delay problem: errors against the solution of the optimality conditions
dyn = {'C1': 'ordinary, integral constraint', 'C2': 'ordinary', 'C3': 'fractional system', 'C4': 'with delay$^\\ddagger$', 'C5': 'ordinary, mixed cost', 'C6': 'Volterra integro-differential', 'C7': 'two-dimensional'}
L = []
for i, (n, d) in enumerate(dyn.items()):
    q = T[n]
    JP = {'C1': '0.326608', 'C2': '0.192988', 'C3': '0.000003', 'C4': '1.610533', 'C5': '0.380797', 'C6': '0.000000', 'C7': '0.000000'}[n]
    control, state, ours = (*(e(min(q[k] for q in GAPS[n])) for k in ('control', 'state')), max(l2)) if n == 'C4' else (e(q['ref'][0]), e(max(q['ref'][1:])), max(q['err']))
    L.append(f"{i + 1} & {d} & {JP} & {bold('%.10f' % abs(q['J'])) if '%.6f' % abs(q['J']) != str(JP) else '%.10f' % abs(q['J'])} & {control} & {state} & {bold(e(ours))} & {1e3 * q['time']:.0f} \\\\")
(OUT / 'tab_control.tex').write_text('\n'.join(L) + '\n', encoding='utf-8')

# Lieb and Love --------------------------------------------------------------
li, lc = load('lieb'), load('lieb_check')          # the errors are those at fixed lambda from run_validate.py


def digits(x, d):
    m, k = f'{x:.{d}e}'.split('e')
    return m if int(k) == 0 else f'${m}{{\\times}}10^{{{int(k)}}}$'


PAF = {.1: 2.93898079847, 1e-4: 2500.96519631, 1e-5: 25001.1483383}       # Paffuti, C / R in Gaussian units
CL = {q['lam']: q['capacitance'] for q in load('classical')['lieb']}         # product integration or expansion for a small gap
L = []
for lam in (10., 1., .1, .01, .005, .002, .001, .0005, .0002, 1e-4, 1e-5, 1e-6):
    q = li[str(lam)]
    k = round(math.log10(lam) * 1e6) / 1e6
    lt = f'$10^{{{int(k)}}}$' if k == int(k) and lam not in (10., 1.) else (f'{lam:g}' if lam >= 1 else f'${f"{lam:e}"[0]}\\times10^{{{math.floor(k)}}}$')
    assert abs(lc[str(lam)]['energy'] / q['energy'] - 1) < 1e-15
    C = f"{q['Chat']:.{5 if q['Chat'] < 1e4 else 3 if q['Chat'] < 1e5 else 2}f}"; nd = len(C.split('.')[1]); NJ = f"{q['NJ'] or math.pi * PAF.get(lam, CL[lam]):.{nd}f}"; mark = '' if q['NJ'] else '\\rlap{$^\\dagger$}' if lam in PAF else '\\rlap{$^\\ddagger$}'
    print('capacitance', lam, C, NJ, math.pi * CL[lam])
    L.append(f"{lt} & {digits(q['gamma'], 6)} & {digits(q['energy'], 9)} & {bold(C) if C != NJ else C} & {NJ}{mark} & {e(lc[str(lam)]['err_energy'])} & {flag(e(q['estimate']), q['estimate'] > 1e-10)} & {q['N']} & {q['time']:.1f} & {1e3 * q['solve']:.0f} \\\\")
(OUT / 'tab_lieb.tex').write_text('\n'.join(L) + '\n', encoding='utf-8')

# slab and H-function --------------------------------------------------------
sl, hf = load('slab'), load('hfun')
SO = {1.01: '8.3295', 1.02: '5.6655054562', 1.3: '0.93772556', 1.4: '0.73660355', 1.5: '0.605055'}
KW = {1.: 2.907810529078606, .5: 2.012778769997181, .1: 1.247350442494436, .01: 1.034262589374882}
right = [(f'{m:g}', f'{h:.13f}', e(abs(h - KW[m]))) for m, h in zip(KW, hf['1.0']['H'])]
GA = load('slab_check')                                # Galerkin method, tests/check_slab.py
L = []
rows_ = [1.001, 1.01, 1.02, 1.05, 1.1, 1.2, 1.3, 1.4, 1.5, 2.0]
for i, c in enumerate(rows_):
    q = sl[str(c)]
    r = right[i] if i < len(right) else ('', '', '')
    d = next(d for d in (10, 9, 8) if f"{q['a']:.{d}f}" == f"{GA[str(c)]['a']:.{d}f}"); a = f"{q['a']:.{d}f}"          # digits on which both methods agree
    ref = SO[c] if c in SO else dagger(f"{GA[str(c)]['a']:.{d}f}")
    L.append(f"{c:g} & {bold(a) if c in SO and '%.*f' % (len(SO[c].split('.')[1]), q['a']) != SO[c] else a} & {ref} & {e(q['estimate'])} & " + ' & '.join(r) + ' \\\\')
(OUT / 'tab_slab.tex').write_text('\n'.join(L) + '\n', encoding='utf-8')

# limits of the Bose gas ------------------------------------------------------
if (R / 'gas_limits.json').exists():
    nm = {'bose': 'thermal Bose gas, $n$', 'fermi': 'Tonks gas, $n$', 'luttinger': 'Luttinger liquid, $\\Delta f/n^3$'}
    short = lambda x: f'{x:.3g}' if 0.01 <= x < 1e3 else e(x, 2)

    def common(f, a, b, d):                        # printed with d digits after the point, or with fewer if the independent value differs
        while f(a, d) != f(b, d): d -= 1
        return f(a, d), d
    L = []
    for q in load('gas_limits'):
        (v, d), (r, _) = common(digits, q['value'], q['check'], 6), common(lambda x, d: e(abs(x / q['ref'] - 1), d), q['value'], q['check'], 1)
        L.append(f"{nm[q['limit']]} & {('$-$' if q['mu'] < 0 else '') + format(abs(q['mu']), 'g')} & {q['c']:g} & {short(q['gamma'])} & {short(q['tau'])} & {v} & {digits(q['ref'], d)} & {r} \\\\")
    (OUT / 'tab_limits.tex').write_text('\n'.join(L) + '\n', encoding='utf-8')
