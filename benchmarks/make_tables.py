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
                 flag(e(q['estimate'] / q['size']), q['estimate'] > 1e-11 * q['size']), ms(q['time'])))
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
all_ = [q for q in T.values() if q['table'].startswith('B')]
print('B tables: PINNIES', min(max(q['ref']) for q in all_), max(max(q['ref']) for q in all_), 'ours', min(max(q['err']) for q in all_), max(max(q['err']) for q in all_), 'time', min(q['time'] for q in all_), max(q['time'] for q in all_), 'median time', sorted(q['time'] for q in all_)[len(all_) // 2])
print('estimate below error in', [n for n, q in T.items() if q['err'] and q['estimate'] / q['size'] < max(q['err'])])

# population model -----------------------------------------------------------
p1, ph = load('population_1.0'), load('population_0.5')
PIN = {.1: 9.6e-6, .2: 7.3e-6, .3: 1.8e-5, .4: 1.9e-5, .5: 1.3e-5, .6: 4.5e-6, .7: 2.9e-5}
PSO = {.1: 5.2e-3, .2: 6.2e-2, .3: 1.1e-2, .4: None, .5: 1.5e-2, .6: 7.3e-3, .7: 6.7e-3}
L = []
for k in (.7, .6, .5, .4, .3, .2, .1, .05, .02, .01):
    a, h = p1[f'1.0/{k}'], ph[f'0.5/{k}']
    err = abs(a['umax'] - (1 + k * math.log(k / (1 + k - 0.1))))
    L.append(f"{k:g} & {'no conv.' if k == .4 else e(PSO.get(k))} & {e(PIN.get(k))} & {bold(e(max(err, 1e-16))) if k in PIN else e(max(err, 1e-16))} & {a['time']:.2f} & {h['xmax']:.7f} & {h['umax']:.10f} & {h['time']:.2f} \\\\")
(OUT / 'tab_population.tex').write_text('\n'.join(L) + '\n', encoding='utf-8')
print('population: largest |du_max|', max(abs(p1[f'1.0/{k}']['umax'] - (1 + k * math.log(k / (.9 + k)))) for k in (.7, .6, .5, .4, .3, .2, .1, .05, .02, .01)), 'largest estimate alpha=.5', max(v['estimate'] for v in ph.values()))

# optimal control ------------------------------------------------------------
dyn = {'C1': 'ordinary, integral constraint', 'C2': 'ordinary', 'C3': 'fractional system', 'C4': 'with delay', 'C5': 'ordinary, mixed cost', 'C6': 'Volterra integro-differential', 'C7': 'two-dimensional'}
L = []
for i, (n, d) in enumerate(dyn.items()):
    q = T[n]
    JP = {'C1': '0.326608', 'C2': '0.192988', 'C3': '0.000003', 'C4': '1.610533', 'C5': '0.380797', 'C6': '0.000000', 'C7': '0.000000'}[n]
    ref = q['ref']
    L.append(f"{i + 1} & {d} & {JP} & {bold('%.10f' % abs(q['J'])) if '%.6f' % abs(q['J']) != str(JP) else '%.10f' % abs(q['J'])} & {e(ref[0]) if ref else '--'} & {e(max(ref[1:])) if ref else '--'} & {bold(e(max(q['err']))) if q['err'] else '--'} & {1e3 * q['time']:.0f} \\\\")
(OUT / 'tab_control.tex').write_text('\n'.join(L) + '\n', encoding='utf-8')

# Lieb and Love --------------------------------------------------------------
li, lc = load('lieb'), load('lieb_check')          # the errors are those at fixed lambda from run_validate.py


def digits(x, d):
    m, k = f'{x:.{d}e}'.split('e')
    return m if int(k) == 0 else f'${m}{{\\times}}10^{{{int(k)}}}$'


L = []
for lam in (10., 1., .1, .01, .005, .002, .001, .0005, .0002, 1e-4, 1e-5, 1e-6):
    q = li[str(lam)]
    k = round(math.log10(lam) * 1e6) / 1e6
    lt = f'$10^{{{int(k)}}}$' if k == int(k) and lam not in (10., 1.) else (f'{lam:g}' if lam >= 1 else f'${f"{lam:e}"[0]}\\times10^{{{math.floor(k)}}}$')
    assert abs(lc[str(lam)]['energy'] / q['energy'] - 1) < 1e-15
    C = f"{q['Chat']:.{5 if q['Chat'] < 1e4 else 3 if q['Chat'] < 1e5 else 2}f}"; NJ = f"{q['NJ']:.5f}" if q['NJ'] else '--'
    L.append(f"{lt} & {digits(q['gamma'], 6)} & {digits(q['energy'], 9)} & {bold(C) if q['NJ'] and C != NJ else C} & {NJ} & {e(lc[str(lam)]['err_energy'])} & {flag(e(q['estimate']), q['estimate'] > 1e-10)} & {q['N']} & {q['time']:.1f} & {1e3 * q['solve']:.0f} \\\\")
(OUT / 'tab_lieb.tex').write_text('\n'.join(L) + '\n', encoding='utf-8')

# slab and H-function --------------------------------------------------------
sl, hf = load('slab'), load('hfun')
SO = {1.01: '8.3295', 1.02: '5.6655054562', 1.3: '0.93772556', 1.4: '0.73660355', 1.5: '0.605055'}
KW = {1.: 2.907810529078606, .5: 2.012778769997181, .1: 1.247350442494436, .01: 1.034262589374882}
right = [(f'{m:g}', f'{h:.13f}', e(abs(h - KW[m]))) for m, h in zip(KW, hf['1.0']['H'])]
L = []
rows_ = [1.001, 1.01, 1.02, 1.05, 1.1, 1.2, 1.3, 1.4, 1.5, 2.0]
for i, c in enumerate(rows_):
    q = sl[str(c)]
    r = right[i] if i < len(right) else ('', '', '')
    L.append(f"{c:g} & {bold('%.10f' % q['a']) if c in SO and '%.*f' % (len(SO[c].split('.')[1]), q['a']) != SO[c] else '%.10f' % q['a']} & {SO.get(c, '--')} & {e(q['estimate'])} & " + ' & '.join(r) + ' \\\\')
(OUT / 'tab_slab.tex').write_text('\n'.join(L) + '\n', encoding='utf-8')

# limits of the Bose gas ------------------------------------------------------
if (R / 'gas_limits.json').exists():
    nm = {'bose': 'thermal Bose gas, $n$', 'fermi': 'Tonks gas, $n$', 'luttinger': 'Luttinger liquid, $\\Delta f/n^3$'}
    short = lambda x: f'{x:.3g}' if 0.01 <= x < 1e3 else e(x, 2)
    L = [f"{nm[q['limit']]} & {('$-$' if q['mu'] < 0 else '') + format(abs(q['mu']), 'g')} & {q['c']:g} & {short(q['gamma'])} & {short(q['tau'])} & {digits(q['value'], 6)} & {digits(q['ref'], 6)} & {e(abs(q['value'] / q['ref'] - 1))} \\\\" for q in load('gas_limits')]
    (OUT / 'tab_limits.tex').write_text('\n'.join(L) + '\n', encoding='utf-8')
