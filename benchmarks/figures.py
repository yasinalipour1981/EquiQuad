"""Figures 2-10 from the stored results: python figures.py [numbers]"""
import glob, sys
from style import *
BASE = Path(__file__).parents[1] / 'baseline'
want = set(sys.argv[1:]) or set(map(str, range(2, 11)))
ten = lambda v: f'10^{{{round(math.log10(v))}}}'

if '2' in want:                                   # operator layer: accuracy and cost
    d, st, t = load('operators'), json.loads((BASE / 'step_time.json').read_text()), load('tables')
    fig, ax = panels(2); a = ax[0, 0]; r = d['caputo']; q = [x for x in r if 'learned' in x]
    a.plot([x['N'] for x in r], [x['L1'] for x in r], marker='s', label='Product trapezoidal rule', **conv(1, True))
    a.plot([x['N'] for x in q], [x['learned'] for x in q], marker='o', label='Trained source map', **conv(0))
    numbers(a, 'x', [4, 8, 16, 32, 64, 128]); decades(a, 'y', -17, 0, 4, -16); a.set(xlabel='Nodes: $N$', ylabel=r'Maximum error: $e_\infty$'); a.legend(loc='center right', bbox_to_anchor=(1, 0.52)); tag(a, 'a', 0.9)
    a = ax[0, 1]
    for k, lam in enumerate((1e-1, 1e-2, 1e-4, 1e-6)):
        r = [x for x in d['lorentz'] if x['lam'] == lam and x['Q'] <= 200]; Q = np.array([x['Q'] for x in r])
        A = math.asinh(1 / lam); rho = math.acosh(math.pi / (2 * A) + math.sqrt(1 + (math.pi / (2 * A)) ** 2)); z = np.linspace(8, 200, 80)
        a.plot(z, 3 * np.exp(-rho * z), '-', color='0.6', lw=0.6, zorder=1)
        a.plot(Q, [max(x['source'], 1e-16) for x in r], marker='os^D'[k], ms=3.5, label=rf'$\lambda={ten(lam)}$', **conv(k))
        if k < 2: a.plot(Q, [x['gauss'] for x in r], marker='os'[k], ms=3.5, **conv(k, True))
    decades(a, 'y', -17, 3, 4, -16); a.set(xlabel='Quadrature nodes per target: $2Q$', ylabel=r'Maximum error: $e_\infty$', xlim=(0, 200)); a.legend(loc='center right', bbox_to_anchor=(1, 0.42)); tag(a, 'b', 0.9)
    a.text(60, 1.2e1, 'Shared nodes', fontsize=7.5); a.text(120, 3e-15, 'Source map', fontsize=7.5)
    a = ax[1, 0]
    for k, (p, lab) in enumerate((('F1', 'linear Fredholm'), ('V5', 'nonlinear Volterra'))):
        r = [x for x in d['cost'] if x['problem'] == p]; a.plot([x['N'] for x in r], [x['time'] for x in r], marker='os'[k], label=f'EquiQuad solution, {lab}', **conv(k))
    for k, p in enumerate(('F1', 'V5')):
        r = [x for x in st if x['problem'] == p]; a.plot([x['N'] for x in r], [x['step'] for x in r], label='PINNIES, one L-BFGS step' if k == 0 else None, **OTHER)
    numbers(a, 'x', [4, 8, 16, 32, 64, 128]); decades(a, 'y', -4, 1); a.set(xlabel='State nodes: $N$', ylabel='Time: $t[s]$'); a.legend(loc='upper right'); tag(a, 'c')
    a.text(28, 1.45e-2, 'linear', fontsize=7, color='r', ha='center'); a.text(14, 8.5e-2, 'nonlinear', fontsize=7, color='r', ha='center')
    a = ax[1, 1]
    for k, (p, lab) in enumerate((('F1', 'Linear Fredholm'), ('V5', 'Nonlinear Volterra'), ('P5', 'Nonlinear, two dimensions'))):
        r = [x for x in d['cost'] if x['problem'] == p]; a.plot([x['N'] for x in r], [max(x['err'], 1e-16) for x in r], marker='os^'[k], label=lab, **conv(k))
        a.plot(t[p]['N'][0] if isinstance(t[p]['N'], list) else t[p]['N'], max(max(t[p]['err']), 1e-16), label='Selected $N$' if k == 2 else None, zorder=5, **STAR)
    numbers(a, 'x', [4, 8, 16, 32, 64, 128]); decades(a, 'y', -17, 0, 4, -16); a.set(xlabel='State nodes per axis: $N$', ylabel='Relative error: $e_2$'); a.legend(loc='upper right'); tag(a, 'd')
    save(fig, 'fig2_operators')

if '3' in want:                                   # error surfaces of two equations in two dimensions
    own = load('surface'); x, y = np.array(own['x']), np.array(own['y']); X, Y = np.meshgrid(x, y, indexing='ij')
    fig = plt.figure(figsize=(6.2, 4.9))
    for row, p in enumerate(('M1', 'M3')):
        ref = min((json.loads(Path(f).read_text()) for f in glob.glob(str(BASE / f'results/surface_{p}_*.json'))), key=lambda q: q['err']); print(p, 'PINNIES', {k: ref[k] for k in ('net', 'lr', 'seed', 'err', 'time')}, 'EquiQuad', own[p]['err'], own[p]['time'])
        for col, (e, name) in enumerate(((ref['error'], 'PINNIES'), (own[p]['error'], 'EquiQuad'))):
            a = surface(fig, [0.02 + 0.5 * col, 0.51 - 0.5 * row, 0.45, 0.49], X, Y, np.log10(np.maximum(np.abs(np.array(e)), 1e-18)), (-18, 0), [-16, -12, -8, -4, 0])
            a.set_xlabel('Position: $x$', labelpad=-6); a.set_ylabel('Position: $y$', labelpad=-6); a.set_zlabel(r'Error: $\log_{10}|\hat{u}-u|$', labelpad=-6)
            a.text2D(0.02, 0.95, f"({'abcd'[2 * row + col]}) {name}", transform=a.transAxes, fontsize=9, va='top')
    save(fig, 'fig3_surface')

if '4' in want:                                   # steep front
    d = load('stiff'); fig, ax = panels(); a = ax[0]; x = np.array(d['x']); s = np.linspace(0, 1, 4001)
    for k, key in enumerate(('100.0', '1000000.0')):
        ex = np.sin(2 * np.pi * s) + 1 / (1 + np.exp(np.clip(-float(key) * (s - 0.5), -700, 700)))
        a.plot(x, d['curves'][key], label='EquiQuad' if k == 0 else None, **EST); a.plot(s, ex, label='Exact solution' if k == 0 else None, **EXACT)
        a.plot(d['nodes'][key], np.full(len(d['nodes'][key]), -1.2 - 0.25 * k), '|', color=COL[2 * k], ms=4.5, mew=0.5); a.text(0.03, -1.16 - 0.25 * k, f'$k={ten(float(key))}$', fontsize=6.5, va='bottom')
    a.set(xlabel='Position: $x$', ylabel='Solution: $u(x)$', ylim=(-1.6, 1.6), xlim=(0, 1)); a.legend(loc='upper right'); tag(a, 'a')
    a = ax[1]
    for k, key in enumerate(('100.0', '10000.0', '1000000.0')):
        r = d['conv'][key]; a.plot(r['N'], r['identity'], marker='os^'[k], ms=3.5, **conv(k, True)); a.plot(r['N'], r['trained'], marker='os^'[k], ms=3.5, label=f'$k={ten(float(key))}$', **conv(k))
        L = 2 * math.asinh(0.5 * float(key) / math.pi); n = np.geomspace(16, 300, 50); a.plot(n, 0.5 * np.exp(-math.asinh(math.pi / L) * n), '-', color='0.6', lw=0.6, zorder=1)
        a.plot(d['N'][key], r['trained'][r['N'].index(d['N'][key])], label='Selected $N$' if k == 2 else None, zorder=5, **STAR)
    a.plot(600, 2.51e-3, label='PINNIES, $k=10^2$', **OTHER)
    numbers(a, 'x', [16, 32, 64, 128, 256, 512]); a.set_xlim(14, 800); decades(a, 'y', -16, 9, 4, -16); a.set(xlabel='State nodes: $N$', ylabel='Relative error: $e_2$'); a.legend(loc='upper right', ncol=2); tag(a, 'b', 0.03, 0.1)
    a.text(17, 3e0, 'Identity map', fontsize=7.5); a.text(15.5, 1e-10, 'Trained map', fontsize=7.5)
    save(fig, 'fig4_stiff')

if '5' in want:                                   # population model
    def exact(kap, u0=0.1):                       # u as a function of the accumulated population y, and x = int dy / u
        y1 = 1 + kap; f = lambda y: 1 + kap - y - (1 + kap - u0) * np.exp(-y / kap)
        for _ in range(60): y1 -= f(y1) / (-1 + (1 + kap - u0) / kap * np.exp(-y1 / kap))
        y = y1 * (1 - np.exp(-np.linspace(0, 7, 3001))); g, w = np.polynomial.legendre.leggauss(8); m, h = (y[1:] + y[:-1]) / 2, (y[1:] - y[:-1]) / 2
        return np.concatenate([[0], np.cumsum(h * (w / f(m[:, None] + h[:, None] * g)).sum(1))]), f(y)
    PX = {1.0: {.1: (.4745475, .7697319), .2: (.8210821, .6590430), .3: (1.1191119, .5840929), .4: (1.3846385, .5285185), .5: (1.6246625, .4851773), .6: (1.8466847, .4502210), .7: (2.0507052, .4212953)},
          0.5: {.1: (.1505153, .7588335), .2: (.3030323, .6357329), .3: (.4845465, .5483516), .4: (.6625668, .4766913), .5: (.8500853, .4233439), .6: (1.0031014, .3807871), .7: (1.1596169, .3481352)}}
    fig, ax = panels(); x = np.linspace(0, 5, 201)
    for a, al, t in zip(ax, (1.0, 0.5), 'ab'):
        d = load(f'population_{al}')
        for k, kap in enumerate((0.7, 0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01)):
            q = d[f'{al}/{kap}']; a.plot(x, q['u'], label='EquiQuad' if k == 0 else None, **EST)
            if al == 1: X, U = exact(kap); a.plot(X, U, label='Exact solution' if k == 0 else None, **EXACT)
            if kap in PX[al]: a.plot(*PX[al][kap], label='PINNIES, maximum' if k == 0 else None, **OTHER)
        a.set(xlabel='Time: $x$', ylabel='Population: $u(x)$', xlim=(0, 5), ylim=(0, 1)); tag(a, t, 0.9, 0.5); a.legend(loc='upper right', title=rf'$\alpha={"1" if al == 1 else "1/2"}$', title_fontsize=8)
    for a, p, q in ((ax[0], (2.55, 0.50), (0.45, 0.955)), (ax[1], (1.75, 0.455), (0.33, 0.955))):
        a.annotate('', q, p, arrowprops=dict(arrowstyle='-|>', lw=0.6, color='k', mutation_scale=7)); a.text(p[0] + 0.05, p[1] - 0.01, r'$\kappa=0.7$ to $0.01$', fontsize=8)
    save(fig, 'fig5_population')

if '6' in want:                                   # third inverse problem: u from noisy data, and the function kappa(x)
    d = load('inverse')['EX3']; q = json.loads((Path(__file__).parent / 'data' / 'pinnies_fig9.json').read_text()); fig, ax = panels(); x = np.array(d['x'])
    y = x - 2; a = ax[0]; a.plot(q['x'], q['u'], 'o', color=COL[0], ms=2.6, mfc='none', mew=0.6, label='Observations'); a.plot(x, d['u'], label='EquiQuad', **EST)
    a.plot(x, -3 + 2 * x - 4 * y ** 3 / 3 + 4 * y ** 5 / 15 - 8 * y ** 7 / 315 + y ** 9 / 945, label='Exact solution', **EXACT); a.plot(q['xp'][::4], q['up'][::4], label='PINNIES', **(OTHER | dict(ms=3.5)))
    a.set(xlabel='Position: $x$', ylabel='Solution: $u(x)$', xlim=(0, 4), ylim=(-0.3, 3.1)); a.legend(loc='upper left', ncol=2); tag(a, 'a', 0.9, 0.1)
    a = ax[1]; k, sd = np.array(d['kappa']), np.array(d['sd']); a.fill_between(x, k - sd, k + sd, label='One standard error', **REGION); a.plot(x, k, label='EquiQuad', **EST); a.plot(x, np.cos(x), label='Exact function', **EXACT)
    a.set(xlabel='Position: $x$', ylabel=r'Coefficient: $\kappa(x)$', xlim=(0, 4), ylim=(-1.3, 1.5)); a.legend(loc='upper right'); tag(a, 'b', 0.03, 0.1); save(fig, 'fig6_inverse')

if '7' in want:                                   # error against computing time
    fig, ax = panels(2); own, work = load('timing'), load('work')
    for a, p, name, t in zip(ax.flat, ('F3', 'V5', 'ID7', 'L0.1'), ('Nonlinear Fredholm equation', 'Nonlinear Volterra equation', 'Integro-differential equation', r'Lieb equation, $\lambda=0.1$'), 'abcd'):
        T = np.geomspace(0.02, 120, 26); runs, end = [], 0
        for f in glob.glob(str(BASE / f'results/pinnies_{p}_*.json')):
            h = np.array([[q[2], q[3]] for q in json.loads(Path(f).read_text())['hist']]); e = np.minimum.accumulate(np.nan_to_num(h[:, 1], nan=9e9)); i = np.searchsorted(h[:, 0], T, side='right') - 1
            runs.append(np.where(i >= 0, e[np.maximum(i, 0)], np.inf)); end = max(end, h[np.isfinite(e), 0].max())
        b = np.min(runs, 0); m = np.isfinite(b) & (T <= 1.15 * end); a.plot(T[m], b[m], label=f'PINNIES, best of {len(runs)} runs', **OTHER)
        c = np.median(runs, 0); m = np.isfinite(c) & (T <= 1.15 * end); a.plot(T[m], c[m], ':', color=COL[1], lw=1.0, label='PINNIES, median'); print(p, 'final PINNIES error: best %.1e, median %.1e' % (b[-1], c[-1]))
        w = work[p]; a.plot([q['time'] for q in w], [max(q['err'], 1e-16) for q in w], marker='o', ms=3.5, label='EquiQuad', **conv(0)); a.plot(own[p]['time'], max(own[p]['err'], 1e-16), label='EquiQuad, tolerance $10^{-11}$', zorder=5, **STAR)
        decades(a, 'x', -3, 2.3); decades(a, 'y', -17, 9, 4, -16); a.set(xlabel='Time: $t[s]$', ylabel='Relative error: $e_2$'); a.legend(loc='upper right', title=name, title_fontsize=7.5); tag(a, t)
    save(fig, 'fig7_time')

if '8' in want:                                   # ablation and quality of the estimate
    fig, ax = panels(); a = ax[0]; d = load('ablation'); L = [r['lam'] for r in d]
    for k, (key, lab) in enumerate((('fixed', 'No map'), ('one map', 'State map'), ('big', '1024 Gauss nodes'), ('source only', 'Source map'), ('both', 'Both maps'))):
        a.plot(L, [max(r[key], 1e-16) for r in d], marker=['o', 's', 'x', '^', 'D'][k], ms=4, label=lab, **conv([1, 3, 4, 2, 0][k], k < 2))
    a.plot(L, [max(r['by hand'], 1e-16) for r in d], '+', color='k', ms=5.5, label='Both, set by hand')
    decades(a, 'x', -6.2, 0.2, 1); decades(a, 'y', -17, 9, 4, -16); a.invert_xaxis(); a.set(xlabel=r'Kernel width: $\lambda$', ylabel='Relative error: $e_C$'); a.legend(loc='upper center', ncol=2, fontsize=6.8); tag(a, 'a', 0.9, 0.1)
    a = ax[1]; t = load('states') | dict(C4=load('control_check')['C4'] | dict(table='6')); z = np.array([1e-17, 1e-7]); a.fill_between(z, 1e-18, z, **REGION); a.text(3e-11, 3e-15, 'Estimate\nbelow error', fontsize=7.5, ha='center')
    for k, (sel, lab) in enumerate((('B', 'Tables B.1 to B.5'), ('Fig. 5', 'Steep front'), ('6', 'Optimal control'))):
        r = [q for q in t.values() if q['table'].startswith(sel)]; a.plot([q['err'] for q in r], [q['estimate'] for q in r], 'os^'[k], color=COL[[0, 1, 2][k]], label=lab, ms=3.8, mec='k', mew=0.4)
    r = load('lieb_check').values(); a.plot([q['err'] for q in r], [q['estimate'] for q in r], 'D', color=COL[3], ms=3.8, mec='k', mew=0.4, label='Lieb equation')
    decades(a, 'x', -16.5, -8, 2, -16); decades(a, 'y', -16.5, -1, 4, -16); a.set(xlabel=r'Error of the state: $\|w-w^{*}\|_\infty/\|w\|_\infty$', ylabel=r'Estimate: $\eta/\|w\|_\infty$'); a.legend(loc='upper right'); tag(a, 'b'); save(fig, 'fig8_ablation')

if '9' in want:                                   # Bose gas over the parameter plane
    d = load('gas_map'); X, Y = np.meshgrid(np.log10(d['c']), np.arcsinh(d['mu'])); g2 = np.array(d['g2'])
    fig = plt.figure(figsize=(6.2, 2.45)); a = surface(fig, [0.03, 0.045, 0.47, 0.99], X, Y, g2, (0, 2), [0, 0.5, 1, 1.5, 2])
    a.set_xlabel('Interaction: $c/k_T$', labelpad=-5); a.set_ylabel(r'Potential: $\mu/k_BT$', labelpad=-5); a.set_zlabel('Correlation: $g^{(2)}(0)$', labelpad=-5)
    a.set_xticks([-2, -1, 0, 1, 2], ['0.01', '0.1', '1', '10', '100']); a.set_yticks(np.arcsinh([-5, 0, 5, 100]), ['$-$5', '0', '5', '100'])
    a.text2D(0.02, 0.93, '(a)', transform=a.transAxes, fontsize=9, va='top')
    a = fig.add_axes([0.605, 0.165, 0.38, 0.80]); a.tick_params(which='both', labelsize=7.5, labelfontfamily='DejaVu Sans'); r = [q for q in load('gas_dense') if q['mu'] == 20.0]; x = [q['c'] for q in r]
    for k, (y, lab) in enumerate((([q['dense'][-1][2] for q in r], 'Shared Gauss nodes'), ([q['t_individual'] for q in r], 'EquiQuad, maps trained'), ([q['time'] for q in r], 'EquiQuad, maps predicted'))):
        a.plot(x, y, marker='s^o'[k], label=lab, **conv([1, 2, 0][k]))
    f = [q for q in load('classical')['gas'] if q['mu'] == 20.0]; a.plot([q['c'] for q in f], [q['time'] for q in f], marker='D', label='Uniform grid with FFT', **conv(3))
    decades(a, 'x', -2.15, 0.15); decades(a, 'y', -3.3, 3); a.invert_xaxis(); a.set(xlabel='Kernel width: $c/k_T$', ylabel='Time per state: $t[s]$'); a.legend(loc='upper left'); tag(a, 'b', 0.92, 0.11); save(fig, 'fig9_gas')

if '10' in want:                                  # thermometry
    d = load('gas_fit'); z = np.array(d['z']); fig, ax = panels(2)
    for a, r, t in zip(ax.flat, d['cases'], 'abc'):
        s = r['sigma']; a.plot(z, r['data'], '.', ms=2.8, color=COL[0], label='Data with noise'); a.plot(z, r['model'], label='EquiQuad fit', **EST); a.plot(z, r['clean'], label='Exact profile', **EXACT); a.plot(z, r['excited'], label='Excited states', **conv(2)); tag(a, t)
        a.set(xlabel=r'Position: $z[\mu m]$', ylabel=r'Density: $n(z)[\mu m^{-1}]$', xlim=(-150, 150)); a.set_ylim(top=1.6 * max(r['clean'])); a.legend(loc='upper right')
        a.text(0.10, 0.955, f"$T={r['T']:g}\\ nK$\n$\\mu_0/k_B={r['mu0']:g}\\ nK$\nFit: ${r['fit'][0]:.1f}\\pm{s[0]:.1f}$\n       ${r['fit'][1]:.1f}\\pm{s[1]:.1f}$", transform=a.transAxes, va='top', fontsize=7)
    a = ax[1, 1]; r = d['cases'][0]; s = np.sqrt(np.diag(r['cov'])); L = np.linalg.cholesky(np.array(r['cov'])) * math.sqrt(5.991); ph = np.linspace(0, 2 * np.pi, 200); e = L @ np.stack([np.cos(ph), np.sin(ph)])
    a.fill(r['T'] + e[0], r['mu0'] + e[1], label='95% region', **REGION); D = np.array(r['scaled'][:300]) * s; a.plot(r['T'] + D[:, 0], r['mu0'] + D[:, 1], 'o', color=COL[0], mec='none', ms=1.8, zorder=1.5, label=f'Fits to {len(D)} noise samples'); a.plot(r['T'], r['mu0'], label='Exact parameters', **STAR)
    a.set(xlabel='Temperature: $T[nK]$', ylabel=r'Chemical potential: $\mu_0/k_B[nK]$', ylim=(43.9, 46.7)); a.legend(loc='upper right'); tag(a, 'd'); save(fig, 'fig10_thermometry')
