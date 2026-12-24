"""Fig. 1: architecture; every inset shows computed data of the Lieb equation with lambda = 0.05 and 24 state nodes."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np, torch
from matplotlib.patches import FancyArrowPatch, Rectangle
from style import *
from equiquad import physics as ph
from equiquad.quadrature import DT, gauss

lam, N = 0.05, 24
raw = ph.lieb(lam, N=N).finalize()
net = ph.lieb(lam, N=N); net.fit_sources()
for _ in range(1): net.grow(); net.tune().fit(30)
net.finalize()
op = net._op(net.theta); x, w = op.x.n.numpy(), net.state.numpy()
res = lambda n: (lambda r, n=n: (n.map.x(gauss(37)[0], n.theta)[0].detach().numpy(), np.abs(r.detach().numpy())))(n.offnode(n.theta, n.w0)[0])
print(net.describe(), net.error_estimate()['residual'], raw.error_estimate()['residual'])
W = op.store[0][0].numpy() if op.store else None
if W is None: net._equations(op, net.state); W = op.store[0][0].numpy()

B, H, S = 0.42, 3.86, 6.45 / 7.2                   # lower edge and height of the drawing, printed size per unit
fig = plt.figure(figsize=(6.45, H * S)); bg = fig.add_axes([0, 0, 1, 1]); bg.set(xlim=(0, 7.2), ylim=(B, B + H)); bg.axis('off')
TRAINED, SOLVED, RESULT = '#fdeadd', '#e3eefa', '#e6f3dc'          # tints of the boxes


def box(x0, y0, wd, h, title, sub=None, fc='white', ls='-'):
    bg.add_patch(Rectangle((x0, y0), wd, h, fc=fc, ec='k', lw=0.6, ls=ls, zorder=1))
    bg.text(x0 + wd / 2, y0 + h - 0.14, title, ha='center', va='center', fontsize=8.5, family='cmb10', zorder=3)
    if sub: bg.text(x0 + wd / 2, y0 + 0.17, sub, ha='center', va='center', fontsize=7.2, zorder=3)


def arrow(a, b, color='k', lw=0.8):
    bg.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=7, color=color, lw=lw, shrinkA=0, shrinkB=0, zorder=2))


def inset(x0, y0, wd, h, **k):
    a = fig.add_axes([x0 / 7.2, (y0 - B) / H, wd / 7.2, h / H], zorder=5); a.grid(False); a.tick_params(which='both', labelsize=5.5, labelfontfamily='DejaVu Sans', length=2, pad=1.5); a.set(**k)
    a.xaxis.label.set_size(7); a.yaxis.label.set_size(7); a.xaxis.labelpad = 0.3; a.yaxis.labelpad = 0.8
    return a


wd, gap, y0, h = 1.27, 0.18, 1.32, 1.92
X = [0.08 + k * (wd + gap) for k in range(5)]
names = ['State map', 'Source map', 'Operator layer', 'Equilibrium layer', 'Off-node residual']
subs = [r'$x_j=x(q_j;\theta_x)$', r'$t_{ik}=x(q_i\pm\delta_i(\sigma_k))$', r'$\sum_kg_{ik}K(x_i,t_{ik})L_j(q_{ik})$', r'$F(w;\theta)=0$ by Newton', r'$r=F_{\rm fine}(w;\theta)$']
for k in range(5):
    box(X[k], y0, wd, h, names[k], subs[k], fc=TRAINED if k < 2 else SOLVED)
    if k: arrow((X[k] - gap, y0 + h / 2), (X[k], y0 + h / 2))

ix, iy, iw, ih = 0.27, 0.62, 0.92, 1.0
a = inset(X[0] + ix, y0 + iy, iw, ih, xlim=(0, 1), ylim=(-0.03, 1), xlabel='$q$', ylabel='$y$'); q = np.linspace(0, 1, 200)
a.plot(q, net.map.x(torch.tensor(q, dtype=DT), net.theta)[0].detach().numpy(), 'r-', lw=0.9)
qn = gauss(N)[0].numpy(); a.plot(qn, x, 'o', ms=2.2, color=COL[0], mew=0); a.hlines(x, 0, 0.07, color=COL[0], lw=0.5); a.set_xticks([0, 1]); a.set_yticks([0, 1])
a = inset(X[1] + 0.12, y0 + iy, 1.05, ih, xlim=(-0.03, 1.03), ylim=(-0.6, 3.1), xlabel='$t$', yticks=[]); a.set_xticks([0, 1])
s = gauss(9)[0]
for row, i in enumerate((5, 14, 19)):
    dlt = []
    for up in (False, True):
        qi = op.q[i]; ell = (1 - qi) if up else qi; hh = lam / op.dn[i]
        d = (hh * torch.sinh(torch.asinh(ell / hh) * s)).detach(); dlt.append(qi + d if up else qi - d)
    t = net.map.x(torch.cat(dlt).clamp(0, 1), net.theta)[0].detach().numpy()
    a.hlines(row, 0, 1, color='0.75', lw=0.5); a.plot(t, 0 * t + row, '|', ms=6, color='r', mew=0.6); a.plot(x[i], row, 'o', ms=3.2, color=COL[0], mew=0)
    a.text(0.5, row + 0.34, f'target $x_{{{i + 1}}}$', fontsize=6, ha='center')
a = inset(X[2] + 0.19, y0 + iy, 0.94, ih, xlabel='$j$', ylabel='$i$'); a.imshow(np.abs(W) ** 0.5, cmap=PARULA, aspect='auto', interpolation='nearest'); a.set_xticks([]); a.set_yticks([])
a = inset(X[3] + ix, y0 + iy, iw, ih, xlim=(-0.03, 1), xlabel='$y$', ylabel='$w$'); a.plot(x, w, 'r-', lw=0.9); a.plot(x, w, 'o', ms=2.2, color=COL[0], mew=0); a.set_xticks([0, 1]); a.set_yticks([0, 2, 4] if w.max() > 4 else [0, 1, 2, 3])
a = inset(X[4] + 0.33, y0 + iy, 0.88, ih, xlim=(-0.02, 1), xlabel='$y$', yscale='log', ylim=(1e-13, 3e0)); xr, r0 = res(raw); a.plot(xr, r0, '-.', color=COL[1], lw=0.8)
xt, rt = res(net); a.plot(xt, rt, '-.', color=COL[0], lw=0.8); a.set_xticks([0, 1]); a.set_yticks([1e0, 1e-6, 1e-12]); a.minorticks_off()
a.text(0.96, 0.82, 'identity map', transform=a.transAxes, fontsize=6, ha='right', color=COL[1]); a.text(0.96, 0.04, 'trained map', transform=a.transAxes, fontsize=6, ha='right', color=COL[0])

# top row: conditioning network
box(X[0], 3.72, wd, 0.5, 'Parameters', r'$\lambda,\ \mu,\ c,\ \ldots$')
box(X[1], 3.72, 2 * wd + gap, 0.5, 'Conditioning network (optional)', r'physical parameters $\rightarrow(\theta_x,\theta_s)$, no training per solve', ls='--', fc=TRAINED)
box(X[3], 3.72, 2 * wd + gap, 0.5, 'Output', r'state $w$, solution $u$, numbers $z$, estimate $\|J^{-1}\|\,\|r\|$', fc=RESULT)
arrow((X[0] + wd, 3.97), (X[1], 3.97)); arrow((X[1] + 0.35, 3.72), (X[0] + 0.95, y0 + h)); arrow((X[1] + 0.75, 3.72), (X[1] + 0.75, y0 + h))
bg.text(X[1] - 0.12, 3.55, r'$\theta_x$', fontsize=8, ha='right'); bg.text(X[1] + 0.82, 3.42, r'$\theta_s$', fontsize=8)
arrow((X[4] + 0.635, y0 + h), (X[4] + 0.635, 3.72)); bg.text(X[4] + 0.58, 3.47, 'below tolerance', fontsize=7, ha='right')


# bottom: training signals
def back(xa, xb, y, text):
    bg.plot([xa, xa, xb], [y0, y, y], color='r', lw=0.8, ls='--', zorder=2); arrow((xb, y), (xb, y0), color='r')
    c = xa - xb > 3; bg.text((xa + xb) / 2 if c else xb - 0.12, y, text, fontsize=7.4, ha='center' if c else 'left', va='center', bbox=dict(fc='white', ec='none', pad=1.5), zorder=4)


back(X[4] + 0.85, X[0] + 0.4, 0.55, r'implicit differentiation of $\log\|r\|$ trains the state map; growth adds a neuron or raises $N$')
back(X[2] + 1.0, X[1] + 0.3, 0.93, 'operator consistency trains the source map')
save(fig, 'fig1_architecture')
