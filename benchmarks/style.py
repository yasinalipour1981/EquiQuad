"""Common look of the figures: closed thin axes with inward ticks, Computer Modern text, two panels of 3.1 x 2.45 in per row.

Output folder: environment variable EQUIQUAD_OUT, otherwise benchmarks/output."""
import json, math, os
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FixedLocator, NullFormatter
RES = Path(__file__).parent / 'results'
FIG = Path(os.environ.get('EQUIQUAD_OUT', Path(__file__).parent / 'output')) / 'figures'
FIG.mkdir(parents=True, exist_ok=True)
PARULA = LinearSegmentedColormap.from_list('parula', ['#352a87', '#0f5cdd', '#1481d6', '#06a4ca', '#2eb7a4', '#87bf77', '#d1bb59', '#fec832', '#f9fb0e'])
mpl.rcParams.update({
    'font.family': 'cmr10', 'mathtext.fontset': 'cm', 'axes.formatter.use_mathtext': True, 'font.size': 10, 'axes.labelsize': 10,
    'legend.fontsize': 7, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'figure.facecolor': 'white', 'axes.facecolor': 'white', 'axes.edgecolor': 'black', 'axes.linewidth': 0.5, 'axes.axisbelow': True,
    'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
    'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4, 'xtick.major.size': 3, 'ytick.major.size': 3, 'xtick.minor.size': 1.6, 'ytick.minor.size': 1.6,
    'axes.grid': True, 'grid.color': '0.87', 'grid.linewidth': 0.5, 'grid.linestyle': '-', 'lines.linewidth': 0.9, 'lines.markersize': 4,
    'lines.markeredgewidth': 0.7, 'legend.fancybox': False, 'legend.edgecolor': '0.15', 'legend.facecolor': 'white', 'legend.framealpha': 1.0,
    'legend.borderpad': 0.4, 'legend.labelspacing': 0.3, 'legend.handlelength': 2.6, 'legend.handletextpad': 0.5, 'legend.columnspacing': 1.0,
    'legend.borderaxespad': 0.6, 'patch.linewidth': 0.5})
EXACT = dict(color='k', ls='--', lw=0.9)                                          # exact solution
EST = dict(color='r', ls='-', lw=0.9)                                             # estimated solution
COL = ['#0072bd', '#7e2f8e', '#77ac30', '#edb120', '#4dbeee']                     # MATLAB line colours; red is kept for the roles below
conv = lambda k, open_=False: dict(color=COL[k], ls='-.', lw=0.9, mec=COL[k], mfc='white' if open_ else COL[k])      # convergence and error curves
OTHER = dict(color='r', ls='none', marker='o', mfc='none', mec='r', ms=4.5, mew=0.8)    # results of other authors
STAR = dict(color='r', ls='none', marker='*', ms=8, mew=0.3)                      # selected parameter
REGION = dict(facecolor='0.87', edgecolor='k', lw=0.5)                            # region in the plane
load = lambda n: json.loads((RES / f'{n}.json').read_text())


def panels(rows=1, **k):
    """rows x 2 axes with tick numbers in DejaVu Sans; panel letters are written by tag()."""
    fig, ax = plt.subplots(rows, 2, figsize=(6.2, 2.45 * rows), constrained_layout=True, **k)
    fig.set_constrained_layout_pads(w_pad=0.03, h_pad=0.03, wspace=0.03, hspace=0.02)
    for a in ax.flat:
        a.tick_params(which='both', labelsize=7.5, labelfontfamily='DejaVu Sans')
    return fig, ax


def tag(a, s, x=0.03, y=0.95, **k):
    a.text(x, y, f'({s})', transform=a.transAxes, ha='left', va='top', fontsize=9, **k)


def decades(a, which, lo, hi, step=1, first=None):
    """Logarithmic axis from 10^lo to 10^hi with a number at every step-th decade and a dotted minor grid."""
    getattr(a, f'set_{which}scale')('log'); getattr(a, f'set_{which}lim')(10.0 ** lo, 10.0 ** hi); ax = getattr(a, f'{which}axis')
    a0, b0 = math.ceil(lo), math.floor(hi)
    ax.set_major_locator(FixedLocator([10.0 ** k for k in range(a0 if first is None else first, b0 + 1, step)]))
    ax.set_minor_locator(FixedLocator([10.0 ** k for k in range(a0, b0 + 1)] if step > 1 else [m * 10.0 ** k for k in range(a0 - 1, b0 + 1) for m in range(2, 10)]))
    ax.set_minor_formatter(NullFormatter()); a.grid(True, which='minor', axis=which, ls=':', lw=0.5, color='0.75')


def numbers(a, which, ticks):
    """Logarithmic axis with plain numbers at the given ticks."""
    getattr(a, f'set_{which}scale')('log'); ax = getattr(a, f'{which}axis'); ax.set_major_locator(FixedLocator(ticks)); ax.set_major_formatter(lambda v, p: f'{v:g}')
    lo, hi = ticks[0], ticks[-1]; ax.set_minor_locator(FixedLocator([m * 10.0 ** k for k in range(-9, 9) for m in range(1, 10) if m * 10.0 ** k not in ticks])); ax.set_minor_formatter(NullFormatter())
    a.grid(True, which='minor', axis=which, ls=':', lw=0.5, color='0.75')


def surface(fig, rect, X, Y, Z, zlim, zticks, lines=31):
    """Mesh with white faces and edges coloured by height."""
    a = fig.add_axes(rect, projection='3d'); h = a.plot_surface(X, Y, np.clip(Z, *zlim), rcount=lines, ccount=lines, cmap=PARULA, vmin=zlim[0], vmax=zlim[1], lw=0.5, edgecolor='k', shade=False)
    e = PARULA(h.norm(h.get_array())); h.set_array(None); h.set_facecolor('white'); h.set_edgecolor(e); a.view_init(elev=30, azim=-127.5); a.set_box_aspect((1, 1, 0.72), zoom=0.92)
    for q in (a.xaxis, a.yaxis, a.zaxis):
        q.pane.set_facecolor('white'); q.pane.set_edgecolor('k'); q.pane.set_linewidth(0.5); q._axinfo['grid'].update(color='0.87', linewidth=0.5); q.line.set_linewidth(0.5)
    a.tick_params(labelsize=7.5, labelfontfamily='DejaVu Sans', pad=-3); a.set_zlim(*zlim); a.set_zticks(zticks)
    return a


def save(fig, name):
    fig.savefig(FIG / f'{name}.pdf')
    fig.savefig(FIG / f'{name}.png', dpi=130)
    plt.close(fig)
