'''
fig_power_law_equalization.py - power law of adaptation under first-order equalization.

a  log10 response-magnitude ratio vs log10 stimulus-probability ratio for the manuscript's three
   von Mises environments (pairs A/B, A/C, B/C; probes at the 13 neuron preferences), small stimulus
   (M = 1), rate floor(y) equalized (a = b = 1), theta = 0.3 m0. Dotted: no-intercept fit within
   |log10 p ratio| <= 1; solid: full range.
b  Same points for the preferred neuron's rate, plotted against the tuning-weighted probability
   p~ instead of p: they fall exactly on slope -1 (grey: the same responses against raw p).
c  Labeled-line limit (each stimulus drives only its own neuron): slope -1 exactly until the gain
   clamp g >= 0 pins the neuron (open markers).
d  Fitted exponent (|log10 p ratio| <= 1) vs target theta / m0 for M = 0, 1, 6 (colours as in e); solid a = b = 1,
   dashed a = b = 2; thin lines: weak-bias linear-response theory.
e  R^2 of the fits (dotted within |x| <= 1, solid full range), a = b = 1; dots mark the first theta
   at which a gain is pinned at 0.
f  Fitted exponent vs drive tuning width (M = 1, theta = 0.3 m0); thin lines: weak-bias theory;
   vertical line: the model's width 0.75 rad.

Input:  results/power_law_equalization/power_law_equalization.npz
Output: results/power_law_equalization/figures/fig_power_law_equalization.{pdf,png}
Run from ORGaNICs_Whitening/:  python figures/fig_power_law_equalization.py
'''

import os
import numpy as np
import matplotlib.pyplot as plt
from _style import REPO_ROOT, DOUBLE_COL, MM, COLORS, panel_letters, save

RESULTS = os.path.join(REPO_ROOT, 'results', 'power_law_equalization')
PAIRS = [('A', 'B', 'o'), ('A', 'C', 's'), ('B', 'C', '^')]
N_PER_PAIR = 13
M_COLORS = {0: COLORS['norm_off'], 1: COLORS['small_stimulus'], 6: COLORS['large_stimulus']}
M_LABELS = {0: 'No stimulus normalization (M = 0)', 1: 'Small stimulus (M = 1)', 6: 'Large stimulus (M = 6)'}
FIT_RANGE = 1.0


def fit(x, y):
    beta = np.sum(x * y) / np.sum(x ** 2)
    return beta, 1 - np.sum((y - beta * x) ** 2) / np.sum((y - y.mean()) ** 2)


def pair_scatter(ax, x, y, filled=None, **kw):
    for i, (X, Y, marker) in enumerate(PAIRS):
        sl = slice(i * N_PER_PAIR, (i + 1) * N_PER_PAIR)
        color = COLORS[f'pair_{X}{Y}']
        f = np.ones(N_PER_PAIR, bool) if filled is None else filled[sl]
        ax.scatter(x[sl][f], y[sl][f], marker=marker, s=9, color=color, edgecolors='white', linewidths=0.3,
                   zorder=3, label=f'{X} / {Y}', **kw)
        if (~f).any():
            ax.scatter(x[sl][~f], y[sl][~f], marker=marker, s=9, facecolors='white', edgecolors=color,
                       linewidths=0.6, zorder=3)


def zero_lines(ax):
    ax.axhline(0, color=COLORS['reference'], lw=0.4, zorder=0)
    ax.axvline(0, color=COLORS['reference'], lw=0.4, zorder=0)


def draw(d):
    fig, axes = plt.subplots(2, 3, figsize=(DOUBLE_COL, 108 * MM), constrained_layout=True)
    (ax_a, ax_b, ax_c), (ax_d, ax_e, ax_f) = axes

    # a: power-law scatter, M = 1, a = b = 1
    x, y = d['scatter_M1_a1_b1_x'], d['scatter_M1_a1_b1_y']
    zero_lines(ax_a)
    pair_scatter(ax_a, x, y)
    b_all, r2_all = fit(x, y)
    inr = np.abs(x) <= FIT_RANGE
    b_in, r2_in = fit(x[inr], y[inr])
    xs = np.array([x.min(), x.max()])
    ax_a.plot(xs, b_all * xs, color='black', lw=0.8, label=f'All: β = {b_all:.2f}, $R^2$ = {r2_all:.2f}')
    xi = np.clip(xs, -FIT_RANGE, FIT_RANGE)
    ax_a.plot(xi, b_in * xi, color='black', lw=1.0, ls=(0, (1, 1.2)),
              label=f'|x| ≤ 1: β = {b_in:.2f}, $R^2$ = {r2_in:.2f}')
    ax_a.set_xlabel(r'$\log_{10}[p_X(\theta)/p_Y(\theta)]$')
    ax_a.set_ylabel(r'$\log_{10}[R_X(\theta)/R_Y(\theta)]$')
    ax_a.legend(loc='lower left', ncol=1, fontsize=5)

    # b: collapse onto slope -1 against the tuning-weighted probability
    xt, yt, xr = d['collapse_M1_a1_b1_x'], d['collapse_M1_a1_b1_y'], d['collapse_M1_a1_b1_xraw']
    zero_lines(ax_b)
    ax_b.scatter(xr, yt, s=5, color=COLORS['reference'], alpha=0.5, lw=0, zorder=2, label='Vs raw $p$')
    pair_scatter(ax_b, xt, yt)
    lim = np.array([min(xt.min(), xr.min()), max(xt.max(), xr.max())])
    ax_b.plot(lim, -lim, color='black', lw=0.8, zorder=1, label='Slope −1')
    ax_b.set_xlabel(r'$\log_{10}[\tilde p_X/\tilde p_Y]$ (tuning-weighted)')
    ax_b.set_ylabel(r'$\log_{10}[r_{n,X}/r_{n,Y}]$ at $\theta=\phi_n$')
    handles, labels = ax_b.get_legend_handles_labels()
    ax_b.legend([handles[0], handles[-1]], [labels[0], labels[-1]], loc='upper right', fontsize=5)

    # c: labeled-line limit
    xl, yl = d['ll_x'], d['ll_y']
    exact = np.abs(yl + xl) < 1e-9
    zero_lines(ax_c)
    pair_scatter(ax_c, xl, yl, filled=exact)
    xs = np.array([xl.min(), xl.max()])
    ax_c.plot(xs, -xs, color='black', lw=0.8, zorder=1, label='Slope −1')
    ax_c.set_xlabel(r'$\log_{10}[p_X/p_Y]$')
    ax_c.set_ylabel(r'$\log_{10}[R_X/R_Y]$')
    ax_c.text(0.97, 0.97, 'Labeled line\nOpen: a gain pinned at 0', transform=ax_c.transAxes,
              ha='right', va='top', fontsize=5)

    # d: beta vs theta / m0
    for M in (0, 1, 6):
        for a, ls in ((1, '-'), (2, (0, (3, 1.5)))):
            s = d[f'sweep_M{M}_a{a}_b{a}']
            ax_d.plot(s[:, 0], s[:, 2], color=M_COLORS[M], ls=ls, lw=1.0)
            ax_d.plot(s[:, 0], s[:, 8], color=M_COLORS[M], ls=ls, lw=0.4, alpha=0.8)
    ax_d.plot([], [], color='black', lw=1.0, label=r'$a=b=1$ (rate $\lfloor y\rfloor$)')
    ax_d.plot([], [], color='black', lw=1.0, ls=(0, (3, 1.5)), label=r'$a=b=2$ (rate $\lfloor y\rfloor^2$)')
    ax_d.plot([], [], color='black', lw=0.4, label='Weak-bias theory')
    ax_d.set_xlim(0, 1)
    ax_d.set_ylim(top=0)
    ax_d.set_xlabel(r'Target rate $\theta/m_0$')
    ax_d.set_ylabel(r'Exponent $\beta$ ($|x|\leq 1$)')
    ax_d.legend(loc='upper left', fontsize=5)

    # e: R^2 vs theta / m0 (a = b = 1)
    for M in (0, 1, 6):
        s = d[f'sweep_M{M}_a1_b1']
        ax_e.plot(s[:, 0], s[:, 5], color=M_COLORS[M], lw=1.0)
        ax_e.plot(s[:, 0], s[:, 3], color=M_COLORS[M], lw=1.0, ls=(0, (1, 1.2)))
        pinned = np.flatnonzero(s[:, 6] > 0)
        if pinned.size:
            k = pinned[0]
            ax_e.plot(s[k, 0], s[k, 5], 'o', ms=3, color=M_COLORS[M], mec='white', mew=0.5, zorder=4)
    for M in (0, 1, 6):
        ax_e.plot([], [], color=M_COLORS[M], lw=1.0, label=M_LABELS[M])
    ax_e.plot([], [], color='black', lw=1.0, label=r'Full range')
    ax_e.plot([], [], color='black', lw=1.0, ls=(0, (1, 1.2)), label=r'$|x|\leq 1$')
    ax_e.plot([], [], 'o', ms=3, color='black', mec='white', label='First pinned gain')
    ax_e.set_xlim(0, 1)
    ax_e.set_xlabel(r'Target rate $\theta/m_0$')
    ax_e.set_ylabel(r'Power-law fit $R^2$')
    ax_e.set_ylim(0, 1)
    ax_e.legend(loc='lower left', fontsize=5)

    # f: beta vs tuning width
    wt = d['width_table']
    for a, ls in ((1, '-'), (2, (0, (3, 1.5)))):
        r = wt[wt[:, 1] == a]
        ax_f.plot(r[:, 0], r[:, 2], color=M_COLORS[1], ls=ls, lw=1.0, marker='o', ms=2,
                  label=f'$a=b={a}$, environments A/B/C')
        ax_f.plot(r[:, 0], r[:, 8], color=M_COLORS[1], ls=ls, lw=0.4)
    ax_f.plot([], [], color=M_COLORS[1], lw=0.4, label='Weak-bias theory')
    ax_f.axvline(0.75, color=COLORS['reference'], lw=0.5, ls=(0, (2, 2)))
    ax_f.axhline(-1, color=COLORS['reference'], lw=0.4)
    ax_f.set_xlabel('Drive tuning width $w$ (rad)')
    ax_f.set_ylabel(r'Exponent $\beta$ ($|x|\leq 1$)')
    ax_f.set_ylim(-1.05, 0)
    ax_f.legend(loc='lower right', bbox_to_anchor=(1.0, 0.07), fontsize=5)

    panel_letters(axes.ravel(), x=-0.22)
    return fig


if __name__ == '__main__':
    d = np.load(os.path.join(RESULTS, 'power_law_equalization.npz'))
    paths = save(draw(d), os.path.join(RESULTS, 'figures'), 'fig_power_law_equalization')
    print('\n'.join(paths))
