'''
fig_power_law_breakdown.py - Figure 2 of the power-law-breakdown section: an exact power law in the
effective drive, A = C p^beta, after normalization, as a function of the adapted share of the
normalization pool (closed form, docs/power_law_normalization.md).

a  Response relative to the most common stimulus, R(p)/R(p_max), vs stimulus probability density:
   no normalization (black) and after normalization for five adapted shares (RdYlBu_r).
b  Power-law test for the six environments at a low, medium and high adapted share (colours as in a)
   against the original power law (black line).
c  Exponent after / before normalization (circles, solid) and R^2 of the fit (squares, dashed), both
   over all points, at the five adapted shares of a.

Input:  results/power_law/power_law.npz (analysis/power_law.py)
Output: results/power_law/figures/fig_power_law_breakdown.{pdf,png}
Run from ORGaNICs_Whitening/:  python figures/fig_power_law_breakdown.py [results dir]
'''

import os
import sys

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter, MaxNLocator
from _style import REPO_ROOT, DOUBLE_COL, MM, COLORS, panel_letters, save
from fig_power_law_circuit import check_ticks, MAX_TICKS, LETTER_SIZE, LEGEND_SIZE, FIG_HEIGHT, FONT_RC

CMAP = plt.colormaps['RdYlBu_r']
OUTLINE = [pe.Stroke(linewidth=1.8, foreground='0.35'), pe.Normal()]   # keeps the pale middle colour visible


def draw_breakdown(p, no_norm, curves, x, y, beta, labels, scatter_idx, summary, c_xlabel, c_xlim, c_xticks,
                   suptitle=None, legend_below=False, height=FIG_HEIGHT):
    '''The three panels of Figure 2. curves / y / summary rows are one per adaptation condition (coloured
    with CMAP in order); labels name them in panel a; scatter_idx picks the conditions shown in b;
    summary columns are (panel-c x value, beta_after / beta_before, R^2). legend_below moves panel a's
    legend under the panels (for long labels).'''
    colors = [CMAP(i / (len(curves) - 1)) for i in range(len(curves))]
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(DOUBLE_COL, height), constrained_layout=True)

    # a
    ax_a.loglog(p, no_norm, color='black', lw=1.0, label='No normalization')
    for curve, color, label in zip(curves, colors, labels):
        ax_a.loglog(p, curve, color=color, lw=1.1, path_effects=OUTLINE, label=label)
    ax_a.yaxis.set_major_locator(FixedLocator([1, 2, 4, 8]))
    ax_a.yaxis.set_minor_locator(NullLocator())
    ax_a.yaxis.set_major_formatter(ScalarFormatter())
    ax_a.set_xlabel('Stimulus probability\ndensity $p$ (rad$^{-1}$)')
    ax_a.set_ylabel(r'$R(p)\,/\,R(p_\max)$')
    if legend_below:
        fig.legend(*ax_a.get_legend_handles_labels(), loc='outside lower center', ncol=3, fontsize=LEGEND_SIZE + 1)
    else:
        ax_a.legend(loc='upper right', fontsize=LEGEND_SIZE)

    # b
    ax_b.axhline(0, color=COLORS['reference'], lw=0.4, zorder=0)
    ax_b.axvline(0, color=COLORS['reference'], lw=0.4, zorder=0)
    xs = np.array([x.min(), x.max()])
    ax_b.plot(xs, beta * xs, color='black', lw=1.0, zorder=2)
    for i in scatter_idx:
        ax_b.scatter(x, y[i], s=5, color=colors[i], edgecolors='0.3', linewidths=0.2, zorder=3)
    ax_b.xaxis.set_major_locator(MaxNLocator(nbins=MAX_TICKS - 1, integer=True, symmetric=True))
    ax_b.yaxis.set_major_locator(MaxNLocator(nbins=MAX_TICKS - 1, steps=[1, 2, 2.5, 5, 10]))
    ax_b.set_xlabel(r'$\log_{10}[p_X/p_Y]$')
    ax_b.set_ylabel(r'$\log_{10}[R_X/R_Y]$')

    # c
    ax_c.plot(summary[:, 0], summary[:, 1], color='black', lw=1.0, zorder=2, label=r'$\beta_\mathrm{after}/\beta_\mathrm{before}$')
    ax_c.plot(summary[:, 0], summary[:, 2], color='black', lw=1.0, ls=(0, (3, 1.5)), zorder=2, label='$R^2$')
    for (xc, br, r2), color in zip(summary, colors):
        ax_c.plot(xc, br, 'o', ms=5, color=color, mec='0.3', mew=0.4, zorder=3)
        ax_c.plot(xc, r2, 's', ms=4.5, color=color, mec='0.3', mew=0.4, zorder=3)
    ax_c.set_xlim(*c_xlim)
    ax_c.set_ylim(0, 1.05)
    ax_c.set_xticks(c_xticks)
    ax_c.set_yticks([0, 0.5, 1])
    ax_c.set_xlabel(c_xlabel)
    ax_c.set_ylabel('Power law preserved')
    ax_c.legend(loc='lower left', fontsize=LEGEND_SIZE + 2, handlelength=2.2)

    if suptitle:
        fig.suptitle(suptitle, fontsize=LETTER_SIZE)
    panel_letters([ax_a, ax_b, ax_c], x=-0.24, fontsize=LETTER_SIZE)
    fig.get_layout_engine().set(rect=(0.02, 0, 0.98, 1))   # room for panel a's letter left of its y-label
    check_ticks(fig)
    return fig


def draw(d):
    shares = d['nb_shares']
    scatter_idx = [int(np.argmin(np.abs(shares - s))) for s in d['nb_scatter_shares']]
    return draw_breakdown(d['nb_p'], d['nb_no_norm'], d['nb_curves'], d['nb_x'], d['nb_y'], float(d['nb_beta']),
                          [f'{s:.0%} adapted' for s in shares], scatter_idx, d['nb_summary'],
                          'Adapted share of the\nnormalization pool', (0, 1), [0, 0.5, 1])


def main(results_dir=os.path.join(REPO_ROOT, 'results', 'power_law')):
    d = np.load(os.path.join(results_dir, 'power_law.npz'))
    with plt.rc_context(FONT_RC):
        fig = draw(d)
    return save(fig, os.path.join(results_dir, 'figures'), 'fig_power_law_breakdown')


if __name__ == '__main__':
    print('\n'.join(main(*sys.argv[1:2])))
