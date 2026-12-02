'''
fig_power_law_breakdown.py - Figure 2 of the power-law-breakdown section: an exact power law in the
effective drive, A = C p^beta, after normalization (closed form, docs/power_law_normalization.md).
The test stimulus is large (covers all 6 receptive fields); "% adapted" is the fraction of the
principal neurons in the normalization pool that saw the adaptor.

Row 1 (adaptor size, contrast 80%):
  a  sketch: high-contrast gratings of increasing size; colour key
  b  response relative to the most common stimulus, R(p)/R(p_max): no normalization (black) and after
     normalization with 20-100% of the pool adapted (RdYlBu_r)
  c  power-law test for the six environments at 20, 60 and 100% adapted, against the original power
     law (black line)
  d  exponent after / before normalization (circles, solid) and R^2 of the fit (squares, dashed), over
     all points, vs the fraction of the pool adapted
Row 2 (contrast, 100% adapted; adaptation and test at the same contrast):
  e  sketch: large gratings of increasing contrast; colour key
  f-h  as b-d for contrasts 5-80% (shades of red; 80% is the 100%-adapted red of row 1)

Input:  results/power_law/breakdown.npz (analysis/power_law.py)
Output: results/power_law/figures/fig_power_law_breakdown.{pdf,png}
Run from ORGaNICs_Whitening/:  python figures/fig_power_law_breakdown.py [results dir]
'''

import os
import sys

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter, MaxNLocator, FuncFormatter
from _style import REPO_ROOT, DOUBLE_COL, MM, COLORS, panel_letters, save
from fig_power_law_circuit import check_ticks, MAX_TICKS, LETTER_SIZE, LEGEND_SIZE, FIG_HEIGHT, FONT_RC

CMAP = plt.colormaps['RdYlBu_r']
REDS = LinearSegmentedColormap.from_list('reds_to_rdylbu_end', ['#FCC5B0', CMAP(1.0)])   # ends at row 1's 100% red
OUTLINE = [pe.Stroke(linewidth=1.8, foreground='0.35'), pe.Normal()]   # keeps pale colours visible
FIG2_HEIGHT = 2 * FIG_HEIGHT + 4 * MM


def size_colors(n):
    return [CMAP(i / (n - 1)) for i in range(n)]


def contrast_colors(n):
    return [REDS(i / (n - 1)) for i in range(n)]


def draw_row(ax_a, ax_b, ax_c, p, no_norm, curves, x, y, beta, labels, colors, scatter_idx, summary,
             c_xlabel, c_xlim, c_xticks, c_log=False, legend_ax=None):
    '''The three data panels of one row. curves / y / summary rows are one per condition (colours in
    order); scatter_idx picks the conditions shown in the scatter panel; summary columns are
    (panel-c x value, beta_after / beta_before, R^2). Returns the panel-a legend handles and labels.'''
    # a: R(p) / R(p_max)
    ax_a.loglog(p, no_norm, color='black', lw=1.0, label='No normalization')
    for curve, color, label in zip(curves, colors, labels):
        ax_a.loglog(p, curve, color=color, lw=1.1, path_effects=OUTLINE, label=label)
    ax_a.yaxis.set_major_locator(FixedLocator([1, 2, 4, 8]))
    ax_a.yaxis.set_minor_locator(NullLocator())
    ax_a.yaxis.set_major_formatter(ScalarFormatter())
    ax_a.set_xlabel('Stimulus probability\ndensity $p$ (rad$^{-1}$)')
    ax_a.set_ylabel(r'$R(p)\,/\,R(p_\max)$')
    if legend_ax is not None:
        legend_ax.legend(*ax_a.get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(0.5, 0.58),
                         fontsize=LEGEND_SIZE, frameon=False)

    # b: power-law test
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

    # c: how much of the power law survives
    ax_c.plot(summary[:, 0], summary[:, 1], color='black', lw=1.0, zorder=2, label=r'$\beta_\mathrm{after}/\beta_\mathrm{before}$')
    ax_c.plot(summary[:, 0], summary[:, 2], color='black', lw=1.0, ls=(0, (3, 1.5)), zorder=2, label='$R^2$')
    for (xc, br, r2), color in zip(summary, colors):
        ax_c.plot(xc, br, 'o', ms=5, color=color, mec='0.3', mew=0.4, zorder=3)
        ax_c.plot(xc, r2, 's', ms=4.5, color=color, mec='0.3', mew=0.4, zorder=3)
    if c_log:
        ax_c.set_xscale('log')
        ax_c.xaxis.set_minor_locator(NullLocator())
        ax_c.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{100 * v:g}'))
    ax_c.set_xlim(*c_xlim)
    ax_c.set_ylim(0, 1.05)
    ax_c.set_xticks(c_xticks)
    ax_c.set_yticks([0, 0.5, 1])
    ax_c.set_xlabel(c_xlabel)
    ax_c.set_ylabel('Power law preserved')
    ax_c.legend(loc='lower left', fontsize=LEGEND_SIZE + 2, handlelength=2.2)
    return ax_a.get_legend_handles_labels()


def grating(ax, cx, cy, radius, contrast, period=0.16, theta=np.pi / 4, n=301):
    '''Circular sinusoidal grating centred at (cx, cy) in data units (same spatial frequency for all sizes).'''
    u = np.linspace(-radius, radius, n)
    X, Y = np.meshgrid(u, u)
    lum = 0.5 + 0.5 * contrast * np.sin(2 * np.pi * (X * np.cos(theta) + Y * np.sin(theta)) / period)
    rgba = np.dstack([lum, lum, lum, (X ** 2 + Y ** 2 <= radius ** 2).astype(float)])
    ax.imshow(rgba, extent=(cx - radius, cx + radius, cy - radius, cy + radius), origin='lower', interpolation='bilinear',
              zorder=2)
    ax.add_patch(plt.Circle((cx, cy), radius, fill=False, lw=0.4, color='0.4', zorder=3))


def sketch(ax, radii, contrasts, centres, labels=None, ellipsis_x=None):
    '''Three gratings in a row at the top of ax (left to right), the colour key below them (draw_row);
    optional ellipsis after the gratings and labels under them.'''
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 4)
    ax.set_aspect('equal')
    ax.axis('off')
    for cx, r, c in zip(centres, radii, contrasts):
        grating(ax, cx, 3.3, r, c)
    if ellipsis_x is not None:
        ax.text(ellipsis_x, 3.3, '…', ha='center', va='center', fontsize=LETTER_SIZE + 2)
    if labels:
        for cx, label in zip(centres, labels):
            ax.text(cx, 2.6, label, ha='center', va='top', fontsize=LEGEND_SIZE + 1)


def draw(d):
    shares = d['size__shares']
    contrasts = d['contrast__contrasts']
    fig, axes = plt.subplots(2, 4, figsize=(DOUBLE_COL, FIG2_HEIGHT), constrained_layout=True,
                             gridspec_kw=dict(width_ratios=[0.95, 1, 1, 1]))
    (s1, a1, b1, c1), (s2, a2, b2, c2) = axes

    # Row 1: adaptor size at high contrast
    sketch(s1, radii=(0.3, 0.45, 0.62), contrasts=(0.8, 0.8, 0.8), centres=(0.45, 1.45, 2.85), ellipsis_x=3.78)
    colors1 = size_colors(len(shares))
    idx1 = [int(np.argmin(np.abs(shares - s))) for s in d['scatter_shares']]
    summary1 = np.column_stack([shares, d['size__summary'][:, 1:]])
    draw_row(a1, b1, c1, d['size__p'], d['size__no_norm'], d['size__curves'], d['size__x'], d['size__y'],
             float(d['size__beta']), [f'{s:.0%} adapted' for s in shares], colors1, idx1, summary1,
             'Fraction of pool\nneurons adapted', (0, 1.05), [0, 0.5, 1], legend_ax=s1)

    # Row 2: contrast, largest adaptor
    sketch(s2, radii=(0.6, 0.6, 0.6), contrasts=tuple(d['scatter_contrasts']), centres=(0.65, 2.0, 3.35),
           labels=[f'{100 * c:g}%' for c in d['scatter_contrasts']])
    colors2 = contrast_colors(len(contrasts))
    idx2 = [int(np.argmin(np.abs(contrasts - c))) for c in d['scatter_contrasts']]
    draw_row(a2, b2, c2, d['contrast__p'], d['contrast__no_norm'], d['contrast__curves'], d['contrast__x'],
             d['contrast__y'], float(d['contrast__beta']), [f'c = {100 * c:g}%' for c in contrasts], colors2, idx2,
             d['contrast__summary'], 'Contrast (%)', (0.04, 1.0), list(contrasts), c_log=True, legend_ax=s2)

    assert np.allclose(to_rgba(colors2[-1]), to_rgba(colors1[-1]))   # c = 80% is row 1's 100%-adapted red
    panel_letters([s1, s2], letters='ae', x=0.0, fontsize=LETTER_SIZE)
    panel_letters([a1, b1, c1, a2, b2, c2], letters='bcdfgh', x=-0.3, fontsize=LETTER_SIZE)
    fig.get_layout_engine().set(rect=(0.01, 0, 0.99, 1))
    check_ticks(fig)
    return fig


def draw_breakdown(p, no_norm, curves, x, y, beta, labels, scatter_idx, summary, c_xlabel, c_xlim, c_xticks,
                   suptitle=None, height=FIG_HEIGHT):
    '''One-row version (panels a-c, legend below the panels), used by fig_power_law_breakdown_variants.py.'''
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(DOUBLE_COL, height), constrained_layout=True)
    handles, labs = draw_row(ax_a, ax_b, ax_c, p, no_norm, curves, x, y, beta, labels, size_colors(len(curves)),
                             scatter_idx, summary, c_xlabel, c_xlim, c_xticks)
    fig.legend(handles, labs, loc='outside lower center', ncol=3, fontsize=LEGEND_SIZE + 1)
    if suptitle:
        fig.suptitle(suptitle, fontsize=LETTER_SIZE)
    panel_letters([ax_a, ax_b, ax_c], x=-0.24, fontsize=LETTER_SIZE)
    fig.get_layout_engine().set(rect=(0.02, 0, 0.98, 1))
    check_ticks(fig)
    return fig


def main(results_dir=os.path.join(REPO_ROOT, 'results', 'power_law')):
    d = np.load(os.path.join(results_dir, 'breakdown.npz'))
    with plt.rc_context(FONT_RC):
        fig = draw(d)
    return save(fig, os.path.join(results_dir, 'figures'), 'fig_power_law_breakdown')


if __name__ == '__main__':
    print('\n'.join(main(*sys.argv[1:2])))
