'''
fig_power_law_breakdown.py - Figure 2 of the power-law-breakdown section: an exact power law in the
firing rates, after normalization (closed form, docs/power_law_normalization.md). Adaptation scales
the drive (membrane potential) to A = C p^(B/2), so the rates floor(y)^2 follow p^B before
normalization; R is the magnitude ||floor(y)^2|| of the cRF steady-state rates in every panel.
The test stimulus is large (covers all 6 receptive fields); "% adapted" is the fraction of the
principal neurons in the normalization pool that saw the adaptor.

Row 1 (adaptor size, contrast 80%):
  a  sketch: high-contrast gratings of increasing size (20, 60, 100% adapted, outlined in their colours);
     colour key
  b  response relative to the most common stimulus, R(p)/R(p_max): no normalization (black) and after
     normalization with 20-100% of the pool adapted (RdYlBu_r)
  c  power-law test for the six environments at 20, 60 and 100% adapted, against the original power
     law (black line)
  d  exponent B after / before normalization (circles, solid) and R^2 of the fit (squares, dashed), over
     all points, vs the fraction of the pool adapted
Row 2 (contrast, 100% adapted; adaptation and test at the same contrast):
  e  sketch: large gratings of increasing contrast (5, 20, 80%, outlined in their colours); colour key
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
SKETCH_LEGEND_SIZE = 9   # colour keys under the sketches (a, e)
SKETCH_SPAN = 3.4        # horizontal extent of the sketch diagonal (panel width 4): narrower = steeper
SKETCH_GAP = 0.2         # minimum gap between neighbouring gratings (data units)


def size_colors(n):
    return [CMAP(i / (n - 1)) for i in range(n)]


def contrast_colors(n):
    return [REDS(i / (n - 1)) for i in range(n)]


def draw_row(ax_a, ax_b, ax_c, p, no_norm, curves, x, y, beta, labels, colors, scatter_idx, summary,
             c_xlabel, c_xlim, c_xticks, c_log=False):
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
    ax_a.set_xlabel('Stimulus probability $p$')
    ax_a.set_ylabel('Adapted, normalized\nresponse')

    # b: power-law test
    ax_b.axhline(0, color=COLORS['reference'], lw=0.4, zorder=0)
    ax_b.axvline(0, color=COLORS['reference'], lw=0.4, zorder=0)
    xs = np.array([x.min(), x.max()])
    ax_b.plot(xs, beta * xs, color='black', lw=1.0, zorder=2)
    for i in scatter_idx:
        ax_b.scatter(x, y[i], s=5, color=colors[i], edgecolors='0.3', linewidths=0.2, zorder=3)
    ax_b.xaxis.set_major_locator(MaxNLocator(nbins=MAX_TICKS - 1, integer=True, symmetric=True))
    ax_b.yaxis.set_major_locator(MaxNLocator(nbins=MAX_TICKS - 1, steps=[1, 2, 2.5, 5, 10]))
    ax_b.set_xlabel('Probability ratio\n$\\log_{10}(p_X/p_Y)$')
    ax_b.set_ylabel('Response ratio\n$\\log_{10}(R_X/R_Y)$')

    # c: how much of the power law survives
    ax_c.plot(summary[:, 0], summary[:, 1], color='black', lw=1.0, zorder=2, label=r'$B_\mathrm{after}/B_\mathrm{before}$')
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


def grating(ax, cx, cy, radius, contrast, outline, period=0.32, theta=np.pi / 4, n=301):
    '''Circular sinusoidal grating centred at (cx, cy) in data units (same spatial frequency for all
    sizes), outlined in the colour of the condition it stands for.'''
    u = np.linspace(-radius, radius, n)
    X, Y = np.meshgrid(u, u)
    lum = 0.5 + 0.5 * contrast * np.sin(2 * np.pi * (X * np.cos(theta) + Y * np.sin(theta)) / period)
    rgba = np.dstack([lum, lum, lum, (X ** 2 + Y ** 2 <= radius ** 2).astype(float)])
    ax.imshow(rgba, extent=(cx - radius, cx + radius, cy - radius, cy + radius), origin='lower', interpolation='bilinear',
              zorder=2)
    ax.add_patch(plt.Circle((cx, cy), radius, fill=False, lw=1.6, color=outline, zorder=3,
                            path_effects=[pe.Stroke(linewidth=2.3, foreground='0.35'), pe.Normal()]))   # dark edge, as the curves


def sketch_region(ax, handles, labels, margin=0.05, legend_gap=0.12):
    '''Colour key at the bottom of ax; returns the (y_lo, y_hi) band above it for the gratings. Called
    after the layout is fixed, so one data unit has the same length in x and y (equal in all panels
    of the same width).'''
    box = ax.get_window_extent()
    top = 4.0 * box.height / box.width
    ax.set_xlim(0, 4)
    ax.set_ylim(0, top)
    legend = ax.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 0.0), fontsize=SKETCH_LEGEND_SIZE,
                       frameon=False)
    ax.figure.canvas.draw()
    legend_top = ax.transData.inverted().transform((0, legend.get_window_extent().y1))[1]
    return legend_top + legend_gap, top - margin


def diagonal(radii, band, span=SKETCH_SPAN, gap=SKETCH_GAP):
    '''Centres of three circles on a diagonal (top left to bottom right) within the band (y_lo, y_hi)
    and a horizontal span of width span centred in the panel; returns (fits, centres).'''
    y_lo, y_hi = band
    x_lo = (4 - span) / 2
    r = np.asarray(radii, float)
    c1 = np.array([x_lo + r[0], y_hi - r[0]])
    c3 = np.array([4 - x_lo - r[2], y_lo + r[2]])
    c2 = c1 + (c3 - c1) * (r[0] + r[1] + gap) / (r[0] + 2 * r[1] + r[2] + 2 * gap)
    fits = (np.linalg.norm(c2 - c1) >= r[0] + r[1] + gap and np.linalg.norm(c3 - c2) >= r[1] + r[2] + gap
            and c1[1] - r[0] >= y_lo and c3[1] + r[2] <= y_hi and c1[0] <= c3[0])
    return fits, (c1, c2, c3)


def largest_scale(shape, band):
    '''Largest factor s for which circles of radii s * shape fit on the diagonal (bisection).'''
    lo, hi = 0.01, 4.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if diagonal(mid * np.asarray(shape), band)[0] else (lo, mid)
    return lo


def draw_gratings(ax, radii, centres, contrasts, outlines):
    for (cx, cy), r, c, color in zip(centres, radii, contrasts, outlines):
        grating(ax, cx, cy, r, c, color)


def draw(d):
    shares = d['size__shares']
    contrasts = d['contrast__contrasts']
    fig, axes = plt.subplots(2, 4, figsize=(DOUBLE_COL, FIG2_HEIGHT), constrained_layout=True,
                             gridspec_kw=dict(width_ratios=[0.95, 1, 1, 1]))
    (s1, a1, b1, c1), (s2, a2, b2, c2) = axes
    for ax in (s1, s2):
        ax.axis('off')

    # Row 1: adaptor size at high contrast
    colors1 = size_colors(len(shares))
    idx1 = [int(np.argmin(np.abs(shares - s))) for s in d['scatter_shares']]
    summary1 = np.column_stack([shares, d['size__summary'][:, 1:]])
    key1 = draw_row(a1, b1, c1, d['size__p'], d['size__no_norm'], d['size__curves'], d['size__x'], d['size__y'],
                    float(d['size__beta']), [f'{s:.0%} adapted' for s in shares], colors1, idx1, summary1,
                    'Fraction of pool\nneurons adapted', (0, 1.05), [0, 0.5, 1])

    # Row 2: contrast, largest adaptor
    colors2 = contrast_colors(len(contrasts))
    idx2 = [int(np.argmin(np.abs(contrasts - c))) for c in d['scatter_contrasts']]
    key2 = draw_row(a2, b2, c2, d['contrast__p'], d['contrast__no_norm'], d['contrast__curves'], d['contrast__x'],
                    d['contrast__y'], float(d['contrast__beta']), [f'c = {100 * c:g}%' for c in contrasts], colors2, idx2,
                    d['contrast__summary'], 'Contrast (%)', (0.04, 1.0), list(contrasts), c_log=True)
    assert np.allclose(to_rgba(colors2[-1]), to_rgba(colors1[-1]))   # c = 80% is row 1's 100%-adapted red

    # Letters as axes titles: every panel of a row has the same top edge, so they share one height
    panel_letters([s1, s2], letters='ae', x=0.0, fontsize=LETTER_SIZE)
    panel_letters([a1, b1, c1, a2, b2, c2], letters='bcdfgh', x=-0.3, fontsize=LETTER_SIZE)
    fig.get_layout_engine().set(rect=(0.01, 0, 0.99, 1))
    fig.canvas.draw()
    fig.set_layout_engine('none')   # freeze the layout so the sketches can be drawn to scale

    # Sketches: the three conditions of each row's scatter panel, outlined in their colours. One common
    # scale, so the row-2 gratings (all large) have the radius of the largest row-1 grating.
    band1 = sketch_region(s1, *key1)
    band2 = sketch_region(s2, *key2)
    shape1, shape2 = np.array([0.3, 0.45, 0.62]) / 0.62, np.ones(3)
    scale = min(largest_scale(shape1, band1), largest_scale(shape2, band2))
    # Row 1: small and large gratings at the row-2 centres (shifted by any difference between the two
    # bands); the medium one on the line between them with equal edge-to-edge gaps on either side
    centres2 = np.array(diagonal(scale * shape2, band2)[1])
    centres1 = centres2 + np.array([0.0, band1[1] - band2[1]])
    r1 = scale * shape1
    span = centres1[2] - centres1[0]
    dist = np.linalg.norm(span)
    centres1[1] = centres1[0] + span * (dist + r1[0] - r1[2]) / (2 * dist)
    draw_gratings(s1, scale * shape1, centres1, (0.8, 0.8, 0.8), [colors1[i] for i in idx1])
    draw_gratings(s2, scale * shape2, centres2, tuple(d['scatter_contrasts']), [colors2[i] for i in idx2])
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
