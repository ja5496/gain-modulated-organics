'''
fig_power_law_circuit.py - Figure 1 of the power-law-breakdown section: the power law produced by
adaptation in the circuit, for six von Mises orientation environments.

a  The six environments: probability of each of the 13 probe orientations (density x pi/13).
b  Covariance homeostasis (the circuit, default noise and targets): log10 ratio of cRF response
   magnitudes ||floor(y)^2|| vs log10 ratio of stimulus probabilities, one point per probe and
   environment pair. Line: no-intercept power-law fit over all points (beta and R^2 are in
   params.json; no legend, they go in the caption).
c  Firing-rate homeostasis (floor(y)^2 equalized), converged state; same layout.

Input:  results/power_law/power_law.npz (analysis/power_law.py)
Output: results/power_law/figures/fig_power_law_circuit.{pdf,png}
Run from ORGaNICs_Whitening/:  python figures/fig_power_law_circuit.py [results dir]
'''

import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from _style import REPO_ROOT, DOUBLE_COL, MM, COLORS, panel_letters, save

MAX_TICKS = 5
LETTER_SIZE = 14
TICK_SIZE = 10         # tick labels (paper style: 6)
LABEL_SIZE = 11        # axis labels (paper style: 7)
LEGEND_SIZE = 7        # legends (paper style: 6)
FIG_HEIGHT = 66 * MM
FONT_RC = {'xtick.labelsize': TICK_SIZE, 'ytick.labelsize': TICK_SIZE, 'axes.labelsize': LABEL_SIZE}


def fit(x, y):
    b = np.sum(x * y) / np.sum(x ** 2)
    return b, 1 - np.sum((y - b * x) ** 2) / np.sum((y - y.mean()) ** 2)


def check_ticks(fig):
    '''Fail if any axis shows more than MAX_TICKS labelled ticks.'''
    fig.canvas.draw()
    for ax in fig.axes:
        if not ax.axison:   # hidden axes (sketch panels) show no ticks
            continue
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            n = sum(1 for t, lab in zip(axis.get_majorticklocs(), axis.get_majorticklabels())
                    if lo - 1e-12 <= t <= hi + 1e-12 and lab.get_text())
            assert n <= MAX_TICKS, (ax.get_title(loc='left'), axis.axis_name, n)


def power_law_panel(ax, x, y, color, xlim, ylim):
    ax.axhline(0, color=COLORS['reference'], lw=0.4, zorder=0)
    ax.axvline(0, color=COLORS['reference'], lw=0.4, zorder=0)
    ax.scatter(x, y, s=5, color=color, edgecolors='0.3', linewidths=0.2, zorder=3)
    b, r2 = fit(x, y)
    xs = np.array([x.min(), x.max()])
    ax.plot(xs, b * xs, color='black', lw=0.8, zorder=4, label=f'β = {b:.2f}, $R^2$ = {r2:.2f}')
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=MAX_TICKS - 1, integer=True, symmetric=True))   # decades
    ax.yaxis.set_major_locator(MaxNLocator(nbins=MAX_TICKS - 1, steps=[1, 2, 2.5, 5, 10]))
    ax.set_xlabel('Probability ratio\n$\\log_{10}(p_X/p_Y)$')
    ax.set_ylabel('Response ratio\n$\\log_{10}(R_X/R_Y)$')


def draw(d):
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(DOUBLE_COL, FIG_HEIGHT), constrained_layout=True)
    n_probes = d['probe_angles'].size
    for e, dens in zip(d['envs'], d['density_fine']):
        ax_a.plot(np.degrees(d['theta_fine']), dens * np.pi / n_probes, color=COLORS[f'env_{e}'], lw=1.0)
    ax_a.set_xlim(0, 180)
    ax_a.set_xticks([0, 90, 180])
    ax_a.set_yticks([0, 0.1, 0.2])
    ax_a.set_xlabel('Stimulus (°)')
    ax_a.set_ylabel('Stimulus probability')

    xs = np.concatenate([d['x_cov'], d['x_rate']])
    ys = np.concatenate([d['y_cov'], d['y_rate']])
    xlim = (-np.ceil(np.abs(xs).max() * 2) / 2, np.ceil(np.abs(xs).max() * 2) / 2)
    ylim = (-1.1 * np.abs(ys).max(), 1.1 * np.abs(ys).max())
    power_law_panel(ax_b, d['x_cov'], d['y_cov'], COLORS['covariance_homeostasis'], xlim, ylim)
    power_law_panel(ax_c, d['x_rate'], d['y_rate'], COLORS['rate_homeostasis'], xlim, ylim)
    panel_letters([ax_a, ax_b, ax_c], x=-0.24, fontsize=LETTER_SIZE)
    check_ticks(fig)
    return fig


def main(results_dir=os.path.join(REPO_ROOT, 'results', 'power_law')):
    d = np.load(os.path.join(results_dir, 'power_law.npz'))
    with plt.rc_context(FONT_RC):
        fig = draw(d)
    return save(fig, os.path.join(results_dir, 'figures'), 'fig_power_law_circuit')


if __name__ == '__main__':
    print('\n'.join(main(*sys.argv[1:2])))
