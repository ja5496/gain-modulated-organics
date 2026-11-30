'''
fig_power_law_circuit.py - Figure 1 of the power-law-breakdown section: the power law produced by
adaptation in the circuit, for six von Mises orientation environments.

a  The six environments: probability of each of the 13 probe orientations (density x pi/13).
b  Covariance homeostasis (the circuit, default noise and targets): log10 ratio of cRF response
   magnitudes ||floor(y)^2|| vs log10 ratio of stimulus probabilities, one point per probe and
   environment pair. Solid: no-intercept fit over all points; dotted: fit within |x| <= 1.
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
LETTER_SIZE = 11


def fit(x, y):
    b = np.sum(x * y) / np.sum(x ** 2)
    return b, 1 - np.sum((y - b * x) ** 2) / np.sum((y - y.mean()) ** 2)


def check_ticks(fig):
    '''Fail if any axis shows more than MAX_TICKS labelled ticks.'''
    fig.canvas.draw()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            n = sum(1 for t, lab in zip(axis.get_majorticklocs(), axis.get_majorticklabels())
                    if lo - 1e-12 <= t <= hi + 1e-12 and lab.get_text())
            assert n <= MAX_TICKS, (ax.get_title(loc='left'), axis.axis_name, n)


def power_law_panel(ax, x, y, color, fit_range, xlim, ylim):
    ax.axhline(0, color=COLORS['reference'], lw=0.4, zorder=0)
    ax.axvline(0, color=COLORS['reference'], lw=0.4, zorder=0)
    ax.scatter(x, y, s=5, color=color, edgecolors='0.3', linewidths=0.2, zorder=3)
    b, r2 = fit(x, y)
    xs = np.array([x.min(), x.max()])
    ax.plot(xs, b * xs, color='black', lw=0.8, zorder=4, label=f'All: β = {b:.2f}, $R^2$ = {r2:.2f}')
    keep = np.abs(x) <= fit_range
    bi, r2i = fit(x[keep], y[keep])
    xi = np.array([-fit_range, fit_range])
    ax.plot(xi, bi * xi, color='black', lw=1.0, ls=(0, (1, 1.2)), zorder=4,
            label=f'|x| ≤ {fit_range:g}: β = {bi:.2f}, $R^2$ = {r2i:.2f}')
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=MAX_TICKS - 1, integer=True, symmetric=True))   # decades
    ax.yaxis.set_major_locator(MaxNLocator(nbins=MAX_TICKS - 1, steps=[1, 2, 2.5, 5, 10]))
    ax.set_xlabel(r'$\log_{10}[p_X/p_Y]$')
    ax.set_ylabel(r'$\log_{10}[R_X/R_Y]$')
    ax.legend(loc='lower left', fontsize=5)


def draw(d):
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(DOUBLE_COL, 55 * MM), constrained_layout=True)
    n_probes = d['probe_angles'].size
    for e, dens in zip(d['envs'], d['density_fine']):
        ax_a.plot(np.degrees(d['theta_fine']), dens * np.pi / n_probes, color=COLORS[f'env_{e}'], lw=1.0)
    ax_a.set_xlim(0, 180)
    ax_a.set_xticks([0, 90, 180])
    ax_a.set_yticks([0, 0.1, 0.2])
    ax_a.set_xlabel('Stimulus orientation (°)')
    ax_a.set_ylabel('Probability')

    fr = float(d['fit_range'])
    xs = np.concatenate([d['x_cov'], d['x_rate']])
    ys = np.concatenate([d['y_cov'], d['y_rate']])
    xlim = (-np.ceil(np.abs(xs).max() * 2) / 2, np.ceil(np.abs(xs).max() * 2) / 2)
    ylim = (-1.1 * np.abs(ys).max(), 1.1 * np.abs(ys).max())
    power_law_panel(ax_b, d['x_cov'], d['y_cov'], COLORS['covariance_homeostasis'], fr, xlim, ylim)
    power_law_panel(ax_c, d['x_rate'], d['y_rate'], COLORS['rate_homeostasis'], fr, xlim, ylim)
    panel_letters([ax_a, ax_b, ax_c], x=-0.24, fontsize=LETTER_SIZE)
    check_ticks(fig)
    return fig


def main(results_dir=os.path.join(REPO_ROOT, 'results', 'power_law')):
    d = np.load(os.path.join(results_dir, 'power_law.npz'))
    return save(draw(d), os.path.join(results_dir, 'figures'), 'fig_power_law_circuit')


if __name__ == '__main__':
    print('\n'.join(main(*sys.argv[1:2])))
