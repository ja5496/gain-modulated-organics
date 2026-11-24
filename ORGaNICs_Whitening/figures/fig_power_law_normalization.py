'''
fig_power_law_normalization.py - a normative power law of adaptation, before and after normalization.

The normative rule sets the pre-normalization population magnitude A = C p^beta (beta = -0.31,
C such that the rarest probe is unadapted). Normalization maps it exactly to R = A/sqrt(sigma^2 + M A^2).

a  Response magnitude vs stimulus probability density: before normalization, A/sigma (the response
   without saturation; grey dashed), and after, R = A/sqrt(sigma^2 + M A^2), for a small
   (M = 1) and a large (M = 6) stimulus; dotted: ceilings 1/sqrt(M); dots: crossover p_c.
b  Universal local exponent after normalization, beta_eff / beta = 1 / (1 + (p_c/p)^(2|beta|)).
c, d  Power-law test of the manuscript's environments (pairs A/B, A/C, B/C, probes at the 13 neuron
   preferences) for M = 1 and M = 6: grey, before normalization (exactly on slope beta); coloured,
   after. Lines: no-intercept fits within |x| <= 1 (dotted) and over all points (solid).
   Orange: power_law.py's protocol (adapt with small stimuli, probe with large ones), where the
   unadapted surround adds a constant 5 A_0^2 to the pool and the power law survives.
e  R^2 of the fit after normalization vs fit range (same three cases).
f  Decades of the rare end over which the power law is bent, log10(p_c / p_min), vs contrast; the
   band is the span of the probe probabilities (2.25 decades).

Input:  results/power_law_normalization/power_law_normalization.npz
Output: results/power_law_normalization/figures/fig_power_law_normalization.{pdf,png}
Run from ORGaNICs_Whitening/:  python figures/fig_power_law_normalization.py
'''

import os
import numpy as np
import matplotlib.pyplot as plt
from _style import REPO_ROOT, DOUBLE_COL, MM, COLORS, panel_letters, save

RESULTS = os.path.join(REPO_ROOT, 'results', 'power_law_normalization')
SIGMA = 0.15
BETA = -0.31
KEY = 'b0.31'
M_COLORS = {1: COLORS['small_stimulus'], 6: COLORS['large_stimulus'], 0: COLORS['protocol_P']}
A0_SQ_SURROUND = 5.0   # case P: unadapted surround adds 5 A_0^2 to the pool
PAIRS = [('A', 'B', 'o'), ('A', 'C', 's'), ('B', 'C', '^')]
N_PER_PAIR = 13


def fit(x, y):
    b = np.sum(x * y) / np.sum(x ** 2)
    return b, 1 - np.sum((y - b * x) ** 2) / np.sum((y - y.mean()) ** 2)


def scatter_panel(ax, d, M):
    x, ypre, ypost = d[f'x_{KEY}_M{M}'], d[f'ypre_{KEY}_M{M}'], d[f'ypost_{KEY}_M{M}']
    ax.axhline(0, color=COLORS['reference'], lw=0.4, zorder=0)
    ax.axvline(0, color=COLORS['reference'], lw=0.4, zorder=0)
    ax.scatter(x, ypre, s=6, color=COLORS['before_norm'], alpha=0.6, lw=0, zorder=2, label='Before normalization')
    for i, (X, Y, marker) in enumerate(PAIRS):
        sl = slice(i * N_PER_PAIR, (i + 1) * N_PER_PAIR)
        ax.scatter(x[sl], ypost[sl], marker=marker, s=9, color=COLORS[f'pair_{X}{Y}'], edgecolors='white',
                   linewidths=0.3, zorder=3, label=f'{X} / {Y} after')
    xs = np.array([x.min(), x.max()])
    b, r2 = fit(x, ypost)
    ax.plot(xs, b * xs, color='black', lw=0.8, label=f'All: β = {b:.2f}, $R^2$ = {r2:.2f}')
    keep = np.abs(x) <= 1
    bi, r2i = fit(x[keep], ypost[keep])
    xi = np.clip(xs, -1, 1)
    ax.plot(xi, bi * xi, color='black', lw=1.0, ls=(0, (1, 1.2)), label=f'|x| ≤ 1: β = {bi:.2f}, $R^2$ = {r2i:.2f}')
    ax.set_xlabel(r'$\log_{10}[p_X/p_Y]$')
    ax.set_ylabel(r'$\log_{10}[R_X/R_Y]$')
    ax.text(0.97, 0.97, 'Small stimulus (M = 1)' if M == 1 else 'Large stimulus (M = 6)', transform=ax.transAxes,
            ha='right', va='top', fontsize=6, color=M_COLORS[M])
    ax.legend(loc='lower left', fontsize=4.8)


def draw(d):
    fig, axes = plt.subplots(2, 3, figsize=(DOUBLE_COL, 108 * MM), constrained_layout=True)
    (ax_a, ax_b, ax_c), (ax_d, ax_e, ax_f) = axes
    p_min = float(d['p_min'])

    # a: R(p) before and after
    p = np.logspace(np.log10(p_min) - 0.3, 0.3, 300)
    C = float(d[f'C_{KEY}_M1'])
    A = C * p ** BETA
    ax_a.loglog(p, A / SIGMA, color=COLORS['before_norm'], lw=1.0, ls=(0, (3, 1.5)),
                label=r'Before: $A/\sigma = Cp^{\beta}/\sigma$')
    for M in (1, 6):
        R = A / np.sqrt(SIGMA ** 2 + M * A ** 2)
        ax_a.loglog(p, R, color=M_COLORS[M], lw=1.0, label=f'After, M = {M}')
        ax_a.axhline(1 / np.sqrt(M), color=M_COLORS[M], lw=0.5, ls=(0, (1, 1.5)))
        pc = float(d[f'pc_{KEY}_M{M}'])
        if p[0] <= pc <= p[-1]:
            Ac = C * pc ** BETA
            ax_a.plot(pc, Ac / np.sqrt(SIGMA ** 2 + M * Ac ** 2), 'o', ms=3, color=M_COLORS[M], mec='white', mew=0.5)
    A0 = float(d['A0'])
    R_P = A / np.sqrt(SIGMA ** 2 + A0_SQ_SURROUND * A0 ** 2 + A ** 2)
    ax_a.loglog(p, R_P, color=M_COLORS[0], lw=1.0, label='After, adapt small / probe large')
    ax_a.axvspan(p_min, 0.95, color=COLORS['window'], lw=0, zorder=0)
    ax_a.set_xlabel('Stimulus probability density $p$ (rad$^{-1}$)')
    ax_a.set_ylabel('Population response magnitude')
    ax_a.text(0.03, 0.03, 'dotted: ceiling $1/\\sqrt{M}$\ndots: $p_c$; band: probe range', transform=ax_a.transAxes,
              fontsize=5, va='bottom')
    ax_a.legend(loc='upper right', fontsize=5)

    # b: universal local exponent
    u = np.linspace(-3, 2, 300)
    for beta, ls in ((-0.15, (0, (1, 1.2))), (-0.31, '-'), (-0.4, (0, (3, 1.5)))):
        ax_b.plot(u, 1 / (1 + 10 ** (-2 * abs(beta) * u)), color='black', ls=ls, lw=1.0, label=f'β = {beta}')
    ax_b.axvline(0, color=COLORS['reference'], lw=0.4)
    ax_b.axhline(0.5, color=COLORS['reference'], lw=0.4)
    ax_b.set_xlabel(r'$\log_{10}(p/p_c)$')
    ax_b.set_ylabel(r'Local exponent after / before, $\beta_\mathrm{eff}/\beta$')
    ax_b.set_ylim(0, 1)
    ax_b.legend(loc='lower right')

    # c, d: scatter
    scatter_panel(ax_c, d, 1)
    scatter_panel(ax_d, d, 6)

    # e: R^2 vs fit range
    for M, lab in ((1, 'After, M = 1'), (6, 'After, M = 6'), (0, 'After, adapt small / probe large')):
        f = d[f'fits_post_{KEY}_' + ('P' if M == 0 else f'M{M}')]
        ax_e.plot(f[:, 0], f[:, 2], color=M_COLORS[M], lw=1.0, label=lab)
    fpre = d[f'fits_pre_{KEY}_M1']
    ax_e.plot(fpre[:, 0], fpre[:, 2], color=COLORS['before_norm'], lw=1.0, ls=(0, (3, 1.5)), label='Before')
    ax_e.axvline(1, color=COLORS['reference'], lw=0.4)
    ax_e.set_xlabel(r'Fit range: $|\log_{10} p_X/p_Y| \leq X$')
    ax_e.set_ylabel('Power-law fit $R^2$')
    ax_e.set_ylim(0.85, 1.005)
    ax_e.legend(loc='lower left', fontsize=5)

    # f: breakdown extent vs contrast
    t = d['pc_table']
    span = np.log10(0.95035 / p_min)
    ax_f.axhspan(0, span, color=COLORS['window'], lw=0, zorder=0)
    for M, lab in ((1, 'M = 1'), (6, 'M = 6'), (0, 'adapt small / probe large')):
        r = t[t[:, 0] == M]
        ax_f.semilogx(r[:, 1], r[:, 2], 'o-', ms=2.5, color=M_COLORS[M], lw=1.0, label=lab)
    ax_f.axhline(0, color=COLORS['reference'], lw=0.4)
    ax_f.set_xlabel('Stimulus contrast')
    ax_f.set_ylabel(r'Bent range at the rare end, $\log_{10}(p_c/p_\min)$')
    ax_f.text(0.03, 0.97, 'band: probe probability span', transform=ax_f.transAxes, va='top', fontsize=5)
    ax_f.legend(loc='upper left', bbox_to_anchor=(0.0, 0.9), fontsize=5)

    panel_letters(axes.ravel(), x=-0.22)
    return fig


if __name__ == '__main__':
    d = np.load(os.path.join(RESULTS, 'power_law_normalization.npz'))
    print('\n'.join(save(draw(d), os.path.join(RESULTS, 'figures'), 'fig_power_law_normalization')))
