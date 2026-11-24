'''
fig_power_law_targets.py - can the gain-modulated circuit implement a normative power law, and with
what marginal-variance targets? (beta = -0.31, small stimulus M = 1 unless stated)

a  Labeled lines (each stimulus drives one neuron; exact): the variance target that makes the
   normative state an equilibrium, theta = p (1 - p) R(C p^beta)^2, for three exponents. Grey: the
   saturated limit p (1 - p) / M; for p >> p_c the targets follow p^(1 + 2 beta) (1 - p) instead.
b  Broad tuning: rms error (natural log) of the best fit of A(s) = C p(s)^beta by any symmetric
   linear T and any suppression-only 0 < T <= I (z' unconstrained, formula level), and by the
   circuit T(g), g >= 0, with z' >= 0 enforced (a valid fixed point; N13_mercedes_K182 frame).
c  Pre-normalization magnitude A(s)/A_0 across orientation: normative target (dashed) vs the best
   circuit fit (solid).
d  Self-consistent marginal targets (the marginal variances of the best valid circuit state, which
   make it an equilibrium of Eq. dg), relative to the circuit's current uniform-environment targets,
   for each frame vector at the orientation it reads most. Open: pinned gains, for which any target
   at or above this value works.

Input:  results/power_law_normalization/power_law_normalization.npz
Output: results/power_law_normalization/figures/fig_power_law_targets.{pdf,png}
Run from ORGaNICs_Whitening/:  python figures/fig_power_law_targets.py
'''

import os
import numpy as np
import matplotlib.pyplot as plt
from _style import REPO_ROOT, DOUBLE_COL, MM, COLORS, panel_letters, save

RESULTS = os.path.join(REPO_ROOT, 'results', 'power_law_normalization')
ENVS = ('A', 'B', 'C')


def draw(d):
    fig, axes = plt.subplots(1, 4, figsize=(DOUBLE_COL, 52 * MM), constrained_layout=True)
    ax_a, ax_b, ax_c, ax_d = axes
    A0 = float(d['A0'])

    # a: labeled-line targets
    p = d['ll_p']
    for beta, ls in ((-0.15, (0, (1, 1.2))), (-0.31, '-'), (-0.5, (0, (3, 1.5)))):
        th = d[f'll_theta_b{abs(beta):.2f}_M1']
        ax_a.loglog(p, th, color='black', ls=ls, lw=1.0, label=f'β = {beta}')
    ax_a.loglog(p, p * (1 - p), color=COLORS['reference'], lw=0.5, label=r'Saturated: $p(1-p)/M$')
    ax_a.set_xlabel('Stimulus probability $p_i$')
    ax_a.set_ylabel(r'Variance target $\theta_i$')
    ax_a.legend(loc='upper left', fontsize=5)

    # b: representability
    t = d['rep_table']
    r = t[np.isclose(t[:, 0], -0.31)]
    xs = np.arange(len(ENVS))
    for col, label, marker, color in ((3, 'Any symmetric $T$', 'o', COLORS['reference']),
                                      (4, r'Suppression only, $0 \prec T \preceq I$', 's', 'black'),
                                      (5, r"Circuit, $g \geq 0$, $z' \geq 0$", '^', COLORS['small_stimulus'])):
        ax_b.semilogy(xs, np.maximum(r[:, col], 1e-5), marker=marker, ms=3, lw=0.8, color=color, label=label)
    ax_b.set_xticks(xs)
    ax_b.set_xticklabels([f'{e}\n({r[i, 2]:.1f}×)' for i, e in enumerate(ENVS)])
    ax_b.set_xlabel('Environment (dynamic range of $A$)')
    ax_b.set_ylabel('rms error of $\\ln A$')
    ax_b.text(0.03, 0.03, "grey/black: $z'$ unconstrained", transform=ax_b.transAxes, fontsize=5)
    ax_b.legend(loc='upper right', fontsize=5)

    # c: A(s) target vs circuit
    s = np.degrees(d['grid'])
    for e in ENVS:
        ax_c.plot(s, d[f'fit_A_target_{e}'] / A0, color=COLORS[f'env_{e}'], lw=0.8, ls=(0, (3, 1.5)))
        ax_c.plot(s, d[f'fit_A_circuit_{e}'] / A0, color=COLORS[f'env_{e}'], lw=1.0, label=e)
    ax_c.plot([], [], color='black', lw=0.8, ls=(0, (3, 1.5)), label='Normative')
    ax_c.plot([], [], color='black', lw=1.0, label='Circuit fit')
    ax_c.set_xlabel('Stimulus orientation (°)')
    ax_c.set_ylabel(r'Pre-normalization magnitude $A/A_0$')
    ax_c.set_xlim(0, 180)
    ax_c.set_xticks([0, 90, 180])
    ax_c.set_ylim(0, 1.05)
    ax_c.legend(loc='lower right', fontsize=5, ncol=2)

    # d: targets relative to the current uniform targets
    o = np.degrees(d['frame_orientation'])
    th_u = d['theta_uniform_unadapted']
    for e in ENVS:
        r = d[f'theta_sc_{e}'] / th_u
        act = d[f'active_{e}']
        ax_d.scatter(o[act], r[act], s=5, color=COLORS[f'env_{e}'], lw=0, alpha=0.9, label=e)
        ax_d.scatter(o[~act], r[~act], s=5, facecolors='none', edgecolors=COLORS[f'env_{e}'], lw=0.4, alpha=0.6)
    ax_d.set_yscale('log')
    ax_d.axhline(1, color=COLORS['reference'], lw=0.5)
    ax_d.set_xlim(0, 180)
    ax_d.set_xticks([0, 90, 180])
    ax_d.set_xlabel('Orientation read by frame vector (°)')
    ax_d.set_ylabel(r'Self-consistent $\theta_i$ / uniform-environment $\theta_i$')
    ax_d.text(0.03, 0.03, 'open: pinned gain (lower bound)', transform=ax_d.transAxes, fontsize=5)
    ax_d.legend(loc='lower right', fontsize=5, markerscale=1.5)

    panel_letters(axes, x=-0.3)
    return fig


if __name__ == '__main__':
    d = np.load(os.path.join(RESULTS, 'power_law_normalization.npz'))
    print('\n'.join(save(draw(d), os.path.join(RESULTS, 'figures'), 'fig_power_law_targets')))
