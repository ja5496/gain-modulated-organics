"""
Kohn_distinct_plots.py

Tests whether adaptation DURATION and SPATIAL EXTENT produce distinct flank-neuron tuning-curve
effects (Kohn 2015-style dissociation), using V1Dynamics_Surround's single continuous gain
trajectory (one tau_g) checkpointed at three points, rather than two separate mechanisms.
Unlike Dario_plots.py/adapt_ensembles.py, the adaptor here is a single SUSTAINED
(unchanging) oriented stimulus, matching classic single-adaptor physiology paradigms (as in
adapt_single_stimulus.py, which instead probes only the final gains of one run). Every condition's
tuning is probed with full-field (cRF + surround) gratings, as in adapt_single_stimulus.py.
"""

import os
import sys
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import numpy as np
import matplotlib.pyplot as plt
from tunings import V1Tunings
from stimuli import StimulusGenerator
from simulation import Frame, V1Dynamics_Surround
from response_tools import (get_response_offline, offline_gain_operator, settled_surround_msg, to_steps,
                            configure_noise, selected_noise, finish_figures, save_run,
                            curve_peak_deg)

# ---- Durations (ms, the units of the model's time constants) ----
DT = 0.1                        # simulation time step
# Conduction delay on the surround's contribution to the cRF's normalization pool.
# V1Dynamics_Surround.set_surround_delay takes it in ms and converts it to timesteps itself.
# 0.0 reproduces the pre-delay model exactly.
SURROUND_DELAY = 40.0
# Times along the ONE adaptation trajectory to checkpoint
CHECKPOINTS = {'0.4 sec': 400.0, '4 sec': 4000.0, '40 sec': 40000.0}
BASELINE_SETTLE_TIME = 500.0    # time the network settles under the flat baseline before adapting

# ---- The same durations in timesteps ----
CHECKPOINT_STEPS = {label: to_steps(t, DT, f"CHECKPOINTS['{label}']") for label, t in CHECKPOINTS.items()}
N_STEPS = max(CHECKPOINT_STEPS.values())   # adaptation run length: up to the last checkpoint
BASELINE_SETTLE_STEPS = to_steps(BASELINE_SETTLE_TIME, DT, 'BASELINE_SETTLE_TIME')

N_RF, N_SETS = 13, 6
FRAME_PATH = os.path.join(REPO_ROOT, "data/frames/N13_mercedes_K182_Frame.csv")
TARGET_COV_PATH = os.path.join(REPO_ROOT, "data/target_covs/uniform_target_covariance_low_c.csv")
TUNING_WIDTH = 0.75

# Noise (response_tools.configure_noise; default: Poisson noise in the adaptation current j with
# theta_t raised by 0.625 x the noise offset; ORGANICS_NOISE=pal for Pal et al.'s noise, none for the
# noise-free model).
NOISE = selected_noise()

ADAPTOR_THETA = np.pi / 2       # radians: midway between neurons 6 (83.08 deg) and 7 (96.92 deg)
ADAPTOR_CONTRAST = 1.0
PROBE_CONTRAST = 0.8
N_PROBES = 90

CONDITIONS = ['adapt CRF only', 'adapt CRF and surround']
COND_LABEL = {'adapt CRF only': 'cRF only', 'adapt CRF and surround': 'cRF + surround'}
# Adaptor icon in each row's first panel: grating aperture radius as a fraction of the icon (the
# icon's circle is the visual field), small for the cRF-only adaptor, full for the full-field one.
ICON_RADIUS = {'adapt CRF only': 0.4, 'adapt CRF and surround': 1.0}


def draw_grating_icon(ax, theta, radius, bounds=(0.02, 0.62, 0.3, 0.3), cycles=5, n=241):
    '''Inset icon at bounds (axes fraction: x0, y0, width, height) of a sinusoidal grating whose
    bars run at orientation theta (radians from horizontal, counterclockwise), in a circular aperture
    of the given radius (fraction of the icon) on a mid-gray circular field.'''
    x, y = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n))
    # Luminance varies along the direction orthogonal to the bars
    phase = 2 * np.pi * cycles / 2 * (-x * np.sin(theta) + y * np.cos(theta))
    img = np.full((n, n, 4), 0.5)
    r = np.hypot(x, y)
    inside = r <= radius
    img[..., :3][inside] = (0.5 + 0.5 * np.sin(phase[inside]))[:, None]
    img[..., 3] = (r <= 1.0).astype(float)   # transparent outside the field
    icon = ax.inset_axes(bounds)
    icon.imshow(img, origin='lower', interpolation='bilinear')
    icon.add_patch(plt.Circle(((n - 1) / 2, (n - 1) / 2), (n - 1) / 2, fill=False, color='black', lw=1.0))
    pad = 0.02 * n   # keep the field's outline inside the icon axes
    icon.set_xlim(-pad, n - 1 + pad)
    icon.set_ylim(-pad, n - 1 + pad)
    icon.set_aspect('equal')
    icon.axis('off')
    return icon


def adapted_gains(dyn, stim_gen, cond, surround_msg_baseline):
    '''Holds the adaptor (routed per cond) for N_STEPS from a zero initial state and returns
    {checkpoint label: (g_cRF, g_surround)}.'''
    adaptor = stim_gen.oriented_drive(ADAPTOR_THETA, ADAPTOR_CONTRAST, cond)
    stream = np.broadcast_to(adaptor[:, None], (adaptor.size, N_STEPS))   # same stimulus every timestep
    _, _, _, _, _, g_cRF_hist, g_surround_hist, *_ = dyn.run_simulation(
        stream, surround_msg_baseline=surround_msg_baseline)
    # History column t is the state after t + 1 steps, so checkpoint n steps is column n - 1.
    # Copied so the full histories can be freed.
    return {label: (g_cRF_hist[:, n - 1].copy(), g_surround_hist[:, n - 1].copy())
            for label, n in CHECKPOINT_STEPS.items()}


if __name__ == "__main__":
    print("Initializing tunings, frame, stimulus generator, and dynamics...")
    tunings = V1Tunings(N=N_RF)
    frame = Frame(csv_path=FRAME_PATH)
    stim_gen = StimulusGenerator(N_RF=N_RF, N_SETS=N_SETS, num_angles=N_RF, tuning_width=TUNING_WIDTH)
    dyn = V1Dynamics_Surround(tunings, frame, dt=DT, N_RF=N_RF, N_SETS=N_SETS,
                               target_covariance_path=TARGET_COV_PATH, gains_nonneg=True)

    print("Calibrating theta_t...")
    dyn.calibrate_theta_t(C_zz_uniform=dyn.uniform_target_covariance, uniform_target=True)
    if NOISE is not None:
        configure_noise(dyn, stim_gen, NOISE)

    print("Settling the surround's signal under the flat baseline (no delay)...")
    baseline = stim_gen.oriented_drive(0.0, 0.0, 'no adaptation')   # blank screen: the fixed baseline everywhere
    surround_msg_baseline = settled_surround_msg(dyn, baseline, BASELINE_SETTLE_STEPS)
    dyn.set_surround_delay(SURROUND_DELAY)

    print(f"Running adaptation phase (sustained adaptor, cRF-only and cRF+surround, "
          f"surround_delay={SURROUND_DELAY:g}ms)...")
    gains = {cond: adapted_gains(dyn, stim_gen, cond, surround_msg_baseline) for cond in CONDITIONS}

    # Flank neuron: positive-angle neighbor of the adaptor (right of it on a tuning plot). At 90 deg,
    # argmin picks neuron 7 (96.92 deg; it beats neuron 6 by floating-point rounding), so the flank
    # is neuron 8 (110.77 deg), 20.8 deg above the adaptor.
    adaptor_idx = int(np.argmin(np.abs(tunings.theta - ADAPTOR_THETA)))
    flank_idx = (adaptor_idx + 1) % N_RF
    probe_angles = np.linspace(0, np.pi, N_PROBES, endpoint=False)
    # One full-field (cRF + surround) probe per column, shared by every condition. A cRF-only probe
    # would let the adapted cRF dominate the shared normalization pool, cancelling the repulsion.
    probes = np.stack([stim_gen.oriented_drive(theta, PROBE_CONTRAST, 'adapt CRF and surround')
                       for theta in probe_angles], axis=1)

    def flank_tuning_curve(g_cRF, g_surround):
        '''Flank-neuron response to the full-field probes, with the gains frozen at (g_cRF, g_surround).'''
        M = offline_gain_operator(dyn, g_cRF, g_surround)
        return get_response_offline(dyn, probes, M)[flank_idx]

    print("Computing flank-neuron tuning curves...")
    zeros_K = np.zeros(dyn.frame.K)
    baseline_curve = flank_tuning_curve(zeros_K, zeros_K)   # non-adapted (same for every condition)
    tuning_curves = {(cond, label): flank_tuning_curve(*gains[cond][label])
                     for cond in CONDITIONS for label in CHECKPOINTS}

    probe_deg = np.degrees(probe_angles)
    adaptor_deg = np.degrees(ADAPTOR_THETA)
    baseline_peak_deg = curve_peak_deg(baseline_curve, probe_deg)
    fig, axes = plt.subplots(2, 3, figsize=(10, 6), sharex=True, sharey='row')
    for row, cond in enumerate(CONDITIONS):
        for col, label in enumerate(CHECKPOINTS):
            ax = axes[row, col]
            ax.plot(probe_deg, baseline_curve, color='gray', ls='--', lw=3.0, label='No adaptation')
            ax.plot(probe_deg, tuning_curves[(cond, label)], color="#89021D", lw=3.5, label='Adapted')
            ax.axvline(baseline_peak_deg, color='grey', linestyle='--', linewidth=1.0, zorder=0)
            ax.annotate('', xy=(adaptor_deg, 0.80), xytext=(adaptor_deg, 0.94),
                        xycoords=('data', 'axes fraction'), textcoords=('data', 'axes fraction'),
                        arrowprops=dict(arrowstyle='-|>', color='black', linewidth=2.5, mutation_scale=18))
            if row == 0:
                ax.set_title(label, fontsize=20, fontweight='bold')
            if col == 0:
                ax.set_ylabel('Norm. response', fontsize=20)
                draw_grating_icon(ax, ADAPTOR_THETA, ICON_RADIUS[cond])
            for spine in ax.spines.values():
                spine.set_edgecolor('black')
                spine.set_linewidth(2.0)
            ax.spines[['top', 'right']].set_visible(False)
            ax.set_xticks([0, 90, 180])
            ax.tick_params(axis='x', labelsize=16)
            ax.tick_params(axis='y', left=False, labelleft=False)
    #axes[0, 0].legend(fontsize=10, frameon=False)

    fig.supxlabel('Stimulus (°)', fontsize=20)
    plt.tight_layout()

    shifts = {f'{cond}|{label}': float(((curve_peak_deg(tuning_curves[(cond, label)], probe_deg) - baseline_peak_deg + 90) % 180) - 90)
              for cond in CONDITIONS for label in CHECKPOINTS}
    print('  flank peak shifts (deg, + = toward larger angles; adaptor at 90 deg, flank prefers 110.8 deg): '
          + ', '.join(f'{k}: {v:+.2f}' for k, v in shifts.items()))
    save_run('Kohn_distinct_plots', dict(
        probe_deg=probe_deg, baseline=baseline_curve, theta_t=dyn.theta_t,
        **{f'curve|{c}|{l}': tuning_curves[(c, l)] for c in CONDITIONS for l in CHECKPOINTS},
        **{f'g_cRF|{c}|{l}': gains[c][l][0] for c in CONDITIONS for l in CHECKPOINTS},
        **{f'g_surround|{c}|{l}': gains[c][l][1] for c in CONDITIONS for l in CHECKPOINTS}),
        dict(script='analysis/Kohn_distinct_plots.py', noise=NOISE, dt=DT, checkpoints_ms=CHECKPOINTS,
             surround_delay_ms=SURROUND_DELAY, adaptor_contrast=ADAPTOR_CONTRAST, probe_contrast=PROBE_CONTRAST,
             target=os.path.basename(TARGET_COV_PATH), flank_shift_deg=shifts))
    finish_figures('Kohn_distinct_plots')
