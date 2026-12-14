'''
adapt_ensembles.py

Adaptation to stimulus ensembles in the joint normalization + adaptation model
(V1Dynamics_Surround). The normalization pool includes all neurons, while adaptation (gain
feedback) is local to each RF.

Population: N_SETS sets of N_RF primary neurons (6 x 13 = 78): one classical RF (cRF) and 5
surround sets, all sharing the same tuning-curve basis and per-RF frame.

Methodology:
1. The cRF and surround adapt to a uniform and to a biased (adaptor-heavy) ensemble of full-field
   gratings (generate_surround_ensembles' 'adapt CRF and surround' routing). theta_t comes from
   the single-RF target covariance rescaled by crf_response_scale, since the shared normalization
   pool suppresses the cRF's responses to full-field gratings. In every run, the surround's
   contribution to the cRF's normalization pool, and the cRF's contribution to the surround's,
   arrive SURROUND_DELAY ms late (as in every adaptation simulation); until they do, each pool
   sees the other's settled contribution under a flat, non-adapting stimulus.
2. Tuning curves are offline: the closed-form fixed point (get_response_offline) with each run's
   final gains frozen, probed on a 0.5 deg orientation grid. Tuning shifts compare each cRF
   neuron's preferred orientation (Gaussian fit on the orientation circle) after biased vs.
   uniform adaptation.
   The tuning-curve figure repeats this over SEEDS (each seed sets the frame W_yv, with theta_t
   recalibrated to it, the stimulus sequence and the noise) for two adaptor sizes: small (cRF-only
   gratings, read at steady state with stimuli of the same size) and large (full-field gratings,
   read in-stream with tuning_curves). Curves and shifts are shown as mean +- SEM across seeds.
3. 1st- and 2nd-order equalization use the cRF responses actually produced during biased
   adaptation (mean firing rates and covariance), read at each presentation's last timestep like
   the tuning curves, over consecutive STATS_WINDOW-ms windows of the run. The input covariance uses the smallest stimulus set with exactly the ensemble's
   distribution (minimal_ensemble).
4. Figures: a subset of g_cRF vs time; stimulus covariance vs gain-implied factorizations;
   ensemble histograms + biased-adapted tuning curves and tuning shifts (small adaptors at steady
   state, large adaptors in-stream, across SEEDS); input covariance, tuning repulsion (offline) and
   1st/2nd-order equalization vs time.
'''

import os
import sys
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from simulation import Frame, V1Dynamics_Surround
import frame as frame_builder   # builds (seeded) overcomplete frames; simulation.Frame only loads them
from tunings import V1Tunings
from stimuli import StimulusGenerator
from response_tools import (get_response_offline, offline_gain_operator, settled_surround_msg, to_steps,
                            configure_noise, selected_noise, noise_tag, reseed_noise, finish_figures,
                            SURROUND_DELAY)
import Analytic_responses as AR

# ---- Durations (ms, the units of the model's time constants) ----
DT                   = 0.1       # simulation time step
ADAPTATION_DURATION  = 8400.0    # length of each adaptation run
STIMULUS_DURATION    = 30.0      # time each individual adaptation stimulus is held for
STATS_WINDOW         = 4200.0    # length of each window of the adaptation run's 1st/2nd-order statistics
# SURROUND_DELAY: response_tools.SURROUND_DELAY (40 ms cRF <-> surround, symmetric, Eq. du_delay)
BASELINE_SETTLE_TIME = 500.0     # time the network settles under the flat baseline before adapting

# ---- The same durations in timesteps ----
ADAPTATION_STEPS     = to_steps(ADAPTATION_DURATION, DT, 'ADAPTATION_DURATION')
STIMULUS_STEPS       = to_steps(STIMULUS_DURATION, DT, 'STIMULUS_DURATION')
STATS_WINDOW_STEPS   = to_steps(STATS_WINDOW, DT, 'STATS_WINDOW')
BASELINE_SETTLE_STEPS = to_steps(BASELINE_SETTLE_TIME, DT, 'BASELINE_SETTLE_TIME')

N_RF       = 13                    # Number of primary neurons per receptive field
N_SETS     = 6                     # 1 classical RF (cRF) + 5 surround sets
CRF_IDX    = 0                     # Index of cRF (arbitrary; sets are symmetric)
CRF_SLICE  = slice(CRF_IDX * N_RF, (CRF_IDX + 1) * N_RF)
FRAME_PATH = os.path.join(REPO_ROOT, "data/frames/N13_mercedes_K182_Frame.csv")
TARGET_COV_PATH = os.path.join(REPO_ROOT, "data/target_covs/uniform_target_covariance_low_c.csv")

# Noise (response_tools.configure_noise; default: Poisson noise in the adaptation current j with
# theta_t raised by 0.625 x the noise offset; ORGANICS_NOISE=pal for Pal et al.'s noise, none for the
# noise-free model).
NOISE = selected_noise()
STIMULUS_SEED = 0               # seeds the random stimulus ensembles (np.random)
SEEDS = range(10)               # tuning-curve figure: seed s sets the frame, the stimulus ensembles (np.random) and the noise
SEED_FRAME_K = 182              # per-seed frames: greedy Mercedes (frame.Frame 'mercedes'), the type and size of FRAME_PATH
RESULTS_DIR = os.path.join(REPO_ROOT, "results/adapt_ensembles" + noise_tag())

ENSEMBLE_CONTRAST    = 0.8       # contrast of the adaptation ensembles (baseline & adaptor)
PROBE_CONTRAST       = 0.8
TUNING_WIDTH         = 0.75

CONDITION_LABEL = {
    'no adaptation':          'No adaptation',
    'adapt CRF only':         'cRF adapted',
    'adapt surround only':    'Surround adapted',
    'adapt CRF and surround': 'cRF + surround adapted',
    'uniform adaptation':     'Uniform adaptation',
    'uniform adaptation (full field)': 'Uniform adaptation (full field)',
}
# Ensemble routing per condition. 'no adaptation' (unbiased, both regions) has zero gains by
# construction and is never simulated; 'uniform adaptation' is the same unbiased full-field
# ensemble, genuinely adapted.
ADAPT_LOCATION_FOR_COND = {
    'no adaptation':          'adapt CRF and surround', # CHANGED FROM CRF AND SURROUND
    'adapt CRF only':         'adapt CRF only',
    'adapt surround only':    'adapt surround only',
    'adapt CRF and surround': 'adapt CRF and surround',
    'uniform adaptation':     'adapt CRF only', # CHANGED FROM CRF AND SURROUND
    'uniform adaptation (full field)': 'adapt CRF and surround',
}
BIASED_FOR_COND = {
    'no adaptation':          False,
    'adapt CRF only':         True,
    'adapt surround only':    True,
    'adapt CRF and surround': True,
    'uniform adaptation':     False,
    'uniform adaptation (full field)': False,
}

UNIFORM_COND = 'uniform adaptation'   # reference for tuning-curve normalization and repulsion
BIASED_COND  = 'adapt CRF only'       # biased-ensemble adaptation analyzed in every figure # CHANGED FROM CRF AND SURROUND
GAIN_TIMECOURSE_COND = BIASED_COND    # condition whose gains are plotted vs time
# Tuning-curve figure: (uniform reference, biased) conditions per adaptor size. Small adaptors are
# cRF-only gratings, large ones full-field gratings; probes are routed like each condition's ensemble.
SIZE_CONDS = {
    'small': (UNIFORM_COND, BIASED_COND),
    'large': ('uniform adaptation (full field)', 'adapt CRF and surround'),
}

SIM_HISTORY = {}   # full history of each adaptation run (y, gains, stream, centers), keyed by condition


def run_adaptation_phase(dyn, stim_gen, cond, surround_msg_baseline=0.0, history=None):
    '''
    Adapts to cond's ensemble from a zero initial state and returns the final (g_cRF, g_surround,
    v_cRF, v_surround, mu_cRF, mu_surround, (stream, centers)); the full run is kept in
    history[cond] (default: SIM_HISTORY).

    'no adaptation' returns zeros without simulating (zero gain feedback is its known steady
    state). For single-region conditions, the region that doesn't get the ensemble only sees the
    flat baseline, so its gains, v and mu are zeroed. theta_t must already be calibrated.
    surround_msg_baseline holds the delayed surround->cRF pooling signal until a real delayed
    reading exists (only read while dyn's surround_delay > 0; see response_tools.settled_surround_msg).
    '''
    K, N_RF = dyn.frame.K, dyn.N_RF

    if cond == 'no adaptation':
        zeros_K = np.zeros(K)
        return zeros_K, zeros_K, zeros_K, zeros_K, zeros_K, zeros_K, (None, None)

    stream, centers = stim_gen.generate_surround_ensembles(
        ADAPT_LOCATION_FOR_COND[cond], biased=BIASED_FOR_COND[cond], duration=STIMULUS_STEPS,
        add_poisson_noise=False, return_angles=True)

    (y_hist, _, _, _, _, g_cRF_hist, g_surround_hist, _, _, _, _, _) = dyn.run_simulation(
        stream, surround_msg_baseline=surround_msg_baseline)
    history = SIM_HISTORY if history is None else history
    history[cond] = dict(y_hist=y_hist, g_cRF_hist=g_cRF_hist,
                         g_surround_hist=g_surround_hist, stream=stream, centers=centers)

    unpacked = dyn.unpack_state(dyn.last_state)
    g_cRF       = unpacked['g_cRF']
    g_surround  = unpacked['g_surround']
    v_cRF       = unpacked['v_cRF']
    v_surround  = unpacked['v_surround']
    mu_cRF      = unpacked['mu_cRF']
    mu_surround = unpacked['mu_surround']

    location = ADAPT_LOCATION_FOR_COND[cond]   # by routing, not name ('uniform adaptation' is cRF-only)
    if location == 'adapt CRF only':
        g_surround = np.zeros(K)
        v_surround = np.zeros(K)
        mu_surround = np.zeros(K)
    elif location == 'adapt surround only':
        g_cRF = np.zeros(K)
        v_cRF = np.zeros(K)
        mu_cRF = np.zeros(K)

    # If the ensemble never drives an interneuron's variance above theta_t, every gain clips to 0.
    g_active = g_cRF if location != 'adapt surround only' else g_surround
    n_active = int(np.sum(g_active > 1e-3))
    print(f"  [{cond}] gains active (>1e-3): {n_active}/{K} interneurons "
          f"(mean={g_active.mean():.4g}, max={g_active.max():.4g})")
    if n_active == 0:
        print(f"  WARNING: [{cond}] every gain collapsed to zero - this condition's stimulus "
              f"never drove any interneuron's variance above the calibrated theta_t.")

    return g_cRF, g_surround, v_cRF, v_surround, mu_cRF, mu_surround, (stream, centers)


def orientation_index(angles, num_angles):
    '''Index k of each angle on stimuli's orientation grid, theta_inputs[k] = k * pi / num_angles.'''
    return np.round(np.asarray(angles) * num_angles / np.pi).astype(int) % num_angles


def presentation_ends(n_steps, window=None):
    '''Last timestep of every presentation (STIMULUS_STEPS block) that lies in window =
    [t_start, t_stop) (default: the whole run). In-stream responses are read only here, after each
    presentation's onset transient, never averaged over the presentation.'''
    t_start, t_stop = window if window is not None else (0, n_steps)
    last = np.arange(STIMULUS_STEPS - 1, n_steps, STIMULUS_STEPS)
    return last[(last >= t_start) & (last < t_stop)]


def tuning_curves(y_hist, centers, num_angles, window=None):
    '''
    In-stream tuning curves: for each presentation (STIMULUS_STEPS block) whose last timestep lies
    in window = [t_start, t_stop) (default: the run's 2nd half), the response at that last
    timestep, averaged over all presentations of the same orientation.

    Returns (rate, y, counts): mean firing rate (rectified y squared) and mean rectified y, each
    (N_TOT, num_angles), and the number of presentations averaged per orientation.
    '''
    n_steps = y_hist.shape[1]
    t_start, t_stop = window if window is not None else (n_steps // 2, n_steps)
    last = presentation_ends(n_steps, (t_start, t_stop))
    stim_idx = orientation_index(centers[last], num_angles)
    counts = np.bincount(stim_idx, minlength=num_angles)
    assert np.all(counts > 0), (
        f"orientations {np.flatnonzero(counts == 0)} never presented in window [{t_start}, {t_stop})")

    y = y_hist[:, last]   # run_simulation stores rectified y, max(y, 0)
    y_mean = np.stack([y[:, stim_idx == s].mean(axis=1) for s in range(num_angles)], axis=1)
    rate_mean = np.stack([(y[:, stim_idx == s] ** 2).mean(axis=1) for s in range(num_angles)], axis=1)
    return rate_mean, y_mean, counts


def minimal_ensemble(cond, num_angles):
    '''
    Smallest stimulus set whose distribution equals cond's adaptation ensemble exactly, built by
    generate_surround_ensembles itself (same routing, baseline and contrast) with duration=1.
    Uniform: one of each of the n = num_angles orientations. Biased: the generator overwrites the
    first third of its presentations with the adaptor, so P(adaptor) = (n+2)/(3n) and
    P(other) = 2/(3n): n+2 adaptors + 2 of each other orientation (39 stimuli for n = 13).

    Returns (stimuli (N_TOT, n_stimuli), orientation index of each stimulus).
    '''
    n_stimuli = 3 * num_angles if BIASED_FOR_COND[cond] else num_angles
    ensemble_gen = StimulusGenerator(N_RF=N_RF, N_SETS=N_SETS, num_angles=num_angles,
                                     stream_length=n_stimuli, tuning_width=TUNING_WIDTH,
                                     contrast=ENSEMBLE_CONTRAST)
    stimuli, centers = ensemble_gen.generate_surround_ensembles(
        ADAPT_LOCATION_FOR_COND[cond], biased=BIASED_FOR_COND[cond], duration=1, return_angles=True)
    return stimuli, orientation_index(centers, num_angles)


def crf_response_scale(dyn, layout, reference='adapt CRF only'):
    '''
    kappa = s^2: the cRF's mean squared response to a uniform ensemble routed to layout, relative
    to the same ensemble routed to reference. Uses the closed-form fixed point
    y = z / sqrt(sigma^2 + N z^2) at g = 0, over one presentation of each orientation.

    The all-ones normalization pool divides every neuron by the whole population's drive, so a
    full-field grating suppresses the cRF by s ~ 0.56 relative to a cRF-only grating
    (kappa ~ 0.31 at contrast 0.8).
    The target covariance at TARGET_COV_PATH is single-RF (no surround suppression), so theta_t is
    rescaled by kappa to sit at the cRF's actual response scale. tau_g is not rescaled: dg/dt
    scales with the squared response, so under full-field stimulation the gains approach this set
    point about 1/kappa times more slowly than cRF-only gains.
    '''
    def mean_power(loc):
        gen = StimulusGenerator(N_RF=N_RF, N_SETS=N_SETS, num_angles=N_RF, stream_length=N_RF,
                                tuning_width=TUNING_WIDTH, contrast=ENSEMBLE_CONTRAST)
        z = gen.generate_surround_ensembles(loc, duration=1)   # each orientation once
        y = z / np.sqrt(dyn.sigma ** 2 + dyn.N_matrix @ z ** 2)
        return np.mean(np.sum(y[CRF_SLICE] ** 2, axis=0))
    return mean_power(layout) / mean_power(reference)


def bin_by_preference(response, neuron_preferences, n_bins=N_RF):
    '''Averages response rows into n_bins equal bins of neuron preference (one neuron per bin
    when n_bins == N_RF). Matches Surround_Analytic_Responses.py's bin_by_preference.'''
    discrete_step = np.pi / len(neuron_preferences)
    bin_edges = np.linspace(0, np.pi, n_bins + 1) - (discrete_step / 2)
    binned = np.zeros((n_bins, response.shape[1]))
    bin_idx = np.clip(np.digitize(neuron_preferences, bin_edges) - 1, 0, n_bins - 1)
    for b in range(n_bins):
        mask = bin_idx == b
        if np.any(mask):
            binned[b, :] = np.mean(response[mask, :], axis=0)
    return binned


def first_order_equalization(y_hist, window):
    '''||r_hat - 1||_2 with r_hat = r / mean(r), where r is each cRF neuron's mean firing rate
    (rectified y squared) at the last timestep of every presentation of y_hist in
    window = [t_start, t_stop). 0 = fully equalized.'''
    r = (y_hist[CRF_SLICE, presentation_ends(y_hist.shape[1], window)] ** 2).mean(axis=1)
    return np.linalg.norm(r / r.mean() - 1)


def response_covariance(y_hist, window):
    '''cRF covariance of the rectified y actually produced during a run (y_hist: (N_TOT, n_steps)),
    over the last timestep of every presentation in window = [t_start, t_stop). ddof=0.'''
    return np.cov(y_hist[CRF_SLICE, presentation_ends(y_hist.shape[1], window)], bias=True)


def second_order_equalization(y_hist, window, target_cov):
    '''Operator distance: largest eigenvalue of Cov_responses - Cov_target (as in
    Analytic_responses.compute_error's 'operator'), Cov_responses over window of y_hist.'''
    return np.linalg.eigvalsh(response_covariance(y_hist, window) - target_cov)[-1]


def gaussian_tuning(theta_deg, amp, mu, width, base):
    '''Gaussian on the orientation circle: base + amp * exp(-d^2 / (2 width^2)), with d the
    distance from theta to the preferred orientation mu wrapped to +-90 deg.'''
    d = (theta_deg - mu + 90) % 180 - 90
    return base + amp * np.exp(-0.5 * (d / width) ** 2)


def fit_gaussian_tuning(curve, angles_deg):
    '''Least-squares fit of gaussian_tuning to a tuning curve sampled at angles_deg over [0, 180).
    Returns (amp, mu, width, base), mu wrapped to [0, 180).'''
    i = int(np.argmax(curve))
    p0 = [curve[i] - curve.min(), angles_deg[i], 30.0, curve.min()]
    bounds = ([0.0, -np.inf, 1.0, -np.inf], [np.inf, np.inf, 180.0, np.inf])
    params, _ = curve_fit(gaussian_tuning, angles_deg, curve, p0=p0, bounds=bounds, maxfev=10000)
    params[1] %= 180
    return params


def wrap_deg(theta):
    '''Orientation difference(s) wrapped to [-90, 90) deg.'''
    return (np.asarray(theta) + 90) % 180 - 90


def offline_tuning_curves(dyn, stim_gen, cond, g_cRF, g_surround, probe_rad, return_z_prime=False):
    '''cRF firing rates (N_RF, len(probe_rad)) at the closed-form fixed point (get_response_offline)
    with gains (g_cRF, g_surround) frozen, for PROBE_CONTRAST gratings at each orientation of
    probe_rad routed like cond's ensemble (so probes are the adaptors' size).
    return_z_prime: also return z' = (I + M)^-1 z (N_TOT, len(probe_rad)); the fixed-point formula
    is only valid where z' >= 0 (rectification).'''
    probes = np.stack([stim_gen.oriented_drive(theta, PROBE_CONTRAST, ADAPT_LOCATION_FOR_COND[cond])
                       for theta in probe_rad], axis=1)   # (N_TOT, len(probe_rad))
    M = offline_gain_operator(dyn, g_cRF, g_surround)
    rates = get_response_offline(dyn, probes, M)[CRF_SLICE]
    if return_z_prime:
        return rates, np.linalg.solve(np.eye(probes.shape[0]) + M, probes)   # Eq. z_prime
    return rates


def seed_dynamics(tunings, stim_gen, seed):
    '''
    V1Dynamics_Surround on a frame drawn with seed: a greedy Mercedes frame (frame.Frame
    'mercedes', N_RF x SEED_FRAME_K, the construction and size of FRAME_PATH's frame), with
    np.random seeded with seed just for the frame. Then set up exactly like the main script:
    theta_t calibrated from TARGET_COV_PATH (it depends on the frame), noise configured (NOISE,
    theta_t offset included), the surround's baseline signal settled, and SURROUND_DELAY set.

    Returns (dyn, noise_cfg or None, surround_msg_baseline).
    '''
    np.random.seed(seed)
    seed_frame = frame_builder.Frame(dim=N_RF, frame_type='mercedes', K=SEED_FRAME_K)
    dyn = V1Dynamics_Surround(tunings, seed_frame, dt=DT, N_RF=N_RF, N_SETS=N_SETS,
                              target_covariance_path=TARGET_COV_PATH, gains_nonneg=True)
    dyn.calibrate_theta_t(C_zz_uniform=dyn.uniform_target_covariance, uniform_target=True)
    noise_cfg = None
    if NOISE is not None:
        noise_cfg = configure_noise(dyn, stim_gen, NOISE)
        noise_cfg['bin_ms'] = NOISE.get('bin_ms', 1.0)
    flat = stim_gen.oriented_drive(0.0, 0.0, 'no adaptation')
    surround_msg_baseline = settled_surround_msg(dyn, flat, BASELINE_SETTLE_STEPS)
    dyn.set_surround_delay(SURROUND_DELAY)
    return dyn, noise_cfg, surround_msg_baseline


def multi_seed_tuning(tunings, stim_gen, seeds, probe_rad):
    '''
    For each seed, builds the dynamics on a frame drawn with that seed (seed_dynamics); then, for
    each condition of SIZE_CONDS, adapts from zero (run_adaptation_phase) with np.random (the
    stimulus ensemble) and the noise generator both seeded with seed (so the stimuli don't depend
    on the frame draw), and keeps
    - 'steady': offline cRF tuning curves at probe_rad (offline_tuning_curves, final gains frozen)
    - 'stream': in-stream cRF tuning curves (tuning_curves: 2nd half of the run, at the
      num_angles presented orientations), as firing rates
    - 'n_active': number of gains > 1e-3 in each region that received the ensemble
    - 'g_cRF', 'g_surround': final gains (K,)
    - 'z_prime_min': min over neurons and probes of z' (offline validity needs z' >= 0) and
      'z_prime_n_neg': number of negative z' entries among the cRF neurons.
    The noise generator is re-seeded per run with the Fano factor configure_noise set. Only these
    summaries are kept between runs (each run's history is ~0.5 GB).

    Returns ({cond: {'steady': (S, N_RF, n_probes), 'stream': (S, N_RF, num_angles),
    'n_active': (S,), 'g_cRF', 'g_surround': (S, K), 'z_prime_min', 'z_prime_n_neg': (S,)}},
    {'W': (S, N_RF, K) frames, 'theta_t': (S, K)}).
    '''
    conds = [c for pair in SIZE_CONDS.values() for c in pair]
    out = {c: dict(steady=[], stream=[], n_active=[], g_cRF=[], g_surround=[], z_prime_min=[],
                   z_prime_n_neg=[]) for c in conds}
    frames = dict(W=[], theta_t=[])
    for seed in seeds:
        print(f"  seed {seed}")
        dyn, noise_cfg, surround_msg_baseline = seed_dynamics(tunings, stim_gen, seed)
        frames['W'].append(dyn.frame.W.copy())
        frames['theta_t'].append(dyn.theta_t.copy())
        for cond in conds:
            np.random.seed(seed)
            if noise_cfg is not None:
                reseed_noise(dyn, noise_cfg, seed)
            history = {}
            g_cRF, g_surround = run_adaptation_phase(dyn, stim_gen, cond, surround_msg_baseline,
                                                     history=history)[:2]
            run = history.pop(cond)
            rate, _, _ = tuning_curves(run['y_hist'], run['centers'], stim_gen.num_angles)
            out[cond]['stream'].append(rate[CRF_SLICE])
            steady, z_prime = offline_tuning_curves(dyn, stim_gen, cond, g_cRF, g_surround, probe_rad,
                                                    return_z_prime=True)
            out[cond]['steady'].append(steady)
            out[cond]['g_cRF'].append(g_cRF)
            out[cond]['g_surround'].append(g_surround)
            out[cond]['z_prime_min'].append(z_prime.min())
            out[cond]['z_prime_n_neg'].append(int(np.sum(z_prime[CRF_SLICE] < 0)))
            if z_prime.min() < 0:
                print(f"  WARNING: [{cond}] seed {seed}: {int(np.sum(z_prime[CRF_SLICE] < 0))} negative "
                      f"cRF z' entries (min z' over all neurons {z_prime.min():.3g}); the offline "
                      f"fixed point is not exact there")
            g = np.concatenate([g_cRF, g_surround]) if ADAPT_LOCATION_FOR_COND[cond] == 'adapt CRF and surround' else g_cRF
            out[cond]['n_active'].append(int(np.sum(g > 1e-3)))
            del run, history
    return ({c: {k: np.array(v) for k, v in d.items()} for c, d in out.items()},
            {k: np.array(v) for k, v in frames.items()})


def tuning_summary(curves_uniform, curves_biased, angles_deg, adaptor_deg, neuron_preferences):
    '''
    Across-seed summary of one (size, readout) column. curves_*: (S, N_RF, n_angles) firing rates
    sampled at angles_deg (absolute, over [0, 180), no repeated endpoint).
    - norm: each seed's biased curves divided by the same seed's per-neuron uniform-adapted peak
      (bin_by_preference order of neuron_preferences), mean and SEM (ddof=1) across seeds, on angles relative to the
      adaptor sorted ascending ('x').
    - shift: preferred-orientation shift (Gaussian fits, fit_gaussian_tuning) biased - uniform,
      wrapped to +-90 deg, mean and SEM across seeds; 'pref' is each neuron's uniform-adapted
      preference relative to the adaptor (circular mean across seeds).
    '''
    S = curves_uniform.shape[0]
    rel = wrap_deg(angles_deg - adaptor_deg)
    order = np.argsort(rel)
    norm = np.empty_like(curves_biased)
    pref_u = np.empty(curves_uniform.shape[:2])
    pref_b = np.empty_like(pref_u)
    for s in range(S):
        bu = bin_by_preference(curves_uniform[s], neuron_preferences)
        bb = bin_by_preference(curves_biased[s], neuron_preferences)
        norm[s] = bb / (bu.max(axis=1, keepdims=True) + 1e-12)
        pref_u[s] = [fit_gaussian_tuning(c, angles_deg)[1] for c in bu]
        pref_b[s] = [fit_gaussian_tuning(c, angles_deg)[1] for c in bb]
    shift = wrap_deg(pref_b - pref_u)
    pref_rel = wrap_deg(np.degrees(np.angle(np.exp(2j * np.radians(pref_u - adaptor_deg)).mean(axis=0))) / 2)
    sem = lambda a: a.std(axis=0, ddof=1) / np.sqrt(S) if S > 1 else np.zeros(a.shape[1:])
    return dict(x=rel[order], norm=norm[..., order], norm_mean=norm.mean(axis=0)[:, order],
                norm_sem=sem(norm)[:, order], pref=pref_rel, shift=shift,
                shift_mean=shift.mean(axis=0), shift_sem=sem(shift))


# Tuning-curve figure columns: (adaptor size, readout, title). Small adaptors are read at steady
# state (frozen gains), large adaptors during adaptation.
TC_COLUMNS = (('small', 'steady', "cRF-only"),
              ('large', 'stream', "cRF and Surround"))
COLUMN_TITLE_SIZE = 24


def plot_tuning_figure(tc_stats, adaptor_deg, n_angles):
    '''
    Ensemble histograms (column 1: uniform on top, biased below) and, for each column of
    TC_COLUMNS, the biased-adapted tuning curves normalized to the uniform-adapted peaks (top) and
    the tuning shifts (bottom), mean +- SEM across seeds (tc_stats[size, readout]: tuning_summary).
    The histograms show each ensemble's exact distribution (minimal_ensemble): equal bins for
    the uniform ensemble, equal non-adaptor bins for the biased one. Returns the figure.
    '''
    N_BINS = n_angles
    # Orientations of each ensemble's minimal stimulus set, relative to the adaptor. num_angles is
    # odd and the adaptor is one of the presented angles, so they land exactly on the centers of
    # N_BINS equal bins spanning [-90, 90].
    rel = lambda idx: wrap_deg(idx * 180.0 / n_angles - adaptor_deg)
    uni_angles_rel  = rel(minimal_ensemble(UNIFORM_COND, n_angles)[1])
    bias_angles_rel = rel(minimal_ensemble(BIASED_COND, n_angles)[1])
    bins_hist = np.linspace(-90, 90, N_BINS + 1)
    weights_uni  = np.ones_like(uni_angles_rel)  / len(uni_angles_rel)
    weights_bias = np.ones_like(bias_angles_rel) / len(bias_angles_rel)

    blue_colors = plt.cm.Blues(np.linspace(0.2, 1.0, N_BINS))

    fig_tc, axes_tc = plt.subplots(2, 3, figsize=(13.5, 7.5))
    ax_uni_hist, ax_bias_hist = axes_tc[:, 0]

    ax_uni_hist.hist(uni_angles_rel, bins=bins_hist, weights=weights_uni, color='black', rwidth=0.9)
    ax_bias_hist.hist(bias_angles_rel, bins=bins_hist, weights=weights_bias, color='black', rwidth=0.9)
    # Shared y-scale so the two ensembles' probabilities are directly comparable
    hist_ymax = max(ax_uni_hist.get_ylim()[1], ax_bias_hist.get_ylim()[1])
    for ax in (ax_uni_hist, ax_bias_hist):
        ax.set_ylim(0, hist_ymax)
        ax.set_yticks([])
        ax.spines['left'].set_visible(False)

    def column_title(ax, text):
        '''Bold column title above the panel letter (axes titles hold the letters).'''
        ax.text(0.5, 1.2, text, transform=ax.transAxes, ha='center', va='bottom',
                fontsize=COLUMN_TITLE_SIZE, fontweight='bold')

    column_title(ax_uni_hist, "Ensembles")

    for j, (size, readout, title) in enumerate(TC_COLUMNS, start=1):
        st = tc_stats[size, readout]
        ax_tc, ax_sh = axes_tc[:, j]
        marker = 'o' if readout == 'stream' else None   # in-stream curves exist only at the presented orientations
        for i in range(N_BINS):
            m, e = st['norm_mean'][i], st['norm_sem'][i]
            ax_tc.fill_between(st['x'], m - e, m + e, color=blue_colors[i], alpha=0.3, linewidth=0)
            ax_tc.plot(st['x'], m, color=blue_colors[i], linewidth=2.0, marker=marker, markersize=3)
        column_title(ax_tc, title)

        order = np.argsort(st['pref'])   # connect neighbours in preference order
        ax_sh.plot(st['pref'][order], st['shift_mean'][order],
                   color='lightblue', linestyle=':', linewidth=2.0, zorder=2)
        ax_sh.errorbar(st['pref'], st['shift_mean'], yerr=st['shift_sem'], fmt='o', color='navy',
                       markersize=7, elinewidth=1.5, capsize=3, zorder=3)
        ax_sh.set_xlabel("Neuron preference (°)", fontsize=18)

    # Shared y-scale within each row of curves, so the columns are directly comparable
    for row in (0, 1):
        lims = np.array([axes_tc[row, j].get_ylim() for j in (1, 2)])
        lo, hi = lims[:, 0].min(), lims[:, 1].max()
        for j in (1, 2):
            axes_tc[row, j].set_ylim(lo, hi)
            if row == 0:
                axes_tc[row, j].set_yticks([0, 1])
            else:
                axes_tc[row, j].locator_params(axis='y', nbins=3)
    axes_tc[0, 1].set_ylabel("Norm. response", fontsize=18)
    axes_tc[1, 1].set_ylabel("$\\Delta$ tuning\npreference", fontsize=18)

    for ax in list(axes_tc[:, 0]) + list(axes_tc[0, 1:]):
        ax.set_xlabel("Stimulus (°)", fontsize=18)
    for ax in axes_tc.ravel():
        ax.set_xlim(-90, 90)
        ax.set_xticks([-90, 0, 90])
        ax.grid(False)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.tick_params(axis='both', labelsize=16)
    for ax in axes_tc[:, 1:].ravel():
        ax.spines['left'].set_linewidth(1.8)
        ax.spines['bottom'].set_linewidth(1.8)
        ax.tick_params(axis='both', width=1.8, length=5)
    panel_letters(fig_tc, axes_tc.ravel(), 'abcdef',
                  x=(-0.04, -0.2, -0.2, -0.04, -0.2, -0.2))   # histograms have no y-axis
    fig_tc.tight_layout()
    return fig_tc


# Panel letters as in the paper figures of figures/ (_style.panel_letters): "a)", "b)", ... (not
# bold) italic Times New Roman (Liberation Serif where it is not installed), LETTER_SIZE pt on a figure of
# the double-column width (183 mm). The figures here are drawn wider, so the size scales with the
# figure width to print at the same size.
LETTER_SIZE = 14


def first_available_font(families):
    '''First installed family of a preference list (as paper.mplstyle's font.sans-serif resolves),
    so that missing ones (e.g. Arial on Linux) don't raise a warning at every draw.'''
    from matplotlib import font_manager
    installed = {f.name for f in font_manager.fontManager.ttflist}
    return next((f for f in families if f in installed), 'sans-serif')


LETTER_FONT = first_available_font(['Times New Roman', 'Liberation Serif', 'DejaVu Serif'])


def panel_letters(fig, axes, letters, x=-0.2):
    '''Letters "a)", "b)", ... at the top left of each axes (left-aligned axes titles); x (axes
    fraction) is one offset for all axes or one per axes.'''
    size = LETTER_SIZE * fig.get_figwidth() / (183 / 25.4)
    xs = np.broadcast_to(x, len(axes))
    for ax, letter, xi in zip(axes, letters, xs):
        ax.set_title(f'{letter})', loc='left', x=xi, fontsize=size, fontweight='normal', fontstyle='italic',
                     fontfamily=LETTER_FONT, pad=4)


if __name__ == "__main__":
    import json, subprocess, datetime
    if '--replot' in sys.argv:
        # Redraw the tuning-curve figure from the saved multi-seed results (no simulation)
        saved = np.load(os.path.join(RESULTS_DIR, "multi_seed_tuning.npz"))
        prefs = np.radians(saved['neuron_preferences_deg'])
        tc_stats = {}
        for size, readout, _ in TC_COLUMNS:
            cond_u, cond_b = SIZE_CONDS[size]
            angles = saved['probe_deg'] if readout == 'steady' else saved['stream_deg']
            tc_stats[size, readout] = tuning_summary(saved[f'{cond_u}|{readout}'], saved[f'{cond_b}|{readout}'],
                                                     angles, float(saved['adaptor_deg']), prefs)
        plot_tuning_figure(tc_stats, float(saved['adaptor_deg']), len(saved['stream_deg']))
        finish_figures('adapt_ensembles_replot')
        sys.exit(0)
    # Code version this run uses, read at start (the tree can change while it runs)
    GIT_COMMIT = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True,
                                cwd=REPO_ROOT).stdout.strip()
    GIT_DIRTY = bool(subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'],
                                    capture_output=True, text=True, cwd=REPO_ROOT).stdout.strip())
    np.random.seed(STIMULUS_SEED)

    print("Initializing tunings, frame, and dynamics...")
    tunings = V1Tunings(N=N_RF)
    frame   = Frame(csv_path=FRAME_PATH)
    dyn     = V1Dynamics_Surround(tunings, frame, dt=DT, N_RF=N_RF, N_SETS=N_SETS,
                                   target_covariance_path=TARGET_COV_PATH, gains_nonneg=True)

    stim_gen = StimulusGenerator(N_RF=N_RF, N_SETS=N_SETS, num_angles=N_RF,
                                  stream_length=ADAPTATION_STEPS,
                                  tuning_width=TUNING_WIDTH, contrast=ENSEMBLE_CONTRAST)
    n_angles = stim_gen.num_angles
    adaptor_idx = n_angles // 2                      # matches generate_surround_ensembles' own adaptor
    adaptor_deg = np.degrees(stim_gen.theta_inputs[adaptor_idx])
    stim_deg = np.degrees(stim_gen.theta_inputs)     # orientations the tuning curves are sampled at
    K = dyn.frame.K

    print("Calibrating theta_t from the uniform target covariance...")
    # Target rescaled to the cRF's response scale under the uniform ensemble's routing (see
    # crf_response_scale); also the target of the 2nd-order equalization below.
    kappa = crf_response_scale(dyn, ADAPT_LOCATION_FOR_COND[UNIFORM_COND])
    target_cov = dyn.uniform_target_covariance #* kappa
    print(f"  kappa = {kappa:.4f} (cRF response power, "
          f"'{ADAPT_LOCATION_FOR_COND[UNIFORM_COND]}' vs 'adapt CRF only')")
    dyn.calibrate_theta_t(C_zz_uniform=target_cov, uniform_target=True)
    noise_cfg = None
    if NOISE is not None:
        noise_cfg = configure_noise(dyn, stim_gen, NOISE)
        noise_cfg['bin_ms'] = NOISE.get('bin_ms', 1.0)   # for re-seeding per run in multi_seed_tuning

    print("Settling the surround's non-adapting normalization signal (no delay)...")
    flat = stim_gen.oriented_drive(0.0, 0.0, 'no adaptation')   # blank screen: the fixed baseline everywhere
    surround_msg_baseline = settled_surround_msg(dyn, flat, BASELINE_SETTLE_STEPS)
    dyn.set_surround_delay(SURROUND_DELAY)
    if dyn.n_lag >= ADAPTATION_STEPS:
        print(f"  NOTE: surround_delay ({SURROUND_DELAY:g}ms) >= run length ({ADAPTATION_DURATION:g}ms): "
              f"the cRF only ever sees this baseline surround signal.")

    print(f"Running adaptation phase (surround_delay={SURROUND_DELAY:g}ms)...")
    final_gains = {}
    for cond in (UNIFORM_COND, BIASED_COND):
        print(f"  Adapting: {CONDITION_LABEL[cond]}")
        final_gains[cond] = run_adaptation_phase(dyn, stim_gen, cond, surround_msg_baseline=surround_msg_baseline)

    # ==========================================================================
    # Diagnostic: theoretical optimal g_cRF (Analytic_responses.get_optimal_gains_target) for the
    # same stimulus stream and target covariance, vs. the network's final g_cRF.
    # ==========================================================================
    print("Computing theoretical optimal gains for comparison against the simulated network...")
    AR.N_matrix = tunings.N_matrix   # single-RF (N_RF, N_RF) pooling matrix, as get_optimal_gains_target expects
    AR.sigma = dyn.sigma             # match the live model's sigma, not Analytic_responses.py's default

    frozen_g_cRF, _, _, _, _, _, (gain_check_stream, _) = final_gains[BIASED_COND]
    stimuli_for_theory = gain_check_stream[:N_RF, :].T   # (T, N_RF) - cRF block only, matches frame.W's shape
    g_optimal_cRF = AR.get_optimal_gains_target(
        stimuli_for_theory, dyn.frame.W, target_covariance=dyn.uniform_target_covariance)

    # ==========================================================================
    # Subset of g_cRF vs. time step - checks that the gains settle during adaptation.
    # ==========================================================================
    print("Plotting gain-settling time course...")
    g_cRF_hist = SIM_HISTORY[GAIN_TIMECOURSE_COND]['g_cRF_hist']   # (K, n_steps)
    n_steps_gain = g_cRF_hist.shape[1]
    gain_subset_idx = np.linspace(0, K - 1, 5).astype(int)
    time_steps = np.arange(n_steps_gain)
    subset_colors = ['#800020', '#002060', '#228B22', '#B35900', '#4B0082']

    fig_gopt, ax_gopt = plt.subplots(figsize=(9, 5))
    for i, gi in enumerate(gain_subset_idx):
        ax_gopt.plot(time_steps, g_cRF_hist[gi, :], color=subset_colors[i], linewidth=3.0)
    ax_gopt.set_ylabel("Gain subset", fontsize=18, fontweight='bold')
    ax_gopt.set_xlabel("Time step", fontsize=18, fontweight='bold')
    ax_gopt.tick_params(axis='both', width=2.5, length=6, labelsize=14)
    ax_gopt.grid(False)
    ax_gopt.spines['top'].set_visible(False)
    ax_gopt.spines['right'].set_visible(False)
    ax_gopt.spines['left'].set_linewidth(2.5)
    ax_gopt.spines['bottom'].set_linewidth(2.5)
    fig_gopt.tight_layout()

    # ==========================================================================
    # Diagnostic: covariance of the input stimuli vs. the factorization each gain vector implies.
    # (I + W diag(g) W.T)^-1 maps input to the whitened response; for gains optimal for this
    # stimulus covariance it should resemble it.
    # ==========================================================================
    print("Plotting stimulus covariance vs. gain-implied factorizations...")
    stimulus_covariance = np.cov(stimuli_for_theory, rowvar=False)   # (N_RF, N_RF)

    I_N = np.eye(N_RF)
    M_opt_inv = np.linalg.inv(I_N + dyn.frame.W @ np.diag(g_optimal_cRF) @ dyn.frame.W.T)
    M_frozen_inv = np.linalg.inv(I_N + dyn.frame.W @ np.diag(frozen_g_cRF) @ dyn.frame.W.T)

    fig_fact, axes_fact = plt.subplots(1, 3, figsize=(15, 5))
    for ax, mat, title in zip(axes_fact,
                               [stimulus_covariance, M_opt_inv, M_frozen_inv],
                               ["Cov(input stimuli)",
                                r"$(I + W\,\mathrm{diag}(g_{opt,target})\,W^T)^{-1}$",
                                r"$(I + W\,\mathrm{diag}(g_{frozen})\,W^T)^{-1}$"]):
        # Each panel auto-scaled to its own min/max - the matrices can differ by orders of magnitude.
        im = ax.imshow(mat, cmap='viridis', aspect='auto')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title(title, fontsize=13, fontweight='bold')
        ax.set_xlabel("cRF neuron index", fontsize=11, fontweight='bold')
        ax.set_ylabel("cRF neuron index", fontsize=11, fontweight='bold')
        for spine in ax.spines.values():
            spine.set_edgecolor('black')
            spine.set_linewidth(2.0)
    fig_fact.suptitle(f"Stimulus covariance vs. gain-implied factorizations ({CONDITION_LABEL[BIASED_COND]})",
                       fontsize=14, fontweight='bold')
    fig_fact.tight_layout()

    uniform = SIM_HISTORY[UNIFORM_COND]
    biased  = SIM_HISTORY[BIASED_COND]
    n_steps = biased['y_hist'].shape[1]

    # ==========================================================================
    # Ensemble histograms (each ensemble's exact distribution) and, across SEEDS, biased-adapted
    # cRF tuning curves normalized to the uniform-adapted peaks plus tuning shifts, for small
    # adaptors (steady-state) and large adaptors (during adaptation). All
    # orientation axes are relative to the adaptor.
    # ==========================================================================
    x_axis = np.linspace(-90, 90, 361)   # orientations relative to the adaptor (0.5 deg spacing)

    # Offline tuning curves: closed-form fixed point (get_response_offline) with each run's final
    # gains frozen, probed at every orientation of x_axis (0.5 deg spacing). Probes are routed and
    # scaled like that condition's ensemble.
    def offline_tuning(cond):
        g_cRF, g_surround = final_gains[cond][:2]
        return offline_tuning_curves(dyn, stim_gen, cond, g_cRF, g_surround, np.radians(x_axis + adaptor_deg))

    offline_uniform = offline_tuning(UNIFORM_COND)   # (N_RF, len(x_axis)), cRF neurons in order
    offline_biased  = offline_tuning(BIASED_COND)

    print(f"Adapting across seeds {list(SEEDS)} (per-seed frame; small and large adaptors, uniform and biased)...")
    # The last x_axis point repeats the first orientation (+-90 deg), so it is left out of the
    # seeds' probes and fits.
    fit_deg = (x_axis[:-1] + adaptor_deg) % 180
    seed_runs, seed_frames = multi_seed_tuning(tunings, stim_gen, SEEDS, np.radians(fit_deg))
    tc_stats = {}
    for size, readout, _ in TC_COLUMNS:
        cond_u, cond_b = SIZE_CONDS[size]
        angles = fit_deg if readout == 'steady' else stim_deg
        tc_stats[size, readout] = tuning_summary(seed_runs[cond_u][readout], seed_runs[cond_b][readout],
                                                 angles, adaptor_deg, tunings.theta)
        st = tc_stats[size, readout]
        at = np.argmin(np.abs(st['pref']))   # neuron preferring the adaptor
        x0 = np.argmin(np.abs(st['x']))      # the adaptor's orientation
        print(f"  {size}, {readout}: adaptor-preferring neuron at the adaptor "
              f"{st['norm_mean'][at, x0]:.3f} +- {st['norm_sem'][at, x0]:.3f}; tuning shifts (deg) "
              + ", ".join(f"{m:+.2f}+-{e:.2f}" for m, e in
                          zip(st['shift_mean'][np.argsort(st['pref'])], st['shift_sem'][np.argsort(st['pref'])])))
    for cond, d in seed_runs.items():
        print(f"  [{cond}] active gains across seeds: {d['n_active'].mean():.1f} +- {d['n_active'].std(ddof=1) if len(d['n_active']) > 1 else 0:.1f}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    np.savez(os.path.join(RESULTS_DIR, "multi_seed_tuning.npz"),
             seeds=np.array(list(SEEDS)), probe_deg=fit_deg, stream_deg=stim_deg, adaptor_deg=adaptor_deg,
             neuron_preferences_deg=np.degrees(tunings.theta),
             frame_W=seed_frames['W'], theta_t=seed_frames['theta_t'],
             **{f"{cond}|{key}": val for cond, d in seed_runs.items() for key, val in d.items()})
    with open(os.path.join(RESULTS_DIR, "multi_seed_tuning.json"), "w") as f:
        json.dump(dict(
            git_commit=GIT_COMMIT, git_dirty=GIT_DIRTY,
            date=datetime.datetime.now().isoformat(timespec='seconds'), seeds=list(SEEDS),
            size_conds=SIZE_CONDS, routing={c: ADAPT_LOCATION_FOR_COND[c] for p in SIZE_CONDS.values() for c in p},
            dt=DT, adaptation_duration_ms=ADAPTATION_DURATION, stimulus_duration_ms=STIMULUS_DURATION,
            surround_delay_ms=SURROUND_DELAY, symmetric_delay=dyn.symmetric_delay, ensemble_contrast=ENSEMBLE_CONTRAST, probe_contrast=PROBE_CONTRAST,
            tuning_width=TUNING_WIDTH,
            frame=f"per seed: frame.Frame(dim={N_RF}, frame_type='mercedes', K={SEED_FRAME_K}) after np.random.seed(seed)",
            target_cov=os.path.basename(TARGET_COV_PATH), noise=NOISE), f, indent=2)
    print(f"  saved {os.path.join(RESULTS_DIR, 'multi_seed_tuning.npz')} (+ .json)")

    print("Plotting ensemble histograms and tuning curves...")
    fig_tc = plot_tuning_figure(tc_stats, adaptor_deg, n_angles)

    # ==========================================================================
    # Biased adaptation over time: input covariance | tuning repulsion | 1st- and 2nd-order
    # equalization. The input covariance uses the biased ensemble's minimal stimulus set; the
    # 1st- and 2nd-order equalization use the responses actually produced (at each presentation's
    # last timestep) in consecutive STATS_WINDOW-ms windows of the biased run.
    # ==========================================================================
    print("Plotting biased-adaptation time course...")
    ens_stimuli, _ = minimal_ensemble(BIASED_COND, n_angles)
    input_cov = np.cov(ens_stimuli[CRF_SLICE], bias=True)   # exact ensemble covariance (ddof=0)

    # Tuning repulsion from the offline tuning curves: shift of each cRF neuron's preferred
    # orientation (Gaussian fit on the orientation circle) after biased adaptation from its
    # preference after uniform adaptation, wrapped to +-90 deg. The last x_axis point repeats the
    # first orientation (+-90 deg), so it is left out of the fits (fit_deg).

    def offline_preferences_deg(curves):
        return np.array([fit_gaussian_tuning(curve[:-1], fit_deg)[1] for curve in curves])

    pref_uniform_deg = offline_preferences_deg(offline_uniform)
    pref_uniform_rel = (pref_uniform_deg - adaptor_deg + 90) % 180 - 90
    sort_shift = np.argsort(pref_uniform_rel)   # connect neighbours in preference order
    shift = (offline_preferences_deg(offline_biased) - pref_uniform_deg + 90) % 180 - 90
    print("  offline tuning shifts (deg), neurons in preference order: "
          + ", ".join(f"{v:+.2f}" for v in shift[sort_shift]))

    # One point per window [t - STATS_WINDOW_STEPS, t) of the biased run, plotted at t (timesteps).
    windows = [(t0, t0 + STATS_WINDOW_STEPS) for t0 in range(0, n_steps - STATS_WINDOW_STEPS + 1, STATS_WINDOW_STEPS)]
    times = [t_stop for _, t_stop in windows]
    eq1 = [first_order_equalization(biased['y_hist'], w) for w in windows]
    eq2 = [second_order_equalization(biased['y_hist'], w, target_cov) for w in windows]
    for t, e1, e2 in zip(times, eq1, eq2):
        print(f"  t={t}: 1st-order equalization = {e1:.4f}, 2nd-order (operator distance) = {e2:.4g}")

    fig_eq, (ax_cov_in, ax_shift, ax_eq1, ax_eq2) = plt.subplots(1, 4, figsize=(17.5, 3.75))

    ax_cov_in.imshow(input_cov, cmap='viridis')
    ax_cov_in.set_xticks([])
    ax_cov_in.set_yticks([])
    ax_cov_in.set_xlabel("Neurons", fontsize=18)
    ax_cov_in.set_ylabel("Neurons", fontsize=18)
    ax_cov_in.set_title("Input covariance", fontsize=16)

    ax_shift.plot(pref_uniform_rel[sort_shift], shift[sort_shift],
                  color='lightblue', linestyle=':', linewidth=2.0, zorder=2)
    ax_shift.scatter(pref_uniform_rel, shift, color='navy', s=50, zorder=3)
    ax_shift.set_xlim(-90, 90)
    ax_shift.set_xticks([-90, 0, 90])
    ax_shift.locator_params(axis='y', nbins=3)
    ax_shift.set_xlabel("Neuron preference (°)", fontsize=18)
    ax_shift.set_ylabel(r"$\Delta\theta$ (°)", fontsize=18)
    ax_shift.set_title("Tuning repulsion", fontsize=16)

    for ax, values, ylabel, title in (
            (ax_eq1, eq1, r"$\|\hat{r} - \mathbf{1}\|_2$", "1st-order equalization"),
            (ax_eq2, eq2, r"$\lambda_{max}(C_{resp} - C_{target})$", "2nd-order equalization")):
        ax.axhline(0, color='gray', linestyle='--', linewidth=1.0, zorder=1)
        ax.plot(times, values, color='lightgray', linestyle=':', linewidth=2.0, zorder=2)
        ax.scatter(times, values, color='black', s=60, zorder=3)
        ax.set_xticks(times, labels=[f"{t // 1000}k" for t in times])
        ax.margins(x=0.15)
        ax.locator_params(axis='y', nbins=4)
        ax.set_xlabel("Time step", fontsize=18)
        ax.set_ylabel(ylabel, fontsize=16)
        ax.set_title(title, fontsize=16)

    for ax in (ax_shift, ax_eq1, ax_eq2):
        ax.grid(False)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_linewidth(1.8)
        ax.spines['bottom'].set_linewidth(1.8)
        ax.tick_params(axis='both', labelsize=16, width=1.8, length=5)
    panel_letters(fig_eq, (ax_cov_in, ax_shift, ax_eq1, ax_eq2), 'ghij')
    fig_eq.tight_layout()

    finish_figures('adapt_ensembles')
