"""
power_law.py (formerly Dario_plots.py)

Power law of adaptation (Tring, Dipoppa & Ringach 2023 [CITATION NEEDED]) and its breakdown under
normalization, for the power-law-breakdown section. Six von Mises orientation environments
(ENVIRONMENTS, folded mod pi; A-C are the three of the original Fig. 4). Writes
results/power_law/power_law.npz and params.json, then draws two figures from them:

Figure 1 (figures/fig_power_law_circuit.py): the power law produced by adaptation in the circuit.
  a  the six environments
  b  covariance homeostasis: V1Dynamics_Surround (default noise, raised targets) adapted to each
     environment for ADAPTATION_DURATION with small gratings at ADAPT_CONTRAST, then probed with large
     gratings at PROBE_CONTRAST (gains frozen, closed-form fixed point); magnitude ||floor(y)^2||
  c  firing-rate homeostasis (floor(y)^2 equalized at theta = RATE_HOMEOSTASIS_THETA m0, W_yv = I):
     converged state of the averaged gain dynamics, solved by power_law_equalization.py (single RF,
     contrast 0.8, noise-free); magnitude ||floor(y)^2||
Figure 2 (figures/fig_power_law_breakdown.py): an exact power law in the firing rates, passed through
  normalization, closed form (docs/power_law_normalization.md). Adaptation scales the effective drive
  (membrane potential) to A = C p^(B/2), B = NORMATIVE_BETA (rarest probe unadapted), so the rates
  floor(y)^2 follow p^B before normalization. The large test stimulus covers N_SETS RFs; the adaptor
  covers k of them, so a fraction k / N_SETS of the principal neurons in the normalization pool is
  adapted ("% adapted"). Steady state: y = z' / sqrt(sigma^2 + (N_SETS - k) A0^2 + k A^2), A0 the
  unadapted drive magnitude; every plot and metric uses R = ||floor(y)^2|| of the cRF rates.
  Row 1: k / N_SETS = ADAPTED_SHARES at PROBE_CONTRAST. Row 2: largest adaptor (k = N_SETS) at
  CONTRAST_SERIES (adaptation and test at the same contrast). Saved to results/power_law/breakdown.npz.

Figure 2 variants (figures/fig_power_law_breakdown_variants.py): the same closed form for a large
  test stimulus and for a test stimulus the same size as the adaptor (only the k adapted RFs in the
  pool, so 100% adapted), each at VARIANT_CONTRASTS, for the adaptor sizes of row 1. Saved to
  results/power_law/breakdown_variants.npz. Both closed-form outputs also have a .json record.

Run from ORGaNICs_Whitening/:
    python analysis/power_law.py            # simulate (6 x ADAPTATION_DURATION), save, draw
    python analysis/power_law.py --closed-form  # Figure 2 and its variants only (seconds)
    python analysis/power_law.py --smoke    # 300-ms adaptation, saved to results/power_law_smoke/
    python analysis/power_law.py --plot     # redraw from the saved results

Figure 3 (Dario_fig3, not run by default): contrast response functions after adaptation to
low/medium/high contrast ensembles.
"""

import argparse
import datetime
import itertools
import json
import os
import sys
import time

for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_var, '2')   # do not use every core
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy.linalg import block_diag
from scipy.special import i0
from tunings import V1Tunings
from stimuli import StimulusGenerator
from simulation import Frame, V1Dynamics_Surround
from response_tools import (get_response_offline, to_steps, configure_noise, selected_noise, noise_tag,
                            start_surround_delay, SURROUND_DELAY)

# ---- Durations (ms, the units of the model's time constants) ----
DT = 0.1                       # simulation time step
# Length of every adaptation stream: several tau_g (1000 ms in V1Dynamics_Surround) so the gains
# converge
ADAPTATION_DURATION = 4200.0
STIMULUS_DURATION = 30.0        # time each stimulus in an adaptation stream is held for

# ---- The same durations in timesteps ----
ADAPTATION_STEPS = to_steps(ADAPTATION_DURATION, DT, 'ADAPTATION_DURATION')
STIMULUS_STEPS = to_steps(STIMULUS_DURATION, DT, 'STIMULUS_DURATION')

# ---- Parameters ----
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_RF = 13                      # Number of primary neurons per receptive field
N_SETS = 6                     # 1 classical RF (cRF) + 5 surround sets
FRAME_PATH = os.path.join(REPO_ROOT, "data/frames/N13_mercedes_K182_Frame.csv")
TARGET_COV_PATH = os.path.join(REPO_ROOT, "data/target_covs/uniform_target_covariance_mid_c.csv")

# Noise (response_tools.configure_noise; default: Poisson noise in the adaptation current j with
# theta_t raised by 0.625 x the noise offset; ORGANICS_NOISE=pal for Pal et al.'s noise, none for the
# noise-free model).
NOISE = selected_noise()
STIMULUS_SEED = 0               # seeds the random stimulus ensembles (np.random)
ADAPT_LOC = 'adapt CRF only'   # no spatial cRF/surround distinction in these experiments
ADAPT_CONTRAST = 1.0
PROBE_CONTRAST = 0.8
# Orientation environments, von Mises (folded mod pi) with peaks every 30 deg and one width each:
# name -> (peak orientation in degrees, concentration kappa). A-C are the original Fig. 4
# environments, kept as ENVIRONMENTS_ABC for power_law_equalization.py / power_law_normalization.py.
ENVIRONMENTS = {'A': (30.0, 6.0), 'B': (90.0, 3.0), 'C': (150.0, 1.5),
                'D': (0.0, 8.0), 'E': (60.0, 1.0), 'F': (120.0, 4.5)}
ENVIRONMENTS_ABC = {k: ENVIRONMENTS[k] for k in 'ABC'}
PAIRS = list(itertools.combinations(ENVIRONMENTS, 2))   # environment pairs (X, Y) of the power-law test
RATE_HOMEOSTASIS_THETA = 0.3   # firing-rate homeostasis target, theta / m0 (m0: unadapted mean rate, uniform env)
NORMATIVE_BETA = -0.25         # Figure 2: exponent B of the power law in the firing rates floor(y)^2 before
                               # normalization; the drive (membrane potential) carries B / 2
ADAPTED_SHARES = (0.2, 0.4, 0.6, 0.8, 1.0)    # Figure 2 row 1: fraction k / N_SETS of the pool's principal
                                              # neurons (RFs covered by the large test) that were adapted
SCATTER_SHARES = (0.2, 0.6, 1.0)              # low / medium / high (row 1, scatter panel)
CONTRAST_SERIES = (0.05, 0.1, 0.2, 0.4, 0.8)  # Figure 2 row 2: contrasts, largest adaptor (k = N_SETS)
SCATTER_CONTRASTS = (0.05, 0.2, 0.8)          # low / medium / high (row 2, scatter panel)
SMOKE_DURATION = 300.0         # ms, adaptation length of --smoke runs
VARIANT_CONTRASTS = (0.8, 0.05)              # Figure 2 variants: adaptation = test contrast
VARIANT_TESTS = ('large', 'same')            # test covers all N_SETS RFs / the same RFs as the adaptor
RESULTS_DIR = os.path.join(REPO_ROOT, 'results', 'power_law' + noise_tag())

PROBE_RES = 13                 # probe orientations; keep a multiple of N_RF so probes land on neuron preferences
RATE_FLOOR = 1e-3              # responses below this (log10 = -3) are treated as zero (excluded from the log moments)
RESTRICTED_FIT_RANGE = 1.0     # the restricted power-law fit uses only points with |log10 P ratio| <= this


def offline_gain_operator(dyn, state):
    '''(N_TOTAL, N_TOTAL) block-diagonal M = W diag(g) W.T feeding get_response_offline's
    (I+M)^-1 fixed point, built from the frozen g_cRF/g_surround of a full
    V1Dynamics_Surround state - same cRF/surround block layout as frozen_derivatives'
    full_gain_feedback: the cRF block uses g_cRF, every surround block reuses g_surround.'''
    unpacked = dyn.unpack_state(state)
    W = dyn.frame.W
    M_cRF = W @ np.diag(unpacked['g_cRF']) @ W.T
    M_surround = W @ np.diag(unpacked['g_surround']) @ W.T
    return block_diag(M_cRF, *([M_surround] * (N_SETS - 1)))


def probe_responses(dyn, stim_gen, M, probe_angles, contrast):
    """
    cRF population response vectors (N_RF, n_probes) to full-field Gaussian probes
    (stim_gen.oriented_drive) at each of probe_angles, with gains frozen in M (from
    offline_gain_operator), settled via get_response_offline.
    """
    resp = np.zeros((N_RF, len(probe_angles)))
    for i, theta in enumerate(probe_angles):
        probe = stim_gen.oriented_drive(theta, contrast, 'adapt CRF and surround')
        resp[:, i] = get_response_offline(dyn, probe, M)[:N_RF]
    return resp


def von_mises_orientation_density(theta, center, kappa):
    '''Probability density over orientation [0, pi) of stimuli's von Mises environments:
    np.random.vonmises(center, kappa) is drawn on the full circle and then folded mod pi, so
    p(theta) = f(theta) + f(theta + pi) = cosh(kappa cos(theta - center)) / (pi I0(kappa)).'''
    return np.cosh(kappa * np.cos(theta - center)) / (np.pi * i0(kappa))


def fit_power_law(log_p_ratio, log_r_ratio):
    '''Least-squares line through the origin in log-log coordinates, i.e. the power law
    r_X/r_Y = (p_X/p_Y)^beta of Tring et al. (fit without intercept). Returns (beta, R^2).'''
    beta = np.sum(log_p_ratio * log_r_ratio) / np.sum(log_p_ratio ** 2)
    residual = log_r_ratio - beta * log_p_ratio
    r_squared = 1 - np.sum(residual ** 2) / np.sum((log_r_ratio - log_r_ratio.mean()) ** 2)
    return beta, r_squared


def calc_moments(responses):
    '''Calculates base-10 log mean and log variance of the data for comparison with Dario's results'''
    N = responses.shape[0]

    # Create a copy as floats to insert NaNs where responses are below RATE_FLOOR (incl. exact
    # zeros), so near-zero rates don't dominate the log moments
    r_masked = np.array(responses, dtype=float)
    r_masked[r_masked < RATE_FLOOR] = np.nan

    # Calculate base-10 log responses for entries above RATE_FLOOR
    log_r = np.log10(r_masked)

    mu = np.nanmean(log_r, axis=0)
    variance = np.nanvar(log_r, axis=0)

    return mu, variance


def Dario_fig3(dyn, stim_gen, surround_msg_baseline=0.0):
    '''Contrast response functions after adapting to low/medium/high contrast ensembles
    (orientation content unbiased throughout - only contrast is ensemble-biased).'''
    print(' ----------- FIGURE 3 -----------')

    print("\n--- Running Adaptation Stage ---")
    print("Adapting to high contrast stream...")
    dyn.run_simulation(stim_gen.generate_contrast_stream(peak_ln_contrast=0, adapt_location=ADAPT_LOC,
                                                         duration=STIMULUS_STEPS), surround_msg_baseline=surround_msg_baseline)
    state_hi = dyn.last_state

    print("Adapting to medium contrast stream...")
    dyn.run_simulation(stim_gen.generate_contrast_stream(peak_ln_contrast=-1.5, adapt_location=ADAPT_LOC,
                                                         duration=STIMULUS_STEPS), surround_msg_baseline=surround_msg_baseline)
    state_med = dyn.last_state

    print("Adapting to low contrast stream...")
    dyn.run_simulation(stim_gen.generate_contrast_stream(peak_ln_contrast=-3, adapt_location=ADAPT_LOC,
                                                         duration=STIMULUS_STEPS), surround_msg_baseline=surround_msg_baseline)
    state_lo = dyn.last_state

    probe_contrasts   = np.logspace(np.log10(0.04), np.log10(1.0), 20)
    probe_angles_fig3 = np.linspace(0, np.pi, PROBE_RES, endpoint=False)   # neuron preferences (see breakdown_section)

    conditions = [
        ('Low',    'green', state_lo),
        ('Medium', 'red',   state_med),
        ('High',   'black', state_hi),
    ]

    mu_curves  = {}
    var_curves = {}

    for label, color, state in conditions:
        M = offline_gain_operator(dyn, state)
        print(f"  Sweeping contrasts for {label} adapted state...")
        mus, vars_ = [], []
        for c in tqdm(probe_contrasts, desc=f"{label} contrast sweep", leave=True):
            resp = np.zeros((N_RF, PROBE_RES))
            for i, angle in enumerate(probe_angles_fig3):
                probe = stim_gen.oriented_drive(angle, c, 'adapt CRF and surround')
                y = get_response_offline(dyn, probe, M)
                resp[:, i] = y[:N_RF]
            _, mu_c, var_c = calc_moments(resp)
            mus.append(np.nanmean(mu_c))
            vars_.append(np.nanmean(var_c))
        mu_curves[label]  = np.array(mus)
        var_curves[label] = np.array(vars_)

    fig3, (ax_mu, ax_var) = plt.subplots(1, 2, figsize=(12, 5))
    fs3  = 18

    for label, color, *_ in conditions:
        ax_mu.semilogx(probe_contrasts, mu_curves[label],  color=color, lw=2, label=label)
        ax_var.semilogx(probe_contrasts, var_curves[label], color=color, lw=2, label=label)

    delta_mu  = np.nanmean(mu_curves['High'])  - np.nanmean(mu_curves['Low'])
    delta_var = np.nanmean(var_curves['High']) - np.nanmean(var_curves['Low'])

    for ax, ylabel, delta in [(ax_mu, r'$\mu$', delta_mu), (ax_var, r'$\sigma^2$', delta_var)]:
        ax.set_xlabel('Contrast', fontsize=fs3, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=fs3 + 6, fontweight='bold')
        ax.legend(fontsize=12, loc='upper left')
        ax.text(0.97, 0.97, fr'$\Delta={delta:+.3f}$', transform=ax.transAxes,
                fontsize=13, ha='right', va='top',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='gray'))
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines[['left', 'bottom']].set_color('gray')
        ax.tick_params(colors='gray')

    plt.suptitle('Contrast response after adaptation', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()


# =============================================================================================
# Power-law breakdown section: computations
# =============================================================================================

def environment_densities(angles):
    '''Probability density of every environment in ENVIRONMENTS at the given orientations.'''
    return {e: von_mises_orientation_density(angles, np.deg2rad(c), k) for e, (c, k) in ENVIRONMENTS.items()}


def pooled_log_ratios(P, R, pairs=None):
    '''log10 p_X/p_Y and log10 R_X/R_Y at every probe, pooled over environment pairs.'''
    pairs = PAIRS if pairs is None else pairs
    x = np.concatenate([np.log10(P[X] / P[Y]) for X, Y in pairs])
    y = np.concatenate([np.log10(R[X] / R[Y]) for X, Y in pairs])
    return x, y


def power_law_fits(x, y):
    '''No-intercept fits over all points and over |x| <= RESTRICTED_FIT_RANGE.'''
    beta, r2 = fit_power_law(x, y)
    keep = np.abs(x) <= RESTRICTED_FIT_RANGE
    beta_in, r2_in = fit_power_law(x[keep], y[keep])
    return dict(beta=beta, r2=r2, beta_in=beta_in, r2_in=r2_in, n=int(x.size), n_in=int(keep.sum()))


def covariance_homeostasis(dyn, stim_gen, probe_angles, surround_msg_baseline=0.0):
    '''Adapt the circuit (covariance homeostasis) to each environment from rest, freeze the gains and
    probe with large gratings at the neuron preferences. Returns the cRF magnitudes ||floor(y)^2||
    and the adapted cRF gains per environment. surround_msg_baseline holds the delayed cRF <-> surround
    messages until real ones exist (response_tools.start_surround_delay).'''
    R, g_cRF = {}, {}
    for env, (center_deg, kappa) in ENVIRONMENTS.items():
        t0 = time.time()
        dyn.run_simulation(stim_gen.generate_surround_ensembles(ADAPT_LOC, von_mises=True, von_mises_center=center_deg,
                                                                von_mises_kappa=kappa, duration=STIMULUS_STEPS),
                           surround_msg_baseline=surround_msg_baseline)
        state = dyn.last_state
        R[env] = np.linalg.norm(probe_responses(dyn, stim_gen, offline_gain_operator(dyn, state), probe_angles,
                                                PROBE_CONTRAST), axis=0)
        g_cRF[env] = dyn.unpack_state(state)['g_cRF'].copy()
        assert np.all(g_cRF[env] >= 0)
        print(f"  environment {env} (peak {center_deg:g} deg, kappa {kappa:g}): {time.time() - t0:.0f} s, "
              f"{int(np.sum(g_cRF[env] > 1e-3))}/{g_cRF[env].size} cRF gains > 1e-3")
    return R, g_cRF


def rate_homeostasis():
    '''Firing-rate homeostasis: floor(y)^2 equalized at theta = RATE_HOMEOSTASIS_THETA m0 (W_yv = I),
    converged state of the averaged gain dynamics (power_law_equalization.solve_equalization; single
    RF, contrast 0.8, noise-free). Returns magnitudes ||floor(y)^2|| at the probes and diagnostics.'''
    import power_law_equalization as PE
    drive = PE.make_drive()
    grid = PE.stimulus_grid()
    Z, Zp = drive(grid), drive(PE.PROBES)
    m0 = PE.unadapted_mean_rate(Z, np.full(grid.size, 1.0 / grid.size), 1, 2)
    R, worst_kkt, pinned = {}, 0.0, {}
    for env, w in environment_densities(grid).items():
        h, _, kkt = PE.solve_equalization(Z, w / w.sum(), RATE_HOMEOSTASIS_THETA * m0, 1, 2)
        R[env] = np.linalg.norm(PE.rates(h, Zp, 1, 2), axis=0)
        worst_kkt = max(worst_kkt, kkt['free_resid'], max(0.0, kkt['pinned_excess']))
        pinned[env] = int(np.sum(h >= 1))
    return R, dict(m0=m0, theta=RATE_HOMEOSTASIS_THETA * m0, worst_kkt_residual=worst_kkt, pinned_gains=pinned)


def steady_state_rates(z_cRF, A, pool):
    '''Steady-state cRF firing rates floor(y)^2 (Eq. y_steady with W_yy = I and an all-ones N) when
    adaptation scales the cRF drive z_cRF (>= 0, magnitude A0 = ||z_cRF||) to magnitude A:
    z' = (A / A0) z_cRF, y = z' / sqrt(sigma^2 + sum of z'^2 over the pool) and rates floor(y)^2.
    pool(A) is that denominator, sigma^2 + sum_j z'_j^2 over every set of the pool. A is a scalar or
    an array; returns the rates with the neuron axis first, shape (N_RF,) + shape(A).'''
    A = np.asarray(A, dtype=float)
    z_prime = np.multiply.outer(z_cRF, A / np.linalg.norm(z_cRF))      # Eq. z_prime: adapted drive
    y = z_prime / np.sqrt(pool(A))                                    # Eq. y_steady: normalized
    return np.maximum(y, 0) ** 2                                      # firing rates floor(y)^2


def breakdown_variant(z_cRF, sigma, P, sizes, test):
    '''Figure 2 for adaptor sizes k (in RFs, k <= N_SETS) and a test stimulus that is 'large' (covers
    all N_SETS RFs: pool sigma^2 + (N_SETS - k) A0^2 + k A^2) or the 'same' size as the adaptor (pool
    sigma^2 + k A^2), in firing rates. Adaptation scales the drive of the adapted RFs (membrane
    potential) to A = C p^(B/2), so the rates floor(y)^2 follow p^B before normalization; C is set
    so the rarest probe is unadapted. R is the magnitude ||floor(y)^2|| of the cRF steady-state
    rates. shares: fraction of the principal neurons in the pool that were adapted (k / N_SETS for a
    large test, 1 for a same-size test).'''
    beta = NORMATIVE_BETA            # B: exponent of the rates
    beta_v = beta / 2                # B' = B / 2: exponent of the drive (membrane potential)
    assert beta < 0, 'C below assumes B < 0 (the rarest probe is the unadapted one)'
    assert np.all(z_cRF >= 0), "z' < 0 somewhere: the closed form (no rectification) does not hold"
    A0 = float(np.linalg.norm(z_cRF))
    p_min = min(v.min() for v in P.values())
    p_max = max(v.max() for v in P.values())
    C = A0 * p_min ** abs(beta_v)
    assert test in VARIANT_TESTS

    def R(A, k):
        '''||floor(y)^2|| of the cRF at adapted drive magnitude A, k adapted RFs.'''
        assert 0 < k <= N_SETS
        unadapted = (N_SETS - k) * A0 ** 2 if test == 'large' else 0.0
        return np.linalg.norm(steady_state_rates(z_cRF, A, lambda a: sigma ** 2 + unadapted + k * a ** 2), axis=0)

    def R_no_norm(A):
        '''||floor(z')^2|| of the cRF: the rates without normalization.'''
        return np.linalg.norm(steady_state_rates(z_cRF, A, lambda a: np.ones_like(a)), axis=0)

    shares = np.array([k / N_SETS if test == 'large' else 1.0 for k in sizes])
    p = np.logspace(np.log10(p_min), np.log10(p_max), 300)
    curves = np.array([R(C * p ** beta_v, k) / R(C * p_max ** beta_v, k) for k in sizes])
    no_norm = R_no_norm(C * p ** beta_v) / R_no_norm(C * p_max ** beta_v)
    assert np.allclose(no_norm, (p / p_max) ** beta, rtol=1e-12), 'rates before normalization must follow p^B'
    x, y_pre = pooled_log_ratios(P, {e: R_no_norm(C * P[e] ** beta_v) for e in P})
    assert np.allclose(y_pre, beta * x, atol=1e-12), 'rates before normalization must follow p^B'
    y = np.array([pooled_log_ratios(P, {e: R(C * P[e] ** beta_v, k) for e in P})[1] for k in sizes])
    summary = []
    for k, ys in zip(sizes, y):
        f = power_law_fits(x, ys)
        summary.append((k, f['beta'] / beta, f['r2']))
    return dict(p=p, no_norm=no_norm, curves=curves, x=x, y=y, sizes=np.array(sizes), shares=shares,
                summary=np.array(summary), C=C, A0=A0, beta=beta, beta_membrane=beta_v)


def closed_form_breakdown():
    '''Figure 2 (rows 1 and 2) and its variants, closed form. Saves results/power_law/breakdown.npz and
    breakdown_variants.npz, each with a .json record (git commit, date, parameters, numbers).'''
    stim_gen = StimulusGenerator(N_RF=N_RF, N_SETS=N_SETS, num_angles=N_RF, stream_length=1, contrast=ADAPT_CONTRAST)
    dyn = V1Dynamics_Surround(V1Tunings(N=N_RF), Frame(csv_path=FRAME_PATH), dt=DT, N_RF=N_RF, N_SETS=N_SETS,
                              target_covariance_path=TARGET_COV_PATH, gains_nonneg=True)
    sigma = dyn.sigma
    P = environment_densities(np.linspace(0, np.pi, PROBE_RES, endpoint=False))

    def drive(c):   # unadapted cRF drive at contrast c (magnitude A0)
        return stim_gen.oriented_drive(0.0, c, 'adapt CRF only')[:N_RF]
    sizes = [share * N_SETS for share in ADAPTED_SHARES]
    commit, dirty = git_info()
    record = dict(date=datetime.datetime.now().isoformat(timespec='seconds'), git_commit=commit, git_dirty=dirty,
                  sigma=sigma, beta=NORMATIVE_BETA, beta_membrane=NORMATIVE_BETA / 2, n_sets=N_SETS,
                  measure='||floor(y)^2|| of the cRF steady-state rates (closed form); drive A = C p^(B/2)', test='large (all N_SETS RFs) unless stated',
                  percent_adapted='fraction k / N_SETS of the principal neurons in the normalization pool that were adapted',
                  summary_columns=['x (adaptor RFs or contrast)', 'beta_after/beta_before (all points)', 'R2 (all points)'])

    # Figure 2, row 1: adaptor size at PROBE_CONTRAST; row 2: largest adaptor at each contrast
    row1 = breakdown_variant(drive(PROBE_CONTRAST), sigma, P, sizes, 'large')
    row2 = [breakdown_variant(drive(c), sigma, P, [N_SETS], 'large') for c in CONTRAST_SERIES]
    i80 = CONTRAST_SERIES.index(PROBE_CONTRAST)
    err = max(np.max(np.abs(row2[i80]['curves'][0] - row1['curves'][-1])), np.max(np.abs(row2[i80]['y'][0] - row1['y'][-1])))
    assert err < 1e-12, 'row 2 at PROBE_CONTRAST must equal row 1 at 100% adapted'
    out = {f'size__{k}': v for k, v in row1.items()}
    out.update(contrast__contrasts=np.array(CONTRAST_SERIES), contrast__p=row2[0]['p'], contrast__no_norm=row2[0]['no_norm'],
               contrast__x=row2[0]['x'], contrast__beta=NORMATIVE_BETA,
               contrast__curves=np.array([r['curves'][0] for r in row2]), contrast__y=np.array([r['y'][0] for r in row2]),
               contrast__summary=np.array([(c, r['summary'][0, 1], r['summary'][0, 2]) for c, r in zip(CONTRAST_SERIES, row2)]),
               contrast__A0=np.array([r['A0'] for r in row2]))
    np.savez(os.path.join(RESULTS_DIR, 'breakdown.npz'), scatter_shares=np.array(SCATTER_SHARES),
             scatter_contrasts=np.array(SCATTER_CONTRASTS), probe_contrast=PROBE_CONTRAST, **out)
    for (k, br, r2), share in zip(row1['summary'], row1['shares']):
        print(f"  row 1 (c = {PROBE_CONTRAST:g}): {share:.0%} adapted ({k:.1f} RFs): beta ratio {br:.3f}, R2 {r2:.3f}")
    for c, br, r2 in out['contrast__summary']:
        print(f"  row 2 (100% adapted): c = {c:g}: beta ratio {br:.3f}, R2 {r2:.3f}")
    with open(os.path.join(RESULTS_DIR, 'breakdown.json'), 'w') as f:
        json.dump(dict(script='analysis/power_law.py (closed_form_breakdown)', **record,
                       row1=dict(contrast=PROBE_CONTRAST, adaptor_RFs=sizes, percent_adapted=list(ADAPTED_SHARES),
                                 summary=row1['summary'].tolist()),
                       row2=dict(adaptor_RFs=N_SETS, percent_adapted=1.0, contrasts=list(CONTRAST_SERIES),
                                 summary=out['contrast__summary'].tolist()),
                       check_row2_at_probe_contrast_equals_row1_at_100_percent=float(err)), f, indent=2, default=float)

    # Variants: large vs same-size test at VARIANT_CONTRASTS, adaptor sizes of row 1
    var, var_summary = {}, {}
    for test in VARIANT_TESTS:
        for c in VARIANT_CONTRASTS:
            key = f'{test}_c{round(100 * c):02d}'
            v = breakdown_variant(drive(c), sigma, P, sizes, test)
            var.update({f'{key}__{k}': val for k, val in v.items()})
            var_summary[key] = [dict(adaptor_RFs=float(k), percent_adapted=float(sh), beta_ratio=float(br), r2=float(r2))
                                for (k, br, r2), sh in zip(v['summary'], v['shares'])]
    err_v = np.max(np.abs(var[f'large_c{round(100 * PROBE_CONTRAST):02d}__y'] - row1['y']))
    assert err_v < 1e-12, 'the large-test variant at PROBE_CONTRAST must equal Figure 2 row 1'
    np.savez(os.path.join(RESULTS_DIR, 'breakdown_variants.npz'), keys=np.array(sorted({k.split('__')[0] for k in var})),
             adaptor_sizes=np.array(sizes), n_sets=N_SETS, **var)
    with open(os.path.join(RESULTS_DIR, 'breakdown_variants.json'), 'w') as f:
        json.dump(dict(script='analysis/power_law.py (closed_form_breakdown)', **record, adaptor_sizes_RFs=sizes,
                       variants=var_summary), f, indent=2, default=float)
    print(f"Saved breakdown.npz and breakdown_variants.npz to {RESULTS_DIR}")


def git_info():
    import subprocess
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO_ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=REPO_ROOT, text=True).strip())
    except Exception:
        commit, dirty = 'unknown', None
    return commit, dirty


def draw_figures(out_dir, figures=('circuit', 'breakdown', 'variants')):
    '''Draws Figure 1 (out_dir/power_law.npz), Figure 2 (breakdown.npz) and its variants
    (breakdown_variants.npz) with the scripts in figures/.'''
    sys.path.insert(0, os.path.join(REPO_ROOT, 'figures'))
    import fig_power_law_circuit
    import fig_power_law_breakdown
    import fig_power_law_breakdown_variants
    modules = dict(circuit=fig_power_law_circuit, breakdown=fig_power_law_breakdown, variants=fig_power_law_breakdown_variants)
    for name in figures:
        for path in modules[name].main(out_dir):
            print(path)


def breakdown_section(smoke=False):
    '''Runs every computation of the power-law-breakdown section and saves raw results.'''
    out_dir = RESULTS_DIR + ('_smoke' if smoke else '')
    duration = SMOKE_DURATION if smoke else ADAPTATION_DURATION
    adaptation_steps = to_steps(duration, DT, 'adaptation duration')
    np.random.seed(STIMULUS_SEED)
    t_start = time.time()

    print("Initializing tunings, frame, stimulus generator, and dynamics...")
    tunings = V1Tunings(N=N_RF)
    frame = Frame(csv_path=FRAME_PATH)
    stim_gen = StimulusGenerator(N_RF=N_RF, N_SETS=N_SETS, num_angles=N_RF, stream_length=adaptation_steps,
                                 contrast=ADAPT_CONTRAST)
    dyn = V1Dynamics_Surround(tunings, frame, dt=DT, N_RF=N_RF, N_SETS=N_SETS,
                              target_covariance_path=TARGET_COV_PATH, gains_nonneg=True)
    print("Calibrating theta_t...")
    dyn.calibrate_theta_t(C_zz_uniform=dyn.uniform_target_covariance, uniform_target=True)
    noise_info = configure_noise(dyn, stim_gen, NOISE) if NOISE is not None else None
    print(f"Settling the blank-screen baseline, then setting the cRF <-> surround delay ({SURROUND_DELAY:g} ms)...")
    surround_msg_baseline = start_surround_delay(dyn, stim_gen)

    probe_angles = np.linspace(0, np.pi, PROBE_RES, endpoint=False)   # the neuron preferences
    P = environment_densities(probe_angles)
    theta_fine = np.linspace(0, np.pi, 721)

    print(f"Covariance homeostasis: adapting to {len(ENVIRONMENTS)} environments, {duration:g} ms each...")
    R_cov, g_cov = covariance_homeostasis(dyn, stim_gen, probe_angles, surround_msg_baseline)
    x_cov, y_cov = pooled_log_ratios(P, R_cov)
    fits_cov = power_law_fits(x_cov, y_cov)
    fits_cov_abc = power_law_fits(*pooled_log_ratios(P, R_cov, list(itertools.combinations('ABC', 2))))
    print("Firing-rate homeostasis (converged state)...")
    R_rate, rate_info = rate_homeostasis()
    x_rate, y_rate = pooled_log_ratios(P, R_rate)
    fits_rate = power_law_fits(x_rate, y_rate)

    for name, f in (('covariance homeostasis', fits_cov), ('covariance homeostasis, pairs of A-C only', fits_cov_abc),
                    ('firing-rate homeostasis', fits_rate)):
        print(f"  {name}: all points beta = {f['beta']:.3f}, R2 = {f['r2']:.3f} (n = {f['n']}); "
              f"|x| <= {RESTRICTED_FIT_RANGE:g}: beta = {f['beta_in']:.3f}, R2 = {f['r2_in']:.3f} (n = {f['n_in']})")

    os.makedirs(out_dir, exist_ok=True)
    envs = list(ENVIRONMENTS)
    np.savez(os.path.join(out_dir, 'power_law.npz'),
             envs=np.array(envs), pairs=np.array(PAIRS), probe_angles=probe_angles, theta_fine=theta_fine,
             density_fine=np.array([environment_densities(theta_fine)[e] for e in envs]),
             density_probes=np.array([P[e] for e in envs]),
             R_cov=np.array([R_cov[e] for e in envs]), g_cov=np.array([g_cov[e] for e in envs]),
             x_cov=x_cov, y_cov=y_cov, R_rate=np.array([R_rate[e] for e in envs]), x_rate=x_rate, y_rate=y_rate,
             fit_range=RESTRICTED_FIT_RANGE)
    commit, dirty = git_info()
    params = dict(
        script='analysis/power_law.py', date=datetime.datetime.now().isoformat(timespec='seconds'),
        git_commit=commit, git_dirty=dirty, smoke=smoke, runtime_s=round(time.time() - t_start, 1),
        seeds=dict(stimulus=STIMULUS_SEED, noise=None if NOISE is None else NOISE.get('seed', 0)),
        environments=ENVIRONMENTS, pairs=PAIRS, probes='13 neuron preferences', fit_range=RESTRICTED_FIT_RANGE,
        covariance=dict(adaptation_ms=duration, stimulus_ms=STIMULUS_DURATION, dt_ms=DT, adapt_loc=ADAPT_LOC,
                        surround_delay_ms=dyn.surround_delay, symmetric_delay=dyn.symmetric_delay,
                        adapt_contrast=ADAPT_CONTRAST, probe_contrast=PROBE_CONTRAST, probe='large (cRF + surround)',
                        frame=os.path.relpath(FRAME_PATH, REPO_ROOT), target=os.path.relpath(TARGET_COV_PATH, REPO_ROOT),
                        noise=NOISE, noise_fano=None if noise_info is None else noise_info.get('fano'),
                        theta_t_noise_offset_mean=None if noise_info is None else float(np.mean(noise_info['theta_offset'])),
                        theta_t_mean=float(np.mean(dyn.theta_t)), tau_g_ms=dyn.tau_g, measure='||floor(y)^2||, cRF block',
                        cRF_gains_positive={e: int(np.sum(g_cov[e] > 1e-3)) for e in envs},
                        fits=fits_cov, fits_pairs_of_ABC_only=fits_cov_abc),
        rate_homeostasis=dict(rule='tau_g dg/dt = floor(y)^2 - theta, W_yv = I, g >= 0', state='converged (analytic)',
                              theta_over_m0=RATE_HOMEOSTASIS_THETA, contrast=0.8, single_RF=True, noise_free=True,
                              measure='||floor(y)^2||', fits=fits_rate,
                              **{k: v for k, v in rate_info.items()}),
        figure_2='closed form, results/power_law/breakdown.npz (closed_form_breakdown)')
    with open(os.path.join(out_dir, 'params.json'), 'w') as f:
        json.dump(params, f, indent=2, default=float)
    print(f"Saved to {out_dir} ({time.time() - t_start:.0f} s)")
    return out_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true', help=f'{SMOKE_DURATION:g}-ms adaptation, saved separately')
    parser.add_argument('--plot', action='store_true', help='redraw the figures from the saved results')
    parser.add_argument('--closed-form', '--variants', dest='closed_form', action='store_true',
                        help='Figure 2 and its variants only (closed form, no simulation)')
    args = parser.parse_args()
    if args.closed_form:
        closed_form_breakdown()
        draw_figures(RESULTS_DIR, ('breakdown', 'variants'))
        sys.exit(0)
    if args.plot:
        draw_figures(RESULTS_DIR + ('_smoke' if args.smoke else ''))
        sys.exit(0)
    out = breakdown_section(smoke=args.smoke)
    if args.smoke:
        draw_figures(out, ('circuit',))
    else:
        closed_form_breakdown()
        draw_figures(out)
    # Dario_fig3(dyn, stim_gen)   # contrast response functions (not part of this section)
