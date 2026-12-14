'''
power_law_equalization.py

Analytic test of the adaptation power law (manuscript Eq. 1, r_X/r_Y = (p_X/p_Y)^beta) for the
simplest adaptation rule the circuit supports: first-order equalization. Each principal neuron has
one gain-modulated interneuron (W_yv = I, K = N_RF), and its gain grows until the neuron's
time-averaged firing rate equals a common target theta:

    tau_g dg_n/dt = r_n - theta,     g_n >= 0,     r_n = floor(y_n)^a

a = 1 is the first-order rule of supplementary/alternative_rules.py (r = sqrt(y+) = floor(y));
a = 2 equalizes y+ = floor(y)^2 instead (the manuscript calls both "firing rates").

Gains are slow compared with stimulus presentations, so the adapted state is the equilibrium of
the averaged gain dynamics (KKT conditions of the clamp g >= 0):

    E_p[r_n] = theta   if g_n > 0,          E_p[r_n] <= theta   if g_n = 0,

with per-stimulus responses at the circuit's fixed point (Eqs. y_steady and z_prime, W_yv = I):

    y_n(s) = h_n z_n(s) / D(s),   D(s) = sqrt(sigma^2 + M sum_m h_m^2 z_m(s)^2),   h_n = 1/(1+g_n).

M is the number of receptive fields that carry the stimulus and adapt identically (N_matrix all
ones): M = 1 is a small stimulus confined to the cRF, M = N_SETS = 6 a large one, and M = 0 removes
the stimulus-dependent part of normalization (control: D = sigma).

Response magnitude R_b(s) = || floor(y(s))^b ||_2 (l2 norm of the cRF population response, as in
power_law.py); b = a unless stated. The power law is fit exactly as in power_law.py (no intercept,
pooled over the environment pairs A/B, A/C, B/C of the manuscript's three von Mises environments,
probes at the 13 neuron preferences), within |log10 p ratio| <= 1 and over the full range.

Derivation and results: docs/power_law_equalization.md.

Outputs (results/power_law_equalization/): power_law_equalization.npz (all numbers and
the arrays the figure needs) and params.json (parameters, git commit, seeds, date, verification
summary). Figure: figures/fig_power_law_equalization.py.

Run from ORGaNICs_Whitening/:
    python analysis/power_law_equalization.py            # full run (about 1 min, mostly the RK4 check)
    python analysis/power_law_equalization.py --smoke    # coarse grids, short circuit run, not saved
'''

import argparse
import datetime
import json
import os
import subprocess
import sys
import time

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, 'analysis'))

from stimuli import StimulusGenerator                                    # noqa: E402
from power_law import ENVIRONMENTS_ABC as ENVIRONMENTS, von_mises_orientation_density, fit_power_law  # noqa: E402

# ---- Model parameters (as in power_law.py / V1Dynamics_Surround) ----
N_RF = 13                 # principal neurons per receptive field
N_SETS = 6                # sets in power_law.py; only used for the drive scale max_drive
SIGMA = 0.15              # V1Dynamics_Surround.sigma
CONTRAST = 0.8            # adaptation and probe contrast (power_law.py probes at 0.8, adapts at 1.0)
TUNING_WIDTH = 0.75       # StimulusGenerator default (rad, s.d. of the Gaussian drive profile)
M_VALUES = (0, 1, 6)      # stimulus-carrying RFs in the normalization pool (0: control, 1: small, 6: large)

# ---- Analysis parameters ----
GRID_PER_NEURON = 40      # stimulus grid points per neuron spacing for the averages over p
PROBES = np.linspace(0, np.pi, N_RF, endpoint=False)   # neuron preferences (power_law.PROBE_RES = 13)
PAIRS = [('A', 'B'), ('A', 'C'), ('B', 'C')]
FIT_RANGE = 1.0           # power_law.RESTRICTED_FIT_RANGE
THETA_FRACS = np.round(np.linspace(0.02, 0.98, 49), 4)   # theta / m0, m0 = unadapted mean rate (uniform env)
THETA_SCATTER = 0.3       # theta / m0 of the scatter panels
WIDTHS = np.array([0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0])
THETA_ABS = (0.02, 0.05, 0.08)   # fixed absolute targets (a = 1) for the small vs large comparison
LIN_EPS = 1e-3            # bias strength of the weak-bias (linear-response) check

# ---- Verification simulations ----
SEED_QUASI = 20261124
SEED_CIRCUIT = 20261125
STIM_MS = 30.0            # presentation duration (power_law.STIMULUS_DURATION)
TAU_G_QUASI = (500.0, 2000.0)   # V1Dynamics_Surround.tau_g, manuscript tau_g (ms)
QUASI_PRESENTATIONS = 150000   # 4500 s; slowest gain mode ~175 tau_g at theta = 0.3 m0 (M = 1, a = 1)
QUASI_BURN_IN = 100000
CIRCUIT_SECONDS = 3.0     # RK4 run per environment, started at the analytic gains
DT = 0.1                  # ms

RESULTS_DIR = os.path.join(REPO_ROOT, 'results', 'power_law_equalization')


# =============================================================================================
# Model: drive and fixed point (Eqs. y_steady, z_prime with W_yv = I)
# =============================================================================================

def make_drive(tuning_width=TUNING_WIDTH, contrast=CONTRAST):
    '''Returns drive(angles) -> (N_RF, len(angles)) cRF input drive z, vectorized copy of
    StimulusGenerator.oriented_drive(theta, contrast, 'adapt CRF only')[:N_RF] (asserted equal).'''
    gen = StimulusGenerator(N_RF=N_RF, N_SETS=N_SETS, num_angles=N_RF, tuning_width=tuning_width)
    phi = gen.theta_RF

    def drive(angles):
        angles = np.atleast_1d(angles)
        delta = (phi[:, None] - angles[None, :] + np.pi / 2) % np.pi - np.pi / 2
        return contrast * np.exp(-delta ** 2 / (2 * tuning_width ** 2)) / gen.max_drive

    for th in (0.0, 0.37, 2.9):
        ref = gen.oriented_drive(th, contrast, 'adapt CRF only')[:N_RF]
        assert np.allclose(drive(th)[:, 0], ref, rtol=0, atol=1e-15)
    return drive


def steady_y(h, Z, M, sigma=None):
    '''Fixed-point membrane potentials y (N, S) for gains h_n = 1/(1+g_n) and drive Z (N, S).
    Eq. z_prime with W_yv = I: z' = D(h) z.  Eq. y_steady with an all-ones pool over M identical
    RFs: y = z' / sqrt(sigma^2 + M sum_m z'_m^2).'''
    sigma = SIGMA if sigma is None else sigma
    zp = h[:, None] * Z                                            # Eq. z_prime
    return zp / np.sqrt(sigma ** 2 + M * np.sum(zp ** 2, axis=0))  # Eq. y_steady


def rates(h, Z, M, a):
    '''Firing rates floor(y)^a at the fixed point (y > 0 here since z > 0 and h > 0).'''
    return np.maximum(steady_y(h, Z, M), 0.0) ** a


# =============================================================================================
# Equalized gains: equilibrium of the averaged first-order rule
# =============================================================================================

def solve_equalization(Z, w, theta, M, a, tol=1e-13, max_iter=200000):
    '''Gains h (= 1/(1+g)) with E_w[r_n] = theta for every free neuron (h < 1) and E_w[r_n] <=
    theta for pinned ones (h = 1, g = 0). w: (S,) stimulus probability masses on the grid of Z.
    Fixed-point iteration h <- min(1, h (theta/m)^(1/a)): its fixed points are exactly the KKT
    conditions; the error contracts by about rho < 1 per iteration (see docs).'''
    h = np.ones(Z.shape[0])
    for it in range(max_iter):
        m = rates(h, Z, M, a) @ w
        h_new = np.minimum(1.0, h * (theta / m) ** (1.0 / a))
        step = np.max(np.abs(np.log(h_new / h)))
        h = h_new
        if step < tol:
            break
    else:
        raise RuntimeError(f'equalization did not converge (last step {step:.2e})')
    m = rates(h, Z, M, a) @ w
    free = h < 1.0
    kkt = dict(free_resid=float(np.max(np.abs(m[free] / theta - 1))) if free.any() else 0.0,
               pinned_excess=float(np.max(m[~free] / theta - 1)) if (~free).any() else -np.inf,
               iterations=it + 1)
    return h, m, kkt


def integrate_averaged_gains(Z, w, theta, M, a, g0, dt_over_tau=1.0, tol=1e-12, max_steps=400000):
    '''Averaged gain dynamics tau_g dg/dt = E_w[r(g)] - theta, forward Euler in units of tau_g
    followed by the clamp g <- max(g, 0) (independent check of solve_equalization).'''
    g = g0.copy()
    for k in range(max_steps):
        m = rates(1.0 / (1.0 + g), Z, M, a) @ w
        g_new = np.maximum(g + dt_over_tau * (m - theta), 0.0)
        assert np.all(g_new >= 0)
        if np.max(np.abs(g_new - g)) < tol * max(1.0, np.max(g)):
            return g_new, k + 1
        g = g_new
    return g, max_steps


def averaged_jacobian(Z, w, M, a, g, eps=1e-6):
    '''d E_w[r_n] / d g_m (central differences) restricted to the free gains.'''
    free = np.flatnonzero(g > 0)
    J = np.zeros((free.size, free.size))
    for j, k in enumerate(free):
        gp, gm = g.copy(), g.copy()
        gp[k] += eps
        gm[k] -= eps
        J[:, j] = ((rates(1 / (1 + gp), Z, M, a) @ w) - (rates(1 / (1 + gm), Z, M, a) @ w))[free] / (2 * eps)
    return J


# =============================================================================================
# Theory
# =============================================================================================

def tuning_weighted_probability(h, Z, w, M, a, pref_idx):
    '''p~_n = E_w[K_n(s)], K_n(s) = (y_n(s)/y_n(phi_n))^a = ((z_n/D)(s) / (z_n/D)(phi_n))^a: the
    probability mass neuron n sees through its normalized tuning curve. Exact identity for free
    neurons: r_n(phi_n) = theta / p~_n.'''
    Y = rates(h, Z, M, a)
    return (Y / Y[np.arange(Z.shape[0]), pref_idx][:, None]) @ w


def kernel_harmonic(power, m=1, tuning_width=TUNING_WIDTH, n_grid=200000):
    '''Normalized m-th orientation harmonic int f^power(x) cos(2 m x) dx / int f^power(x) dx of the
    wrapped-and-truncated Gaussian drive profile f on x in [-pi/2, pi/2).'''
    x = np.linspace(-np.pi / 2, np.pi / 2, n_grid, endpoint=False)
    k = np.exp(-power * x ** 2 / (2 * tuning_width ** 2))
    return float(np.sum(k * np.cos(2 * m * x)) / np.sum(k))


def beta_fourier(rho, a, b, m=1, tuning_width=TUNING_WIDTH):
    '''Weak-bias (linear-response) exponent for harmonic m of log p, continuum of neurons:
        beta_m = -(b/a) k_m^(a) (w_m^(2b) - rho w_m^(2)) / (1 - rho k_m^(a) w_m^(2)),
    k^(a): harmonic of f^a (equalization kernel); w^(2), w^(2b): harmonics of f^2, f^(2b).'''
    k = kernel_harmonic(a, m, tuning_width)
    w2 = kernel_harmonic(2, m, tuning_width)
    w2b = kernel_harmonic(2 * b, m, tuning_width)
    return -(b / a) * k * (w2b - rho * w2) / (1 - rho * k * w2)


def beta_linear_matrix(h, Z, w, Zp, M, a, b, q, qp):
    '''Exact first-order response of log R_b at the probes to a perturbation log p -> log p + eps q
    around the equalized state for the reference w (discrete neurons, no translation invariance
    assumed). Returns d log R_b(probes) / d eps. Pinned gains (h = 1, E_w[r] < theta) stay pinned
    to first order (eta = 0); only free gains respond.
        a eta = -K (q - E_w[q]) + a K diag(rho) W eta,   d log R_b = b (W2b eta - rho W eta)'''
    def parts(Zs):
        zp = h[:, None] * Zs
        A = np.sum(zp ** 2, axis=0)
        rho = M * A / (SIGMA ** 2 + M * A)
        W = (zp ** 2 / A).T                                 # (S, N): d log A / d eta
        yb = (zp ** (2 * b)) / np.sum(zp ** (2 * b), axis=0)
        return rho, W, yb.T
    rho, W, _ = parts(Z)
    Ya = rates(h, Z, M, a) * w[None, :]
    K = Ya / Ya.sum(axis=1, keepdims=True)                  # (N, S)
    free = h < 1.0
    Kf = K[free]
    eta = np.zeros(Z.shape[0])
    eta[free] = -np.linalg.solve(a * np.eye(free.sum()) - a * Kf @ (rho[:, None] * W[:, free]),
                                 Kf @ (q - w @ q))
    rho_p, W_p, W2b_p = parts(Zp)
    return b * (W2b_p @ eta - rho_p * (W_p @ eta))


def unadapted_mean_rate(Z, w, M, a):
    '''m0: mean (over neurons) of the unadapted (g = 0) time-averaged rate under w.'''
    return float(np.mean(rates(np.ones(Z.shape[0]), Z, M, a) @ w))


# =============================================================================================
# Power-law test for the manuscript's environments
# =============================================================================================

def environment_masses(grid):
    '''Probability masses of the von Mises environments on the stimulus grid.'''
    out = {}
    for env, (center_deg, kappa) in ENVIRONMENTS.items():
        p = von_mises_orientation_density(grid, np.deg2rad(center_deg), kappa)
        out[env] = p / p.sum()
    return out


def environment_densities(angles):
    return {env: von_mises_orientation_density(angles, np.deg2rad(c), k) for env, (c, k) in ENVIRONMENTS.items()}


def power_law_test(R, P):
    '''Pooled log ratios and no-intercept fits (as power_law.Dario_fig1). Returns dict.'''
    x = np.concatenate([np.log10(P[X] / P[Y]) for X, Y in PAIRS])
    y = np.concatenate([np.log10(R[X] / R[Y]) for X, Y in PAIRS])
    beta, r2 = fit_power_law(x, y)
    inr = np.abs(x) <= FIT_RANGE
    beta_in, r2_in = fit_power_law(x[inr], y[inr])
    return dict(x=x, y=y, beta=beta, r2=r2, beta_in=beta_in, r2_in=r2_in)


def adapt_and_probe(drive, grid, theta, M, a, b):
    '''Equalized gains for each environment, probe responses R_b and preferred-neuron rates.'''
    Z, Zp = drive(grid), drive(PROBES)
    masses = environment_masses(grid)
    pref_idx = np.round(PROBES / (np.pi / grid.size)).astype(int)
    assert np.allclose(grid[pref_idx], PROBES)
    out = dict(h={}, R={}, r_pref={}, ptilde={}, kkt={})
    for env, w in masses.items():
        h, m, kkt = solve_equalization(Z, w, theta, M, a)
        Yp = np.maximum(steady_y(h, Zp, M), 0.0)
        out['h'][env] = h
        out['R'][env] = np.linalg.norm(Yp ** b, axis=0)
        out['r_pref'][env] = np.diag(Yp) ** a
        out['ptilde'][env] = tuning_weighted_probability(h, Z, w, M, a, pref_idx)
        out['kkt'][env] = kkt
    return out


def stimulus_grid(per_neuron=GRID_PER_NEURON):
    return np.linspace(0, np.pi, N_RF * per_neuron, endpoint=False)


# =============================================================================================
# Verification simulations
# =============================================================================================

def quasi_static_adaptation(drive, env, theta, M, a, tau_g, n_pres, burn_in, seed):
    '''Stochastic adaptation with the fast variables at their fixed point: one stimulus per
    STIM_MS presentation, drawn as in StimulusGenerator.generate_surround_ensembles (von Mises on
    the circle, folded mod pi), forward Euler for g over the presentation, then g <- max(g, 0).'''
    rng = np.random.default_rng(seed)
    center_deg, kappa = ENVIRONMENTS[env]
    angles = rng.vonmises(np.deg2rad(center_deg), kappa, n_pres) % np.pi
    Z = drive(angles)
    g = np.zeros(N_RF)
    g_hist = np.zeros((n_pres, N_RF))
    for k in range(n_pres):
        r = rates(1 / (1 + g), Z[:, k:k + 1], M, a)[:, 0]
        g = np.maximum(g + (STIM_MS / tau_g) * (r - theta), 0.0)
        g_hist[k] = g
    assert np.all(g_hist >= 0)
    return g_hist


def circuit_check(drive, env, theta, g_star, seconds, seed):
    '''Full RK4 circuit (V1Dynamics_Surround with W_yv = I and the first-order rule of
    supplementary/alternative_rules.GainRuleDynamics), N_SETS = 2 with the stimulus in the cRF only
    and zero surround drive (M = 1), cRF gains started at the analytic equalized gains g_star.
    Returns per-presentation 30-ms-averaged and end-of-presentation cRF rates floor(y), the
    fixed-point rates for the gains at each presentation, and the subsampled gain trajectory.'''
    sys.path.insert(0, os.path.join(REPO_ROOT, 'supplementary'))
    import alternative_rules as AR
    from tunings import V1Tunings
    dyn = AR.GainRuleDynamics(V1Tunings(N=N_RF), AR.identity_frame(N_RF), dt=DT, N_RF=N_RF, N_SETS=2,
                              target_covariance_path=os.path.join(
                                  REPO_ROOT, 'data/target_covs/uniform_target_covariance_mid_c.csv'),
                              gains_nonneg=True)
    dyn.first_order = True
    dyn.theta_first = np.full(N_RF, theta)
    # 40 ms cRF <-> surround delay (Eq. du_delay). Baseline 0 is the delayed messages' value in the
    # zero initial state (y = 0); the undriven surround keeps y = 0, so here it cannot change the cRF.
    from response_tools import SURROUND_DELAY
    dyn.set_surround_delay(SURROUND_DELAY)
    rng = np.random.default_rng(seed)
    center_deg, kappa = ENVIRONMENTS[env]
    steps_per = int(round(STIM_MS / DT))
    n_pres = int(round(seconds * 1000 / STIM_MS))
    angles = rng.vonmises(np.deg2rad(center_deg), kappa, n_pres) % np.pi
    stream = np.zeros((2 * N_RF, n_pres * steps_per))
    stream[:N_RF] = np.repeat(drive(angles), steps_per, axis=1)
    state = np.zeros(dyn.state_size)
    state[dyn._off_g_cRF:dyn._off_g_cRF + N_RF] = g_star
    hist = dyn.run_simulation(stream, initial_state=state)
    y_hist, g_hist = hist[0][:N_RF], hist[5]
    assert np.all(g_hist >= 0) and np.all(hist[6] >= 0)
    y_pres = y_hist.reshape(N_RF, n_pres, steps_per)
    g_start = np.concatenate([g_star[:, None], g_hist[:, steps_per - 1::steps_per][:, :-1]], axis=1)
    fp = np.stack([steady_y(1 / (1 + g_start[:, k]), drive(angles[k]), 1)[:, 0] for k in range(n_pres)], axis=1)
    return dict(angles=angles, avg=y_pres.mean(axis=2), end=y_pres[:, :, -1], fixed_point=fp,
                g_sub=g_hist[:, ::steps_per], g_end=g_hist[:, -1], tau_g=dyn.tau_g)


# =============================================================================================
# Main
# =============================================================================================

def git_commit():
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return 'unknown'


def git_dirty():
    try:
        return bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=REPO_ROOT, text=True).strip())
    except Exception:
        return None


def main(smoke=False):
    t_start = time.time()
    theta_fracs = THETA_FRACS[::6] if smoke else THETA_FRACS
    widths = WIDTHS[::3] if smoke else WIDTHS
    n_pres, burn_in = (6000, 2000) if smoke else (QUASI_PRESENTATIONS, QUASI_BURN_IN)
    circuit_seconds = 0.3 if smoke else CIRCUIT_SECONDS

    drive = make_drive()
    grid = stimulus_grid()
    Z, Zp = drive(grid), drive(PROBES)
    unif = np.full(grid.size, 1.0 / grid.size)
    P_probe = environment_densities(PROBES)
    out, ver = {}, {}

    # ---- 1. Labeled-line limit: each probe drives only its own neuron (exact beta = -1) ----
    print('1. Labeled-line limit')
    z0 = drive(np.array([0.0]))[0, 0]
    Z_ll = z0 * np.eye(N_RF)
    w_env = {env: P_probe[env] / P_probe[env].sum() for env in ENVIRONMENTS}
    ll_err = 0.0
    for M in M_VALUES:
        for a in (1, 2):
            r_max = (z0 / np.sqrt(SIGMA ** 2 + M * z0 ** 2)) ** a
            theta = 0.3 * r_max / N_RF                     # 0.3 x the uniform-environment unadapted mean
            R = {}
            for env, w in w_env.items():
                h, _, _ = solve_equalization(Z_ll, w, theta, M, a)
                R[env] = np.linalg.norm(np.maximum(steady_y(h, Z_ll, M), 0) ** a, axis=0)
                predicted = np.minimum(theta / w, r_max)    # theta / p, capped at the unadapted rate
                ll_err = max(ll_err, np.max(np.abs(R[env] / predicted - 1)))
            if M == 1 and a == 1:
                pl = power_law_test(R, w_env)
                out['ll_x'], out['ll_y'] = pl['x'], pl['y']
                out['ll_p_star'] = theta / r_max
                print(f'   M=1, a=1, theta = 0.3 m0: beta_in = {pl["beta_in"]:.3f} (R2 {pl["r2_in"]:.3f}), '
                      f'full {pl["beta"]:.3f} (R2 {pl["r2"]:.3f}); p* = theta/r_max = {theta / r_max:.4f}')
    ver['labeled_line_max_rel_err'] = ll_err
    print(f'   max |R / min(theta/p, r_max) - 1| over M, a, environments: {ll_err:.2e}')

    # ---- 2. Linear response (weak bias, log p a single orientation harmonic) ----
    print('2. Weak-bias linear response')
    q_grid = np.cos(2 * (grid - 0.3))
    q_probe = np.cos(2 * (PROBES - 0.3))
    lin = []
    for M in M_VALUES:
        for a, b in ((1, 1), (2, 2), (1, 2)):
            m0 = unadapted_mean_rate(Z, unif, M, a)
            for frac in (0.1, 0.5, 0.9):
                theta = frac * m0
                h0, _, _ = solve_equalization(Z, unif, theta, M, a, tol=1e-15)
                w1 = unif * np.exp(LIN_EPS * q_grid)
                w1 /= w1.sum()
                h1, _, _ = solve_equalization(Z, w1, theta, M, a, tol=1e-15)
                dR = np.log(np.linalg.norm(rates(h1, Zp, M, b), axis=0) / np.linalg.norm(rates(h0, Zp, M, b), axis=0))
                dlogp = np.log(w1[::GRID_PER_NEURON] / unif[::GRID_PER_NEURON])
                beta_num = np.polyfit(dlogp, dR, 1)[0]
                beta_mat = np.polyfit(q_probe, beta_linear_matrix(h0, Z, unif, Zp, M, a, b, q_grid, q_probe), 1)[0]
                A0 = np.sum((h0[:, None] * Z) ** 2, axis=0)
                rho = float(np.mean(M * A0 / (SIGMA ** 2 + M * A0)))
                theta_sat = np.mean(Z ** a) / (M * np.mean(np.sum(Z ** 2, axis=0))) ** (a / 2) if M > 0 else np.inf
                rho_pred = (theta / theta_sat) ** (2 / a)
                bf = beta_fourier(rho, a, b)
                lin.append((M, a, b, frac, rho, rho_pred, beta_num, beta_mat, bf))
                print(f'   M={M} a={a} b={b} theta/m0={frac}: rho={rho:.4f} (pred {rho_pred:.4f})  '
                      f'beta numeric {beta_num:.4f}  matrix {beta_mat:.4f}  Fourier {bf:.4f}')
    lin = np.array(lin)
    out['lin_table'] = lin
    ver['lin_num_vs_matrix_max_abs'] = float(np.max(np.abs(lin[:, 6] - lin[:, 7])))
    ver['lin_matrix_vs_fourier_max_abs'] = float(np.max(np.abs(lin[:, 7] - lin[:, 8])))
    ver['rho_formula_max_rel_err'] = float(np.max(np.abs(lin[lin[:, 0] > 0, 4] / lin[lin[:, 0] > 0, 5] - 1)))
    print(f'   max |numeric - matrix| = {ver["lin_num_vs_matrix_max_abs"]:.2e}, '
          f'max |matrix - Fourier| = {ver["lin_matrix_vs_fourier_max_abs"]:.2e}, '
          f'max rel err of rho = (theta/theta_sat)^(2/a): {ver["rho_formula_max_rel_err"]:.2e}')
    # Non-uniform reference (environment B, so E_w[q] != 0) and a shifted q: the first-order operator
    # must be invariant to q -> q + 1 and match central finite differences.
    w_ref = environment_masses(grid)['B']
    theta = THETA_SCATTER * unadapted_mean_rate(Z, unif, 1, 1)
    h_ref, _, _ = solve_equalization(Z, w_ref, theta, 1, 1, tol=1e-15)
    d_mat = beta_linear_matrix(h_ref, Z, w_ref, Zp, 1, 1, 1, q_grid, q_probe)
    d_shift = beta_linear_matrix(h_ref, Z, w_ref, Zp, 1, 1, 1, q_grid + 1, q_probe + 1)
    logR = []
    for sgn in (1, -1):
        w_pm = w_ref * np.exp(sgn * 1e-5 * q_grid)
        h_pm, _, _ = solve_equalization(Z, w_pm / w_pm.sum(), theta, 1, 1, tol=1e-15)
        logR.append(np.log(np.linalg.norm(rates(h_pm, Zp, 1, 1), axis=0)))
    d_fd = (logR[0] - logR[1]) / 2e-5
    ver['lin_nonuniform_ref_matrix_vs_fd_max_abs'] = float(np.max(np.abs(d_mat - d_fd)))
    ver['lin_nonuniform_ref_shift_invariance_max_abs'] = float(np.max(np.abs(d_mat - d_shift)))
    print(f'   non-uniform reference: |matrix - finite diff| = {ver["lin_nonuniform_ref_matrix_vs_fd_max_abs"]:.1e}, '
          f'|q vs q+1| = {ver["lin_nonuniform_ref_shift_invariance_max_abs"]:.1e}')
    out['harmonics'] = np.array([[kernel_harmonic(p, m) for m in (1, 2, 3)] for p in (1, 2, 4)])

    # ---- 3. Manuscript environments: theta sweep ----
    print('3. Manuscript environments A/B/C, sweep of theta / m0')
    configs = [(M, a, a) for M in M_VALUES for a in (1, 2)] + [(1, 1, 2)]
    identity_err = 0.0
    kkt_worst = 0.0
    for (M, a, b) in configs:
        key = f'M{M}_a{a}_b{b}'
        m0 = unadapted_mean_rate(Z, unif, M, a)
        rows = []
        for frac in theta_fracs:
            theta = frac * m0
            res = adapt_and_probe(drive, grid, theta, M, a, b)
            pl = power_law_test(res['R'], P_probe)
            n_pin = sum(int(np.sum(res['h'][env] >= 1)) for env in ENVIRONMENTS)
            for env in ENVIRONMENTS:
                free = res['h'][env] < 1
                if free.any():
                    identity_err = max(identity_err, np.max(np.abs(res['r_pref'][env][free] * res['ptilde'][env][free] / theta - 1)))
                kkt_worst = max(kkt_worst, res['kkt'][env]['free_resid'], max(0.0, res['kkt'][env]['pinned_excess']))
            A0 = np.sum((solve_equalization(Z, unif, theta, M, a)[0][:, None] * Z) ** 2, axis=0)
            rho = float(np.mean(M * A0 / (SIGMA ** 2 + M * A0)))
            rows.append((frac, theta, pl['beta_in'], pl['r2_in'], pl['beta'], pl['r2'], n_pin, rho,
                         beta_fourier(rho, a, b)))
            if abs(frac - THETA_SCATTER) < 1e-9 or (smoke and frac == theta_fracs[min(2, len(theta_fracs) - 1)]):
                out[f'scatter_{key}_x'], out[f'scatter_{key}_y'] = pl['x'], pl['y']
                xt = np.concatenate([np.log10(res['ptilde'][X] / res['ptilde'][Y]) for X, Y in PAIRS])
                yt = np.concatenate([np.log10(res['r_pref'][X] / res['r_pref'][Y]) for X, Y in PAIRS])
                out[f'collapse_{key}_x'], out[f'collapse_{key}_y'] = xt, yt
                out[f'collapse_{key}_xraw'] = np.concatenate([np.log10(P_probe[X] / P_probe[Y]) for X, Y in PAIRS])
                out[f'gains_{key}'] = np.stack([1 / res['h'][env] - 1 for env in ENVIRONMENTS])
        out[f'sweep_{key}'] = np.array(rows)
        out[f'm0_{key}'] = m0
        r = np.array(rows)
        k3 = np.argmin(np.abs(r[:, 0] - THETA_SCATTER))
        print(f'   {key}: m0 = {m0:.4f}; at theta/m0 = {r[k3, 0]:.2f}: beta_in = {r[k3, 2]:.3f} (R2 {r[k3, 3]:.3f}), '
              f'full {r[k3, 4]:.3f} (R2 {r[k3, 5]:.3f}), pinned {int(r[k3, 6])}/39; '
              f'max |beta_in| over sweep {np.max(np.abs(r[:, 2])):.3f}')
    ver['identity_ptilde_max_rel_err'] = float(identity_err)
    ver['kkt_worst'] = float(kkt_worst)
    print(f'   identity r_n(phi_n) = theta / p~_n: max rel err {identity_err:.2e}; worst KKT residual {kkt_worst:.2e}')

    # Fixed absolute theta: small (M = 1) vs large (M = 6) stimulus, a = b = 1
    abs_rows = []
    for theta in THETA_ABS:
        for M in (1, 6):
            res = adapt_and_probe(drive, grid, theta, M, 1, 1)
            pl = power_law_test(res['R'], P_probe)
            n_pin = sum(int(np.sum(res['h'][env] >= 1)) for env in ENVIRONMENTS)
            abs_rows.append((theta, M, theta / unadapted_mean_rate(Z, unif, M, 1), pl['beta_in'], pl['r2_in'],
                             pl['beta'], pl['r2'], n_pin))
            print(f'   theta = {theta}: M={M} (theta/m0 = {abs_rows[-1][2]:.2f}) beta_in {pl["beta_in"]:.3f} '
                  f'R2_in {pl["r2_in"]:.3f} | full {pl["beta"]:.3f} R2 {pl["r2"]:.3f} | pinned {n_pin}/39')
    out['abs_theta_table'] = np.array(abs_rows)

    # ---- 4. Tuning-width sweep (M = 1, theta = THETA_SCATTER m0) ----
    print('4. Tuning-width sweep')
    width_rows = []
    for tw in widths:
        dr = make_drive(tuning_width=tw)
        Zw = dr(grid)
        for a in (1, 2):
            m0 = unadapted_mean_rate(Zw, unif, 1, a)
            theta = THETA_SCATTER * m0
            res = adapt_and_probe(dr, grid, theta, 1, a, a)
            pl = power_law_test(res['R'], P_probe)
            h0, _, _ = solve_equalization(Zw, unif, theta, 1, a)
            A0 = np.sum((h0[:, None] * Zw) ** 2, axis=0)
            rho = float(np.mean(A0 / (SIGMA ** 2 + A0)))
            n_pin = sum(int(np.sum(res['h'][env] >= 1)) for env in ENVIRONMENTS)
            width_rows.append((tw, a, pl['beta_in'], pl['r2_in'], pl['beta'], pl['r2'], n_pin, rho,
                               beta_fourier(rho, a, a, tuning_width=tw)))
            print(f'   w={tw:.2f} a={a}: beta_in {pl["beta_in"]:.3f} (R2 {pl["r2_in"]:.3f}) full {pl["beta"]:.3f} '
                  f'(R2 {pl["r2"]:.3f}) pinned {n_pin}/39 | weak-bias theory {width_rows[-1][-1]:.3f}')
    out['width_table'] = np.array(width_rows)

    # ---- 5. Verification of the equilibrium ----
    print('5. Verification')
    # 5a. Grid convergence of the a = 1, M = 1 result at THETA_SCATTER
    m0 = unadapted_mean_rate(Z, unif, 1, 1)
    b40 = power_law_test(adapt_and_probe(drive, grid, THETA_SCATTER * m0, 1, 1, 1)['R'], P_probe)
    grid80 = stimulus_grid(2 * GRID_PER_NEURON)
    m0_80 = unadapted_mean_rate(drive(grid80), np.full(grid80.size, 1 / grid80.size), 1, 1)
    b80 = power_law_test(adapt_and_probe(drive, grid80, THETA_SCATTER * m0_80, 1, 1, 1)['R'], P_probe)
    ver['grid_beta_in_40_vs_80'] = [b40['beta_in'], b80['beta_in']]
    print(f'   grid convergence: beta_in {b40["beta_in"]:.6f} (40/neuron) vs {b80["beta_in"]:.6f} (80/neuron)')

    # 5b. Averaged gain ODE from g = 0 and from random g0 vs the fixed-point solver; Jacobian
    rng = np.random.default_rng(SEED_QUASI)
    ode_err, max_eig = 0.0, -np.inf
    slowest = {}   # slowest relaxation time of the averaged gain dynamics, in units of tau_g
    masses = environment_masses(grid)
    for M in M_VALUES:
        for a in (1, 2):
            theta = THETA_SCATTER * unadapted_mean_rate(Z, unif, M, a)
            for env, w in masses.items():
                h, _, _ = solve_equalization(Z, w, theta, M, a)
                g_star = 1 / h - 1
                for g0 in (np.zeros(N_RF), rng.uniform(0, 3 * g_star.max(), N_RF)):
                    g_ode, _ = integrate_averaged_gains(Z, w, theta, M, a, g0)
                    ode_err = max(ode_err, np.max(np.abs(g_ode - g_star)) / max(1.0, g_star.max()))
                if np.any(g_star > 0):
                    J = averaged_jacobian(Z, w, M, a, g_star)
                    max_eig = max(max_eig, np.max(np.linalg.eigvals(J).real))
                    slowest[f'M{M}_a{a}_{env}'] = float(-1 / np.max(np.linalg.eigvals(J).real))
    ver['averaged_ode_vs_solver_max_err'] = float(ode_err)
    ver['averaged_jacobian_max_real_eig'] = float(max_eig)
    ver['slowest_gain_mode_over_tau_g'] = slowest
    print('   slowest averaged-gain mode (units of tau_g) at theta = 0.3 m0: '
          + ', '.join(f'{k} {v:.0f}' for k, v in slowest.items() if k.endswith('_A')))
    print(f'   averaged gain ODE vs solver: max |g_ode - g*| / max(1, max g*) = {ode_err:.2e}; '
          f'max Re(eig) of d<r>/dg at g* = {max_eig:.3e} (< 0: stable)')

    # 5c. Quasi-static stochastic adaptation (finite tau_g, 30-ms presentations)
    quasi = {}
    theta = THETA_SCATTER * m0
    for env in ENVIRONMENTS:
        h, _, _ = solve_equalization(Z, masses[env], theta, 1, 1)
        g_star = 1 / h - 1
        for tau_g in TAU_G_QUASI:
            g_hist = quasi_static_adaptation(drive, env, theta, 1, 1, tau_g, n_pres, burn_in, SEED_QUASI)
            tail = g_hist[burn_in:]
            g_mean, g_sd = tail.mean(axis=0), tail.std(axis=0)
            rel = (g_mean - g_star) / np.maximum(g_star, 1e-12)
            quasi[f'{env}_tau{int(tau_g)}'] = dict(g_star=g_star.tolist(), g_mean=g_mean.tolist(), g_sd=g_sd.tolist(),
                                                   max_rel_dev=float(np.max(np.abs(rel))),
                                                   max_rel_sd=float(np.max(g_sd / np.maximum(g_star, 1e-12))))
            if env == 'A' and tau_g == TAU_G_QUASI[0]:
                out['quasi_A_g_hist'] = g_hist[::20]
                out['quasi_A_g_star'] = g_star
            print(f'   quasi-static env {env}, tau_g {tau_g:g} ms: max |<g> - g*| / g* = {np.max(np.abs(rel)):.3f}, '
                  f'max sd(g)/g* = {np.max(g_sd / g_star):.3f}')
    ver['quasi_static'] = quasi

    # 5d. Full RK4 circuit started at g*
    circ = {}
    for env in ENVIRONMENTS:
        h, _, _ = solve_equalization(Z, masses[env], theta, 1, 1)
        g_star = 1 / h - 1
        t0 = time.time()
        c = circuit_check(drive, env, theta, g_star, circuit_seconds, SEED_CIRCUIT)
        avg_vs_fp = (c['avg'] - c['fixed_point']).mean(axis=1) / theta
        end_vs_fp = np.max(np.abs(c['end'] - c['fixed_point']) / np.maximum(c['fixed_point'], 1e-3))
        mean_rate_vs_theta = c['avg'].mean(axis=1) / theta - 1
        drift = (c['g_end'] - g_star) / g_star
        circ[env] = dict(rate_bias_30ms_avg_minus_fixed_point_over_theta=avg_vs_fp.tolist(),
                         end_of_presentation_max_rel_err=float(end_vs_fp),
                         mean_rate_over_theta_minus_1=mean_rate_vs_theta.tolist(),
                         gain_rel_drift=drift.tolist(), seconds=circuit_seconds, tau_g=c['tau_g'],
                         wall_s=time.time() - t0)
        if env == 'A':
            out['circuit_A_g_sub'] = c['g_sub']
            out['circuit_A_g_star'] = g_star
        print(f'   circuit env {env} ({circuit_seconds:g} s, {time.time() - t0:.0f} s wall): '
              f'end-of-presentation vs fixed point max rel err {end_vs_fp:.2e}; '
              f'30-ms-average minus fixed point = {np.mean(avg_vs_fp):+.4f} theta (range {avg_vs_fp.min():+.4f}..{avg_vs_fp.max():+.4f}); '
              f'mean rate / theta - 1 = {np.mean(mean_rate_vs_theta):+.3f} (sd over neurons {np.std(mean_rate_vs_theta):.3f}); '
              f'gain drift {np.mean(drift):+.4f}')
    # Transient correction: in the circuit the gain rule equalizes the 30-ms-averaged rate, i.e.
    # E_p[y_fixed_point,n] = theta - bias_n with bias_n measured above; re-solve with these
    # per-neuron targets and compare the power-law fit with the analytic one.
    R_fp, R_corr = {}, {}
    for env in ENVIRONMENTS:
        bias = np.array(circ[env]['rate_bias_30ms_avg_minus_fixed_point_over_theta']) * theta
        h_fp, _, _ = solve_equalization(Z, masses[env], theta, 1, 1)
        h_c, _, _ = solve_equalization(Z, masses[env], theta - bias, 1, 1)
        R_fp[env] = np.linalg.norm(rates(h_fp, Zp, 1, 1), axis=0)
        R_corr[env] = np.linalg.norm(rates(h_c, Zp, 1, 1), axis=0)
    pl_fp, pl_corr = power_law_test(R_fp, P_probe), power_law_test(R_corr, P_probe)
    ver['circuit_transient_corrected_fit'] = dict(
        analytic=dict(beta_in=pl_fp['beta_in'], r2_in=pl_fp['r2_in'], beta=pl_fp['beta'], r2=pl_fp['r2']),
        corrected=dict(beta_in=pl_corr['beta_in'], r2_in=pl_corr['r2_in'], beta=pl_corr['beta'], r2=pl_corr['r2']))
    print(f'   transient-corrected targets: beta_in {pl_fp["beta_in"]:.3f} -> {pl_corr["beta_in"]:.3f} '
          f'(R2_in {pl_fp["r2_in"]:.3f} -> {pl_corr["r2_in"]:.3f}); full {pl_fp["beta"]:.3f} -> {pl_corr["beta"]:.3f}')
    ver['circuit'] = circ
    print(f'Done in {time.time() - t_start:.0f} s')

    if smoke:
        print('(smoke run: nothing saved)')
        return out, ver
    os.makedirs(RESULTS_DIR, exist_ok=True)
    np.savez(os.path.join(RESULTS_DIR, 'power_law_equalization.npz'), probes=PROBES, theta_fracs=theta_fracs,
             widths=widths, **{k: v for k, v in out.items()})
    params = dict(
        script='analysis/power_law_equalization.py',
        date=datetime.datetime.now().isoformat(timespec='seconds'),
        git_commit=git_commit(), git_dirty=git_dirty(),
        seeds=dict(quasi_static=SEED_QUASI, circuit=SEED_CIRCUIT),
        model=dict(N_RF=N_RF, sigma=SIGMA, contrast=CONTRAST, tuning_width=TUNING_WIDTH, W_yv='identity',
                   N_matrix='all ones', M_values=list(M_VALUES), drive_scale_N_SETS=N_SETS),
        rule='tau_g dg/dt = floor(y)^a - theta, g >= 0',
        analysis=dict(grid_per_neuron=GRID_PER_NEURON, probes='13 neuron preferences', pairs=PAIRS,
                      fit_range=FIT_RANGE, environments=ENVIRONMENTS, theta_scatter=THETA_SCATTER,
                      theta_abs=list(THETA_ABS), lin_eps=LIN_EPS),
        verification_sims=dict(stim_ms=STIM_MS, tau_g_quasi=list(TAU_G_QUASI), quasi_presentations=n_pres,
                               quasi_burn_in=burn_in, circuit_seconds=circuit_seconds, dt_ms=DT,
                               circuit_tau_g_ms=circ['A']['tau_g']),
        sweep_columns=['theta/m0', 'theta', 'beta_in', 'R2_in', 'beta_full', 'R2_full', 'n_pinned_of_39',
                       'rho_uniform', 'beta_weak_bias_theory'],
        width_columns=['tuning_width', 'a', 'beta_in', 'R2_in', 'beta_full', 'R2_full', 'n_pinned_of_39',
                       'rho_uniform', 'beta_weak_bias_theory'],
        abs_theta_columns=['theta', 'M', 'theta/m0', 'beta_in', 'R2_in', 'beta_full', 'R2_full', 'n_pinned_of_39'],
        lin_columns=['M', 'a', 'b', 'theta/m0', 'rho', 'rho_pred', 'beta_numeric', 'beta_matrix', 'beta_fourier'],
        verification=ver,
    )
    with open(os.path.join(RESULTS_DIR, 'params.json'), 'w') as f:
        json.dump(params, f, indent=2, default=float)
    print(f'Saved to {RESULTS_DIR}')
    return out, ver


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true', help='coarse grids, short circuit run, nothing saved')
    main(smoke=parser.parse_args().smoke)
