'''
power_law_normalization.py

How normalization bends a power law of adaptation, and whether the gain-modulated circuit can
implement a power law imposed by a normative rule.

Part A - normative adaptation, then normalization (exact).
    A normative rule sets the pre-normalization population magnitude to a power law of stimulus
    probability, A(s) = ||z'(s)|| = C p(s)^beta, by scaling each stimulus's drive (z' = kappa(s) z).
    With an all-ones normalization pool over M identically driven RFs, Eq. y_steady gives, for ANY
    adapted drive z',
        R(s) = ||y(s)|| = A / sqrt(sigma^2 + M A^2)                        (lemma)
    so the normalized magnitudes follow in closed form:
        log R_X/R_Y = beta x - 1/2 log[(1 + (p_c/p_X)^(2|beta|)) / (1 + (p_c/p_Y)^(2|beta|))],
        p_c = (C sqrt(M) / sigma)^(1/|beta|),     local exponent beta / (1 + (p_c/p)^(2|beta|)).
    The scale C is fixed by "adaptation only suppresses": the rarest probe (over the three
    environments) is unadapted, A = A_0 = ||z||. Then log10(p_c/p_min) = log10(sqrt(M) A_0/sigma)/|beta|.
    For the circuit with any g >= 0, T = (I + W D(g) W^T)^-1 <= I, so A(s) <= A_0 and
    R(s) <= R_0 = A_0/sqrt(sigma^2 + M A_0^2) < 1/sqrt(M) (exact bound, checked numerically).

Part B - can the circuit implement it, and with what marginal targets?
    Labeled lines (exact): the normative state is reachable (diagonal T, h <= 1) and is an
    equilibrium of the variance rule iff theta_i = p_i (1 - p_i) R_i^2, R_i = R(C p_i^beta).
    Broad tuning: the circuit's adapted magnitude is A(s)^2 = z(s)^T T^2 z(s). Reference fits of
    A(s) = C p(s)^beta by (i) any symmetric T and (ii) any 0 < T <= I (suppression only), with z'
    unconstrained (formula level), and (iii) the circuit T(g), g >= 0, on the N13_mercedes_K182 frame
    with z' >= 0 enforced, so the fitted circuit state is a valid fixed point.
    Marginal targets: (a) idealized, from the exact normative responses y(s) = R(s) n(s), n = z/||z||,
        theta_i = Var_p[w_i . y(s)] = E_p[R^2 (w_i.n)^2] - E_p[R (w_i.n)]^2
    which no fixed T can realize under broad tuning; (b) self-consistent, the marginal variances of
    the best valid circuit state g*, which make g* an equilibrium of Eq. dg. Both are compared with
    the circuit's current uniform targets diag(W^T Sigma_uniform W).
    Part A cases: M1 (small stimulus), M6 (large, all sets adapted), P (power_law.py's protocol:
    adapt small, probe large, unadapted surround adds B = 5 A_0^2 to the pool).

Derivation and results: docs/power_law_normalization.md.
Outputs: results/power_law_normalization/ (power_law_normalization.npz, params.json).
Figures: figures/fig_power_law_normalization.py (Part A), figures/fig_power_law_targets.py (Part B).

Run from ORGaNICs_Whitening/:
    python analysis/power_law_normalization.py           # about 1 min
    python analysis/power_law_normalization.py --smoke   # fewer fits, not saved
'''

import argparse
import datetime
import json
import os
import sys
import time

for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_var, '2')   # do not use every core (set before numpy loads BLAS)

import numpy as np
from scipy.optimize import minimize

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, 'analysis'))

from power_law import ENVIRONMENTS_ABC as ENVIRONMENTS, von_mises_orientation_density, fit_power_law   # noqa: E402
from power_law_equalization import (make_drive, PROBES, PAIRS, git_commit, git_dirty,  # noqa: E402
                                    N_RF, SIGMA, CONTRAST)

BETAS = (-0.15, -0.31, -0.4)       # normative exponents (-0.31: the manuscript's fitted value)
BETA_MAIN = -0.31
M_VALUES = (1, 6)                  # small (cRF only) and large (cRF + 5 surround sets) stimuli
# Normalization cases (label, M, surround term B in units of A_0^2):
#   M1  small stimulus, adapted and probed in the cRF only
#   M6  large stimulus, adapted and probed in cRF + surround (all six sets adapt identically)
#   P   power_law.py's protocol: adapt with small stimuli (surround sees only a constant baseline,
#       so its gains go to 0), probe with large ones -> the unadapted surround adds B = 5 A_0^2
CASES = (('M1', 1, 0.0), ('M6', 6, 0.0), ('P', 1, 5.0))
FIT_RANGES = np.round(np.arange(0.25, 2.01, 0.05), 3)   # fit within |log10 p ratio| <= X
CONTRASTS = (0.1, 0.2, 0.4, 0.8, 1.0)
FRAME_PATH = os.path.join(REPO_ROOT, 'data/frames/N13_mercedes_K182_Frame.csv')
TARGET_COV_PATH = os.path.join(REPO_ROOT, 'data/target_covs/uniform_target_covariance_mid_c.csv')
CIRCUIT_STARTS = (0.01, 0.05, 0.3, 1.0)   # initial uniform gains for the valid circuit fits
GRID_PER_NEURON = 8                # stimulus grid for Part B fits and targets (104 orientations)
FIT_BETAS = (-0.15, -0.31, -0.5)
SEED = 20261126
RESULTS_DIR = os.path.join(REPO_ROOT, 'results', 'power_law_normalization')


# =============================================================================================
# Part A: closed forms
# =============================================================================================

def normalized_magnitude(A, M, sigma=None, B=0.0):
    '''Lemma (Eq. y_steady, all-ones pool, z' >= 0): the cRF magnitude is
    ||y_cRF|| = A / sqrt(sigma^2 + B + M A^2), where M sets (cRF included) carry drive of magnitude A
    and B = sum of ||z'||^2 over the other sets (B = 5 A_0^2 for an unadapted, fully driven surround).'''
    sigma = SIGMA if sigma is None else sigma
    return A / np.sqrt(sigma ** 2 + B + M * A ** 2)


def p_critical(C, beta, M, sigma=None):
    '''Crossover probability, sqrt(M) C p_c^beta = sigma: below p_c normalization flattens the power law
    (the local exponent is beta/2 at p = p_c).'''
    sigma = SIGMA if sigma is None else sigma
    return (C * np.sqrt(M) / sigma) ** (1 / abs(beta))


def local_exponent(p, p_c, beta):
    '''d log R / d log p after normalization = beta (1 - M R^2) = beta / (1 + (p_c/p)^(2|beta|)).'''
    return beta / (1 + (p_c / p) ** (2 * abs(beta)))


def ratio_after(pX, pY, beta, p_c):
    '''Exact log10 R_X/R_Y after normalization for A = C p^beta.'''
    k = 2 * abs(beta)
    return beta * np.log10(pX / pY) - 0.5 * np.log10((1 + (p_c / pX) ** k) / (1 + (p_c / pY) ** k))


def pooled(P, R):
    x = np.concatenate([np.log10(P[X] / P[Y]) for X, Y, *_ in PAIRS])
    y = np.concatenate([np.log10(R[X] / R[Y]) for X, Y, *_ in PAIRS])
    return x, y


def fits_vs_range(x, y):
    rows = []
    for X in FIT_RANGES:
        keep = np.abs(x) <= X + 1e-12
        b, r2 = fit_power_law(x[keep], y[keep])
        rows.append((X, b, r2, int(keep.sum())))
    return np.array(rows)


# =============================================================================================
# Part B: circuit representability and targets
# =============================================================================================

def circuit_T(W, g):
    '''Eq. z_prime: T = (I + W D(g) W^T)^-1.'''
    return np.linalg.inv(np.eye(W.shape[0]) + (W * g) @ W.T)


def fit_circuit_valid(W, Z, A_target, lams=(1e1, 1e3, 1e5, 1e7), g0=0.05):
    '''Circuit gains g >= 0 fitting A(s) = C p^beta while keeping z' = T(g) z >= 0, so that Eq.
    y_steady (and the lemma) hold exactly at the fitted state: penalty 0.5 lam sum min(z', 0)^2,
    continued over increasing lam with warm starts. d z'_s / d g_i = -T w_i (w_i . z'_s).'''
    g = np.full(W.shape[1], g0)
    for lam in lams:
        def fg(g):
            T = circuit_T(W, g)
            U = T @ Z
            V = T @ U
            A2 = np.sum(U ** 2, axis=0)
            r = 0.5 * np.log(A2) - np.log(A_target)
            J = -((V.T @ W) * (U.T @ W)) / A2[:, None]
            neg = np.minimum(U, 0.0)
            pen_grad = -lam * np.sum((W.T @ (T @ neg)) * (W.T @ U), axis=1)
            return 0.5 * np.sum(r ** 2) + 0.5 * lam * np.sum(neg ** 2), J.T @ r + pen_grad
        g = minimize(fg, g, jac=True, method='L-BFGS-B', bounds=[(0, None)] * W.shape[1],
                     options=dict(maxiter=20000, ftol=1e-15, gtol=1e-12)).x
    U = circuit_T(W, g) @ Z
    err = float(np.sqrt(np.mean((np.log(np.linalg.norm(U, axis=0)) - np.log(A_target)) ** 2)))
    return g, err, float(U.min())


def fit_symmetric(Z, A_target):
    '''Any symmetric T (no sign or norm constraint).'''
    n = Z.shape[0]
    iu = np.triu_indices(n)

    def unpack(x):
        T = np.zeros((n, n))
        T[iu] = x
        return T + T.T - np.diag(np.diag(T))

    def fg(x):
        T = unpack(x)
        U = T @ Z
        A2 = np.sum(U ** 2, axis=0)
        r = 0.5 * np.log(A2) - np.log(A_target)
        G = (U * (r / A2)[None, :]) @ Z.T
        G = G + G.T - np.diag(np.diag(G))
        return 0.5 * np.sum(r ** 2), G[iu]
    sol = minimize(fg, 0.5 * np.eye(n)[iu], jac=True, method='L-BFGS-B',
                   options=dict(maxiter=50000, ftol=1e-15, gtol=1e-12))
    return unpack(sol.x), float(np.sqrt(2 * sol.fun / Z.shape[1]))


def fit_suppressive(Z, A_target, seed, n_starts=3):
    '''Any suppression-only transform 0 < T <= I, parametrized T = (I + L L^T)^-1.'''
    n = Z.shape[0]
    il = np.tril_indices(n)

    def fg(x):
        L = np.zeros((n, n))
        L[il] = x
        T = np.linalg.inv(np.eye(n) + L @ L.T)
        U = T @ Z
        V = T @ U
        A2 = np.sum(U ** 2, axis=0)
        r = 0.5 * np.log(A2) - np.log(A_target)
        GM = -(V * (r / A2)[None, :]) @ U.T
        GM = 0.5 * (GM + GM.T)
        return 0.5 * np.sum(r ** 2), (2 * GM @ L)[il]
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_starts):
        sol = minimize(fg, rng.normal(0, 0.3, il[0].size), jac=True, method='L-BFGS-B',
                       options=dict(maxiter=50000, ftol=1e-15, gtol=1e-12))
        if best is None or sol.fun < best.fun:
            best = sol
    return float(np.sqrt(2 * best.fun / Z.shape[1]))


def normative_targets(W, Z, w, R):
    '''theta_i = Var_w[w_i . y(s)], y(s) = R(s) n(s), n = z/||z||; also returns the second-moment
    form E[R^2 (w.n)^2] - E[R (w.n)]^2 computed separately (identity check).'''
    n_dir = Z / np.linalg.norm(Z, axis=0)
    Y = n_dir * R[None, :]
    j = W.T @ Y
    mu = j @ w
    theta = ((j - mu[:, None]) ** 2) @ w
    proj = W.T @ n_dir
    theta_form = (proj ** 2 * R[None, :] ** 2) @ w - ((proj * R[None, :]) @ w) ** 2
    return theta, theta_form


# =============================================================================================
# Main
# =============================================================================================

def main(smoke=False):
    t0 = time.time()
    drive = make_drive()
    Zp = drive(PROBES)
    A0 = float(np.linalg.norm(Zp, axis=0).mean())
    assert np.allclose(np.linalg.norm(Zp, axis=0), A0)
    P = {e: von_mises_orientation_density(PROBES, np.deg2rad(c), k) for e, (c, k) in ENVIRONMENTS.items()}
    p_min = min(v.min() for v in P.values())
    out, ver = {}, {}
    print(f'A_0 = ||z|| = {A0:.4f}, sigma = {SIGMA}, p_min (probes) = {p_min:.4g}, '
          f'span of probe densities {np.log10(max(v.max() for v in P.values()) / p_min):.2f} decades')

    # ---- Part A ----
    print('Part A: normative power law, then normalization')
    # A1. Lemma against the model's own offline fixed point (V1Dynamics_Surround, gains zero,
    # stimulus kappa(s) z(s) in M sets, zero elsewhere)
    from simulation import V1Dynamics_Surround
    from tunings import V1Tunings
    from response_tools import get_response_offline
    from types import SimpleNamespace
    lemma_err = 0.0
    for M in M_VALUES:
        n_sets = max(M, 2)
        dyn = V1Dynamics_Surround(V1Tunings(N=N_RF), SimpleNamespace(W=np.eye(N_RF), dim=N_RF, K=N_RF), N_RF=N_RF,
                                  N_SETS=n_sets, target_covariance_path=TARGET_COV_PATH)
        kappa = np.random.default_rng(SEED).uniform(0.05, 1.0, PROBES.size)
        zprime = Zp * kappa[None, :]
        stim = np.concatenate([zprime] * M + [np.zeros_like(zprime)] * (n_sets - M), axis=0)
        y = get_response_offline(dyn, stim, np.zeros((N_RF * n_sets,) * 2), rectify=False)[:N_RF]
        lemma_err = max(lemma_err, np.max(np.abs(np.linalg.norm(y, axis=0)
                                                  / normalized_magnitude(np.linalg.norm(zprime, axis=0), M) - 1)))
    # power_law.py protocol: cRF adapted (kappa z), five surround sets unadapted (z)
    dyn = V1Dynamics_Surround(V1Tunings(N=N_RF), SimpleNamespace(W=np.eye(N_RF), dim=N_RF, K=N_RF), N_RF=N_RF,
                              N_SETS=6, target_covariance_path=TARGET_COV_PATH)
    stim = np.concatenate([zprime] + [Zp] * 5, axis=0)
    y = get_response_offline(dyn, stim, np.zeros((N_RF * 6,) * 2), rectify=False)[:N_RF]
    lemma_err = max(lemma_err, np.max(np.abs(np.linalg.norm(y, axis=0)
                                              / normalized_magnitude(np.linalg.norm(zprime, axis=0), 1, B=5 * A0 ** 2) - 1)))
    ver['lemma_vs_offline_fixed_point_max_rel_err'] = float(lemma_err)
    print(f'   lemma ||y|| = A/sqrt(sigma^2 + B + M A^2) vs get_response_offline (M = 1, 6; protocol P): '
          f'max rel err {lemma_err:.1e}')

    # A2. Before / after for the manuscript environments; closed form vs direct evaluation
    closed_err, loc_err = 0.0, 0.0
    for beta in BETAS:
        C = A0 * p_min ** abs(beta)
        for label, M, B_units in CASES:
            sig_eff = np.sqrt(SIGMA ** 2 + B_units * A0 ** 2)
            p_c = p_critical(C, beta, M, sigma=sig_eff)
            R_pre = {e: C * P[e] ** beta for e in P}
            R_post = {e: normalized_magnitude(R_pre[e], M, sigma=sig_eff) for e in P}
            x, y_pre = pooled(P, R_pre)
            _, y_post = pooled(P, R_post)
            pX = np.concatenate([P[X] for X, Y in PAIRS])
            pY = np.concatenate([P[Y] for X, Y in PAIRS])
            closed_err = max(closed_err, np.max(np.abs(ratio_after(pX, pY, beta, p_c) - y_post)))
            pg = np.logspace(-3, 0.5, 200)
            num = np.gradient(np.log(normalized_magnitude(C * pg ** beta, M, sigma=sig_eff)), np.log(pg))
            loc_err = max(loc_err, np.max(np.abs(num[1:-1] - local_exponent(pg, p_c, beta)[1:-1])))
            key = f'b{abs(beta):.2f}_{label}'
            out[f'x_{key}'], out[f'ypre_{key}'], out[f'ypost_{key}'] = x, y_pre, y_post
            out[f'fits_pre_{key}'] = fits_vs_range(x, y_pre)
            out[f'fits_post_{key}'] = fits_vs_range(x, y_post)
            out[f'pc_{key}'] = p_c
            out[f'C_{key}'] = C
            f = out[f'fits_post_{key}']
            i1, i2 = np.argmin(np.abs(f[:, 0] - 1)), len(f) - 1
            print(f'   beta {beta}, {label}: p_c = {p_c:.3g} ({np.log10(p_c / p_min):+.2f} decades above p_min); '
                  f'after normalization |x|<=1: beta {f[i1, 1]:.3f} R2 {f[i1, 2]:.3f}; '
                  f'all (|x|<=2): beta {f[i2, 1]:.3f} R2 {f[i2, 2]:.3f}')
    ver['ratio_closed_form_max_abs_err'] = float(closed_err)
    ver['local_exponent_formula_max_abs_err'] = float(loc_err)
    print(f'   closed-form ratio vs direct: {closed_err:.1e}; local exponent formula vs numerical derivative: {loc_err:.1e}')

    # A3. Breakdown scale vs contrast and stimulus size. Convention: at every contrast the rarest
    # probe (same p_min) is unadapted, C = A_0(c) p_min^|beta|, so log10(p_c/p_min) =
    # log10(sqrt(M) A_0 / sigma_eff) / |beta|. Case ids: 1 = M1, 6 = M6, 0 = protocol P.
    gen_scale = A0 / CONTRAST
    pc_table = []
    for label, M, B_units in CASES:
        for c in CONTRASTS:
            a0 = gen_scale * c
            sig_eff = np.sqrt(SIGMA ** 2 + B_units * a0 ** 2)
            pc_table.append((M if label != 'P' else 0, c, np.log10(np.sqrt(M) * a0 / sig_eff) / abs(BETA_MAIN)))
    out['pc_table'] = np.array(pc_table)
    print('   log10(p_c / p_min) at beta = -0.31 (negative: no bending above the rarest stimulus):')
    for cid, name in ((1, 'M1'), (6, 'M6'), (0, 'P ')):
        print(f'     {name}: ' + ', '.join(f'c={c:g}: {v:+.2f}' for MM, c, v in pc_table if MM == cid))

    # A4. Exact bound for the circuit: any g >= 0 gives ||T z|| <= ||z||, hence R <= R_0
    from simulation import Frame
    W = Frame(csv_path=FRAME_PATH).W
    rng = np.random.default_rng(SEED)
    worst = -np.inf
    for _ in range(200):
        g = rng.exponential(rng.uniform(0.01, 10), W.shape[1]) * (rng.random(W.shape[1]) < rng.uniform(0.05, 1))
        A = np.linalg.norm(circuit_T(W, g) @ Zp, axis=0)
        worst = max(worst, np.max(A / A0))
    ver['circuit_bound_max_A_over_A0_random_gains'] = float(worst)
    print(f'   circuit bound: max ||T(g) z|| / ||z|| over 200 random g >= 0: {worst:.6f} (<= 1)')

    # ---- Part B ----
    print('Part B: circuit implementation and targets')
    # B1. Labeled lines: targets theta(p) = p (1 - p) R(C p^beta)^2
    p_line = np.logspace(-3, np.log10(0.5), 300)
    for beta in FIT_BETAS:
        C = A0 * p_min ** abs(beta)
        for M in M_VALUES:
            out[f'll_theta_b{abs(beta):.2f}_M{M}'] = p_line * (1 - p_line) * normalized_magnitude(C * p_line ** beta, M) ** 2
    out['ll_p'] = p_line
    # Check: a labeled-line circuit (diagonal T) at h_i = C p_i^beta / A0 has variance exactly theta_i
    pl = P['A'] / P['A'].sum()
    C = A0 * pl.min() ** abs(BETA_MAIN)
    h = C * pl ** BETA_MAIN / A0
    assert np.all(h <= 1 + 1e-12)
    Zll = A0 * np.eye(N_RF)
    zp = h[:, None] * Zll
    y = zp / np.sqrt(SIGMA ** 2 + np.sum(zp ** 2, axis=0))
    mu = y @ pl
    var = ((y - mu[:, None]) ** 2) @ pl
    theta_ll = pl * (1 - pl) * normalized_magnitude(C * pl ** BETA_MAIN, 1) ** 2
    ver['labeled_line_target_max_rel_err'] = float(np.max(np.abs(var / theta_ll - 1)))
    print(f'   labeled-line targets theta = p(1-p) R^2 vs direct variance: {ver["labeled_line_target_max_rel_err"]:.1e}')

    # B2. Representability with broad tuning
    grid = np.linspace(0, np.pi, N_RF * GRID_PER_NEURON, endpoint=False)
    Zg = drive(grid)
    Pg = {e: von_mises_orientation_density(grid, np.deg2rad(c), k) for e, (c, k) in ENVIRONMENTS.items()}
    pg_min = min(v.min() for v in Pg.values())
    rep_rows = []
    fit_betas = FIT_BETAS[1:2] if smoke else FIT_BETAS
    for beta in fit_betas:
        C = A0 * pg_min ** abs(beta)
        for j, e in enumerate(ENVIRONMENTS):
            A_t = C * Pg[e] ** beta
            g, err_c, zmin = min((fit_circuit_valid(W, Zg, A_t, g0=g0) for g0 in CIRCUIT_STARTS),
                                 key=lambda f: f[1])   # best of several starts (local optima)
            T_sym, err_s = fit_symmetric(Zg, A_t)
            err_p = fit_suppressive(Zg, A_t, SEED + j)
            zprime = circuit_T(W, g) @ Zg
            ev = np.linalg.eigvalsh(T_sym)
            rep_rows.append((beta, j, A_t.max() / A_t.min(), err_s, err_p, err_c, ev.min(), ev.max(),
                             zmin, int(np.sum(g > 1e-6)), g.max()))
            if beta == BETA_MAIN:
                out[f'fit_A_target_{e}'] = A_t
                out[f'fit_A_circuit_{e}'] = np.linalg.norm(zprime, axis=0)
                out[f'fit_g_{e}'] = g
            print(f'   beta {beta} env {e}: A range {A_t.max() / A_t.min():.1f}x | rms log error: any symmetric T '
                  f'{err_s:.4f} (eig {ev.min():.1f}..{ev.max():.1f}), 0<T<=I {err_p:.4f} [both: z\' unconstrained]; '
                  f"circuit g>=0 with z' >= 0 {err_c:.4f} (min z' {zmin:+.1e}, {rep_rows[-1][-2]} gains > 0, max g {g.max():.1f})")
    out['rep_table'] = np.array(rep_rows)
    out['grid'] = grid

    # B3. Marginal targets implied by the normative responses (beta = -0.31, M = 1)
    C = A0 * pg_min ** abs(BETA_MAIN)
    Sigma_u = np.loadtxt(TARGET_COV_PATH, delimiter=',')
    theta_u = np.diag(W.T @ Sigma_u @ W)
    # unadapted uniform environment, same construction (R = R_0 everywhere)
    w_u = np.full(grid.size, 1 / grid.size)
    theta_u0, _ = normative_targets(W, Zg, w_u, np.full(grid.size, normalized_magnitude(A0, 1)))
    out['theta_uniform_file'] = theta_u
    out['theta_uniform_unadapted'] = theta_u0
    form_err = 0.0
    for e in ENVIRONMENTS:
        w = Pg[e] / Pg[e].sum()
        R = normalized_magnitude(C * Pg[e] ** BETA_MAIN, 1)
        th, th_form = normative_targets(W, Zg, w, R)
        form_err = max(form_err, np.max(np.abs(th / th_form - 1)))
        out[f'theta_{e}'] = th
        r = np.corrcoef(np.log(th), np.log(theta_u0))[0, 1]
        print(f'   targets env {e}: theta range {th.min():.2e}..{th.max():.2e}; '
              f'ratio to uniform-environment targets {np.min(th / theta_u0):.2f}..{np.max(th / theta_u0):.2f}; '
              f'log-correlation with them {r:.3f}')
        # Self-consistent targets: the marginal variances of the best valid circuit state g*, which make
        # g* an equilibrium of Eq. dg for its active gains (pinned gains: any theta_j >= Var_j).
        g_star = out[f'fit_g_{e}']
        zp_star = circuit_T(W, g_star) @ Zg
        y_star = np.maximum(zp_star / np.sqrt(SIGMA ** 2 + np.sum(zp_star ** 2, axis=0)), 0.0)
        j = W.T @ y_star
        th_sc = ((j - (j @ w)[:, None]) ** 2) @ w
        out[f'theta_sc_{e}'] = th_sc
        out[f'active_{e}'] = g_star > 1e-6
        act = g_star > 1e-6
        print(f'      self-consistent targets at the best valid circuit state: ratio to uniform-environment targets '
              f'{np.min(th_sc / theta_u0):.2f}..{np.max(th_sc / theta_u0):.2f} (active gains: '
              f'{np.min((th_sc / theta_u0)[act]):.2f}..{np.max((th_sc / theta_u0)[act]):.2f}); log-correlation with '
              f'the idealized targets {np.corrcoef(np.log(th_sc), np.log(th))[0, 1]:.3f}')
    # orientation of each frame vector: stimulus maximizing (w_i . n(s))^2
    n_dir = Zg / np.linalg.norm(Zg, axis=0)
    out['frame_orientation'] = grid[np.argmax((W.T @ n_dir) ** 2, axis=1)]
    out['frame_projection_strength'] = np.max((W.T @ n_dir) ** 2, axis=1)
    ver['target_second_moment_form_max_rel_err'] = float(form_err)
    print(f'   theta = E[R^2 (w.n)^2] - E[R w.n]^2 vs direct variance: {form_err:.1e}; '
          f'log-correlation of the file uniform targets with the unadapted uniform-environment targets: '
          f'{np.corrcoef(np.log(theta_u), np.log(theta_u0))[0, 1]:.3f}')
    print(f'Done in {time.time() - t0:.0f} s')

    if smoke:
        print('(smoke run: nothing saved)')
        return out, ver
    os.makedirs(RESULTS_DIR, exist_ok=True)
    np.savez(os.path.join(RESULTS_DIR, 'power_law_normalization.npz'), probes=PROBES, fit_ranges=FIT_RANGES,
             p_min=p_min, A0=A0, **out)
    params = dict(
        script='analysis/power_law_normalization.py',
        date=datetime.datetime.now().isoformat(timespec='seconds'),
        git_commit=git_commit(), git_dirty=git_dirty(), seed=SEED,
        model=dict(N_RF=N_RF, sigma=SIGMA, contrast=CONTRAST, A0=A0, M_values=list(M_VALUES),
                   frame=os.path.relpath(FRAME_PATH, REPO_ROOT), uniform_target=os.path.relpath(TARGET_COV_PATH, REPO_ROOT)),
        normative_rule='A(s) = ||z\'(s)|| = C p(s)^beta, C = A0 * p_min^|beta| (rarest probe unadapted)',
        betas=list(BETAS), fit_betas=list(fit_betas), fit_ranges=FIT_RANGES.tolist(), contrasts=list(CONTRASTS),
        environments=ENVIRONMENTS, grid_per_neuron=GRID_PER_NEURON,
        cases=[dict(label=l, M=m, B_over_A0sq=b) for l, m, b in CASES],
        rep_columns=['beta', 'env_index', 'A_dynamic_range', 'rms_log_err_symmetric_T', 'rms_log_err_suppressive_T',
                     'rms_log_err_circuit_valid', 'eig_min_symmetric_T', 'eig_max_symmetric_T',
                     'min_zprime_circuit_valid', 'n_gains_positive', 'max_gain'],
        pc_columns=['case (1: M1, 6: M6, 0: protocol P)', 'contrast', 'log10(p_c/p_min) at beta=-0.31'],
        fits_columns=['fit_range', 'beta', 'R2', 'n_points'],
        verification=ver)
    with open(os.path.join(RESULTS_DIR, 'params.json'), 'w') as f:
        json.dump(params, f, indent=2, default=float)
    print(f'Saved to {RESULTS_DIR}')
    return out, ver


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    main(smoke=parser.parse_args().smoke)
