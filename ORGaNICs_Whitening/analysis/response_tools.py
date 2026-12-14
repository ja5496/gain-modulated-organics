'''
response_tools.py

Shared helpers for probing V1Dynamics_Surround (simulation.py) with its adaptation gains
held fixed, plus the surround's settled baseline signal, a tuning-curve peak finder and a
ms -> timestep converter. Used by adapt_single_stimulus.py, adapt_ensembles.py,
Kohn_distinct_plots.py and Dario_plots.py.

Two ways to compute a frozen-gain probe response:
- get_response_offline: closed-form fixed point (fast; v at its fast-dynamics limit).
- get_response_online: integrates y/u/a/v to steady state with RK4 (slow, exact).
'''

import os

import numpy as np
from scipy.linalg import block_diag

N_SETTLE_STEPS = 1500   # RK4 steps used by the online probes to settle y/u/a/v (dt=0.1 -> 150 ms)
# cRF <-> surround conduction delay (ms) used by every adaptation simulation (Eq. du_delay;
# symmetric: the cRF pool sees the surround, and the surround pool sees the cRF, this late).
SURROUND_DELAY = 40.0
BASELINE_SETTLE_TIME = 500.0   # ms the network settles under a blank screen to set the delay's baseline


def offline_gain_operator(dyn, g_cRF, g_surround):
    '''(N_TOT, N_TOT) block-diagonal M = W diag(g) W.T: the cRF block uses g_cRF and every
    surround block reuses g_surround (same layout as V1Dynamics_Surround's gain feedback).'''
    W = dyn.frame.W
    M_cRF = W @ np.diag(g_cRF) @ W.T
    M_surround = W @ np.diag(g_surround) @ W.T
    return block_diag(M_cRF, *([M_surround] * (dyn.N_SETS - 1)))


def get_response_offline(dyn, stimulus, M, Beta=0.5, rectify=True):
    '''Fixed point with gains frozen in M and v at its fast limit: normalized, whitened input
    y = z'/sqrt(sigma^2 + N z'^2), z' = (I + M)^-1 stimulus. stimulus is one probe (N_TOT,) or one
    probe per column (N_TOT, n_probes). Returns firing rates (rectified y^2), same shape - or the
    signed membrane potential y itself if rectify=False.'''
    z_prime = np.linalg.solve(np.eye(stimulus.shape[0]) + M, stimulus)
    y = z_prime / np.sqrt(dyn.sigma**2 + dyn.N_matrix @ (z_prime**2))
    if not rectify:
        return y
    rectified_y = dyn.half_wave_rectify(y)

    return rectified_y


def frozen_derivatives(state, z_t, dyn, g_cRF, g_surround):
    '''
    y/u/a/v_cRF/v_surround dynamics of V1Dynamics_Surround._derivatives with g_cRF/g_surround
    held fixed. Hand-maintained mirror of _derivatives - keep the two in sync. Own state layout:
    [y, u, a] (each N_TOT, per-neuron u/a pooled through dyn.N_matrix, no surround delay), then
    [v_cRF, v_surround] (each K).
    '''
    N_TOT = dyn.N_RF * dyn.N_SETS
    N_RF = dyn.N_RF
    K = dyn.frame.K

    y = state[0:N_TOT]
    u = state[N_TOT:2*N_TOT]
    a = state[2*N_TOT:3*N_TOT]
    v_cRF = state[3*N_TOT:3*N_TOT+K]
    v_surround = state[3*N_TOT+K:3*N_TOT+2*K]

    u_plus = dyn.half_wave_rectify(u, 0.5)
    y_plus = dyn.half_wave_rectify(y, 2.0)
    a_plus = dyn.half_wave_rectify(a, 1.0)
    sqrt_y_plus = np.sqrt(y_plus)

    # j = W_yv^T sqrt(y+) per RF (surround: representative set 1)
    j_cRF = dyn.frame.W.T @ sqrt_y_plus[:N_RF]
    j_surround = (dyn.frame.W.T @ sqrt_y_plus[N_RF:2*N_RF] if dyn.N_SETS >= 2
                  else np.zeros(K))      # no surround set at N_SETS == 1
    dv_cRF_dt = (-v_cRF + g_cRF * j_cRF) / dyn.tau_v                  # Eq. dv
    dv_surround_dt = (-v_surround + g_surround * j_surround) / dyn.tau_v

    cRF_gain_feedback = dyn.frame.W @ v_cRF                            # Eq. dy: W_yv v
    surround_gain_feedback = dyn.frame.W @ v_surround
    full_gain_feedback = u_plus * np.concatenate([cRF_gain_feedback] + [surround_gain_feedback] * (dyn.N_SETS - 1))

    recurrent_drive = (1.0 / (1.0 + a_plus)) * (dyn.W_yy @ sqrt_y_plus)
    input_drive = dyn.beta * z_t

    sigma_term = (dyn.sigma / 2) ** 2
    pool_term = dyn.N_matrix @ (y_plus * (u_plus ** 2))

    dy_dt = (-y + input_drive + recurrent_drive - full_gain_feedback) / dyn.tau_y
    du_dt = (-u + sigma_term + pool_term) / dyn.tau_u
    da_dt = (-a + (1 + a) * u_plus) / dyn.tau_a

    return np.concatenate([dy_dt, du_dt, da_dt, dv_cRF_dt, dv_surround_dt])


def get_response_online(dyn, stimulus, g_cRF, g_surround, mu_cRF, mu_surround, n_steps=N_SETTLE_STEPS,
                        rectify=True):
    '''
    Settles y/u/a/v for a fixed probe stimulus (RK4, n_steps) with gains frozen. Starts from
    y = u = a = 0 and v = g * mu (v's steady state for the mean input current mu, K per RF)
    every call, so probes don't depend on sweep order.
    Returns (firing rates, v_cRF_final, v_surround_final) - the signed membrane potential y in
    place of the firing rates if rectify=False.
    '''
    N_TOT = dyn.N_RF * dyn.N_SETS
    K = dyn.frame.K
    dt = dyn.dt

    v_cRF_init = g_cRF * mu_cRF
    v_surround_init = g_surround * mu_surround

    state = np.zeros(3 * N_TOT + 2 * K)
    state[3*N_TOT:3*N_TOT+K] = v_cRF_init
    state[3*N_TOT+K:3*N_TOT+2*K] = v_surround_init

    for _ in range(n_steps):
        k1 = frozen_derivatives(state, stimulus, dyn, g_cRF, g_surround)
        k2 = frozen_derivatives(state + 0.5 * dt * k1, stimulus, dyn, g_cRF, g_surround)
        k3 = frozen_derivatives(state + 0.5 * dt * k2, stimulus, dyn, g_cRF, g_surround)
        k4 = frozen_derivatives(state + dt * k3, stimulus, dyn, g_cRF, g_surround)
        state += (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

    y_final = state[0:N_TOT]
    v_cRF_final = state[3*N_TOT:3*N_TOT+K]
    v_surround_final = state[3*N_TOT+K:3*N_TOT+2*K]

    if not rectify:
        return y_final, v_cRF_final, v_surround_final
    y_final_rect = dyn.half_wave_rectify(y_final, 2.0)
    return y_final_rect, v_cRF_final, v_surround_final


def get_response_traced(dyn, stimulus, g_cRF, g_surround, mu_cRF, mu_surround, n_steps=N_SETTLE_STEPS):
    '''
    Same dynamics as get_response_online, but returns the full time courses
    (y_hist, u_hist, a_hist, v_cRF_hist, v_surround_hist), each (dim, n_steps) - for checking
    that n_steps is long enough for a new probe to actually settle.
    '''
    N_TOT = dyn.N_RF * dyn.N_SETS
    K = dyn.frame.K
    dt = dyn.dt

    v_cRF_init = g_cRF * mu_cRF
    v_surround_init = g_surround * mu_surround

    state = np.zeros(3 * N_TOT + 2 * K)
    state[3*N_TOT:3*N_TOT+K] = v_cRF_init
    state[3*N_TOT+K:3*N_TOT+2*K] = v_surround_init

    y_hist = np.zeros((N_TOT, n_steps))
    u_hist = np.zeros((N_TOT, n_steps))
    a_hist = np.zeros((N_TOT, n_steps))
    v_cRF_hist = np.zeros((K, n_steps))
    v_surround_hist = np.zeros((K, n_steps))

    for t in range(n_steps):
        k1 = frozen_derivatives(state, stimulus, dyn, g_cRF, g_surround)
        k2 = frozen_derivatives(state + 0.5 * dt * k1, stimulus, dyn, g_cRF, g_surround)
        k3 = frozen_derivatives(state + 0.5 * dt * k2, stimulus, dyn, g_cRF, g_surround)
        k4 = frozen_derivatives(state + dt * k3, stimulus, dyn, g_cRF, g_surround)
        state += (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

        y_hist[:, t] = state[0:N_TOT]
        u_hist[:, t] = state[N_TOT:2*N_TOT]
        a_hist[:, t] = state[2*N_TOT:3*N_TOT]
        v_cRF_hist[:, t] = state[3*N_TOT:3*N_TOT+K]
        v_surround_hist[:, t] = state[3*N_TOT+K:3*N_TOT+2*K]

    return y_hist, u_hist, a_hist, v_cRF_hist, v_surround_hist


def settled_surround_msg(dyn, stimulus, n_steps):
    '''
    Settled cross contributions to the normalization pools (dyn._delay_msgs, shape (2, N_RF): row 0
    surround -> cRF pool, row 1 cRF -> surround pool) after n_steps of a constant stimulus, with
    the gains held at zero (tau_g -> inf) and no surround delay. Holds the delayed signals until
    the real ones arrive (run_simulation's surround_msg_baseline) - not zero, since neither the
    cRF nor the surround is ever actually silent. Valid for the symmetric and one-way delays.
    '''
    assert dyn.n_lag == 0, "settle the baseline before setting the surround delay"
    tau_g = dyn.tau_g
    dyn.tau_g = np.inf
    try:
        dyn.run_simulation(np.broadcast_to(stimulus[:, None], (stimulus.size, n_steps)))
    finally:
        dyn.tau_g = tau_g
    return dyn._delay_msgs(dyn.last_state)


def start_surround_delay(dyn, stim_gen, delay=SURROUND_DELAY, settle_time=BASELINE_SETTLE_TIME):
    '''Settles the delayed messages' baseline under a blank screen with no delay
    (settled_surround_msg), then sets dyn's surround delay. Returns the (2, N_RF) baseline to pass
    to run_simulation as surround_msg_baseline.'''
    blank = stim_gen.oriented_drive(0.0, 0.0, 'no adaptation')   # blank screen: the fixed baseline everywhere
    baseline = settled_surround_msg(dyn, blank, to_steps(settle_time, dyn.dt, 'settle_time'))
    dyn.set_surround_delay(delay)
    return baseline


def noisy_j_history(dyn, y_hist, eta_bins, rf_set=0):
    '''j = W_yv^T sqrt(y+)_hat that the gain pathway read during a run_simulation call (Eq. noise),
    reconstructed from its rectified y_hist (N_TOT, n_steps) and the eta of every bin it drew
    (n_bins, N_TOT), for RF set rf_set (0 = cRF, 1 = representative surround set). Uses the
    end-of-step y rather than the RK4 substep states. Returns (K, n_steps).'''
    n_steps = y_hist.shape[1]
    eta = np.repeat(np.asarray(eta_bins), dyn.noise_bin_steps, axis=0)[:n_steps].T
    sl = slice(rf_set * dyn.N_RF, (rf_set + 1) * dyn.N_RF)
    _, sqrt_y_plus_hat = dyn.noisy_output(y_hist[sl], eta[sl])
    return dyn.frame.W.T @ sqrt_y_plus_hat


def noise_theta_offset(dyn, stim_gen, contrast=0.8, region='adapt CRF only', n_angles=13,
                       settle_ms=100.0, measure_ms=400.0):
    '''
    Noise contribution to the marginal variance of j along every frame direction under the
    reference uniform ensemble, unadapted (g = 0): (K,). For each of n_angles evenly spaced
    orientations the grating is held for settle_ms + measure_ms with the gains at 0; with the
    stimulus constant, the variance over time of the noisy j (cRF) in the measurement window is
    all noise. The offset is its average over orientations, i.e. what the noise adds to
    theta_t = diag(W^T Sigma_target W) when Sigma_target is the response covariance under that
    ensemble. The defaults match the target files (data/target_covs: one RF, contrast 0.8).
    Requires dyn.noise_kind != 'none'; advances dyn's noise generator.
    '''
    assert dyn.noise_kind != 'none', "set_noise first: without noise the offset is 0"
    n_settle, n_measure = to_steps(settle_ms, dyn.dt), to_steps(measure_ms, dyn.dt)
    tau_g = dyn.tau_g
    dyn.tau_g = np.inf    # gains stay at their initial 0
    var_j = []
    try:
        for theta in np.linspace(0, np.pi, n_angles, endpoint=False):
            z = stim_gen.oriented_drive(theta, contrast, region)
            stream = np.broadcast_to(z[:, None], (z.size, n_settle + n_measure))
            if dyn.noise_kind == 'pal':   # Pal et al. noise: j as the right-hand side read it, recorded per step
                dyn.record_j = True
                dyn.run_simulation(stream)
                j = dyn.j_cRF_hist
                del dyn.j_cRF_hist, dyn.j_surround_hist
            else:
                n0 = len(dyn.noise_eta_hist)
                y_hist = dyn.run_simulation(stream)[0]
                j = noisy_j_history(dyn, y_hist, dyn.noise_eta_hist[n0:], rf_set=0)
            var_j.append(j[:, n_settle:].var(axis=1))
    finally:
        dyn.tau_g = tau_g
        dyn.record_j = False
    return np.mean(var_j, axis=0)


# Model-wide default noise for the analysis scripts (Eq. noise; see docs/equations.md and
# docs/methods_notes.md): Poisson counts on floor(y) in the adaptation interneurons' input current
# j only (loc='j'), rho = 0.5 in 1 ms bins, with theta_t raised by theta_offset_scale (lambda) times
# the noise variance of j under the reference ensemble. Scripts use it via configure_noise; set a
# script's NOISE to None for the noise-free model.
DEFAULT_NOISE = dict(kind='sqrt_rate', loc='j', rho=0.5, bin_ms=1.0, seed=0, theta_offset_scale=0.625)
# Intrinsic noise of Pal et al. (eLife 2026, Appendix 1 "Noise model", Eqs. 72-73; their Appendix 1-table 3
# and configs/config.yaml): synaptic OU noise f (tau_f = 1 ms, sigma_f = 0.01, Var f = sigma_f^2 / 2) added to
# every membrane potential (y, u, a, v), and rate-proportional OU noise on every firing rate (tau_r = 1 ms,
# sigma_r = 0.001, Var r = sigma_r^2 rate / 2). V1Dynamics_Surround.set_pal_noise; docs/equations.md.
# theta_t is raised by the same 0.625 x noise offset as DEFAULT_NOISE, with the offset measured for this noise.
PAL_NOISE = dict(kind='pal', sigma_f=0.01, tau_f=1.0, sigma_r=0.001, tau_r=1.0, seed=0, theta_offset_scale=0.625)
NOISE_MODELS = {'poisson': DEFAULT_NOISE, 'pal': PAL_NOISE, 'none': None}


def selected_noise():
    '''Noise model chosen with the environment variable ORGANICS_NOISE (poisson | pal | none; default
    poisson = DEFAULT_NOISE), so the figure scripts can be rerun under another noise model unchanged.'''
    name = os.environ.get('ORGANICS_NOISE', 'poisson')
    assert name in NOISE_MODELS, f"ORGANICS_NOISE={name!r}: expected one of {sorted(NOISE_MODELS)}"
    return NOISE_MODELS[name]


def noise_tag():
    ''''' for the default noise model, else '_' + ORGANICS_NOISE: suffix for results directories.'''
    name = os.environ.get('ORGANICS_NOISE', 'poisson')
    return '' if name == 'poisson' else f'_{name}'


def finish_figures(name):
    '''If ORGANICS_FIG_DIR is set, saves every open figure as <dir>/<name>_<n>.{pdf,png} (n: figure
    number) and returns without showing; otherwise plt.show().'''
    import matplotlib.pyplot as plt
    out = os.environ.get('ORGANICS_FIG_DIR')
    if not out:
        plt.show()
        return
    os.makedirs(out, exist_ok=True)
    for num in plt.get_fignums():
        fig = plt.figure(num)
        for ext in ('pdf', 'png'):
            path = os.path.join(out, f"{name}_{num}.{ext}")
            fig.savefig(path, dpi=200 if ext == 'png' else None, bbox_inches='tight')
            print(f"  saved {path}")


def save_run(name, arrays, params):
    '''If ORGANICS_FIG_DIR is set, saves a run's raw outputs to <dir>/<name>.npz and its parameters, with
    the git commit, date and noise seed, to <dir>/<name>.json (figures go in the same directory as
    separate files, finish_figures). Does nothing otherwise.'''
    import datetime, json, subprocess
    out = os.environ.get('ORGANICS_FIG_DIR')
    if not out:
        return
    os.makedirs(out, exist_ok=True)
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    git = lambda *a: subprocess.run(['git', *a], capture_output=True, text=True, cwd=repo).stdout.strip()
    np.savez(os.path.join(out, f"{name}.npz"), **arrays)
    meta = dict(params, git_commit=git('rev-parse', 'HEAD'),
                git_dirty=bool(git('status', '--porcelain', '--untracked-files=no')),
                date=datetime.datetime.now().isoformat(timespec='seconds'),
                noise_model=os.environ.get('ORGANICS_NOISE', 'poisson'))
    with open(os.path.join(out, f"{name}.json"), 'w') as f:
        json.dump(meta, f, indent=2, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    print(f"  saved {os.path.join(out, name)}.npz (+ .json)")


NOISE_REF_THETA = np.pi / 2      # reference for rho: the cRF adaptor of adapt_single_stimulus.py
NOISE_REF_CONTRAST = 1.0


def noise_reference_signal(dyn, stim_gen, kind):
    '''Signal the noise acts on (y+ for 'rate', floor(y) for 'sqrt_rate') of the most strongly
    driven cRF neuron: unadapted fixed point, cRF-only grating at NOISE_REF_THETA, NOISE_REF_CONTRAST.'''
    z = stim_gen.oriented_drive(NOISE_REF_THETA, NOISE_REF_CONTRAST, 'adapt CRF only')
    M0 = np.zeros((z.size, z.size))
    r = np.maximum(get_response_offline(dyn, z, M0, rectify=False)[:dyn.N_RF], 0).max()
    return r ** 2 if kind == 'rate' else r


def configure_noise(dyn, stim_gen, noise=DEFAULT_NOISE):
    '''
    Turns on noise after theta_t is calibrated (call it right after calibrate_theta_t, before any
    surround delay is set). noise: dict(kind, rho, loc='output', bin_ms=1.0, seed=0,
    theta_offset_scale=1.0), see DEFAULT_NOISE and V1Dynamics_Surround.set_noise.
    - Fano factor F = rho^2 * s_ref (noise_reference_signal): rho is the noise s.d. / mean of the most
      strongly driven cRF neuron per bin.
    - theta_t += theta_offset_scale * offset, offset = noise variance of j under the reference
      ensemble (noise_theta_offset, drawn with seed + 1 so it is independent of the run's noise);
      theta_offset_scale = 1 makes the target the reference-ensemble covariance with the noise
      included, 0 leaves theta_t unchanged.
    The run's noise generator is then (re)seeded with seed. Returns a dict of what was set.
    '''
    if noise['kind'] == 'pal':
        return configure_pal_noise(dyn, stim_gen, noise)
    unknown = set(noise) - {'kind', 'rho', 'loc', 'bin_ms', 'seed', 'theta_offset_scale'}
    assert not unknown, f"unknown noise keys {sorted(unknown)} (rescale_theta was replaced by theta_offset_scale)"
    kind, rho, loc = noise['kind'], noise['rho'], noise.get('loc', 'output')
    bin_ms, seed, scale = noise.get('bin_ms', 1.0), noise.get('seed', 0), noise.get('theta_offset_scale', 1.0)
    s_ref = noise_reference_signal(dyn, stim_gen, kind)
    fano = rho ** 2 * s_ref
    offset = np.zeros(dyn.frame.K)
    if scale != 0:
        dyn.set_noise(kind, fano=fano, bin_ms=bin_ms, seed=seed + 1, loc=loc)
        offset = noise_theta_offset(dyn, stim_gen)
        dyn.theta_t = dyn.theta_t + scale * offset
    dyn.set_noise(kind, fano=fano, bin_ms=bin_ms, seed=seed, loc=loc)
    print(f"  noise: {kind} ({loc}), rho = {rho:g}, s_ref = {s_ref:.4g}, F = {fano:.4g}; theta_t offset "
          f"mean {offset.mean():.4g} (min {offset.min():.4g}, max {offset.max():.4g}) x {scale:g}; "
          f"theta_t now mean {dyn.theta_t.mean():.4g}")
    return dict(kind=kind, loc=loc, rho=rho, s_ref=s_ref, fano=fano, theta_offset=offset, theta_offset_scale=scale)


def configure_pal_noise(dyn, stim_gen, noise=PAL_NOISE):
    '''
    configure_noise for Pal et al.'s noise (noise['kind'] == 'pal'; keys as PAL_NOISE): call right after
    calibrate_theta_t, before any surround delay is set. theta_t += theta_offset_scale * offset, with
    offset the variance of the cRF j caused by this noise under the reference ensemble
    (noise_theta_offset, drawn with seed + 1); the run's generator is then (re)seeded with seed.
    Returns a dict of what was set (pass it to reseed_noise to reseed later runs).
    '''
    unknown = set(noise) - {'kind', 'sigma_f', 'tau_f', 'sigma_r', 'tau_r', 'seed', 'theta_offset_scale'}
    assert not unknown, f"unknown Pal noise keys {sorted(unknown)}"
    params = {k: noise[k] for k in ('sigma_f', 'tau_f', 'sigma_r', 'tau_r') if k in noise}
    seed, scale = noise.get('seed', 0), noise.get('theta_offset_scale', 1.0)
    offset = np.zeros(dyn.frame.K)
    if scale != 0:
        dyn.set_pal_noise(**params, seed=seed + 1)
        offset = noise_theta_offset(dyn, stim_gen)
        dyn.theta_t = dyn.theta_t + scale * offset
    dyn.set_pal_noise(**params, seed=seed)
    print(f"  noise: Pal et al. ({', '.join(f'{k} = {v:g}' for k, v in dyn.pal_params.items())}); theta_t offset "
          f"mean {offset.mean():.4g} (min {offset.min():.4g}, max {offset.max():.4g}) x {scale:g}; "
          f"theta_t now mean {dyn.theta_t.mean():.4g}")
    return dict(kind='pal', loc='pal', **dyn.pal_params, theta_offset=offset, theta_offset_scale=scale)


def reseed_noise(dyn, noise_cfg, seed):
    '''Reseeds dyn's noise generator with seed, keeping the noise configure_noise set (noise_cfg: its
    return value, plus 'bin_ms' for Poisson noise).'''
    if noise_cfg['kind'] == 'pal':
        dyn.set_pal_noise(**{k: noise_cfg[k] for k in ('sigma_f', 'tau_f', 'sigma_r', 'tau_r')}, seed=seed)
    else:
        dyn.set_noise(noise_cfg['kind'], fano=noise_cfg['fano'], bin_ms=noise_cfg['bin_ms'], seed=seed,
                      loc=noise_cfg['loc'])


def to_steps(duration, dt, name='duration'):
    '''A duration in time units (ms) as a number of dt timesteps; it must be a whole number (>= 1).'''
    n = int(round(duration / dt))
    assert n >= 1 and np.isclose(n * dt, duration), \
        f"{name} ({duration} ms) must be a whole number (>= 1) of dt ({dt} ms) steps"
    return n


def curve_peak_deg(curve, angles_deg):
    '''Peak orientation (deg) of a tuning curve sampled on an evenly spaced, periodic grid
    angles_deg over [0, 180): parabolic interpolation around the argmax sample, with neighbors
    wrapping so a peak at the 0/180 edge is interpolated too.'''
    i = int(np.argmax(curve))
    y0, y1, y2 = curve[i - 1], curve[i], curve[(i + 1) % len(curve)]
    denom = (y0 - 2 * y1 + y2)
    frac = 0.5 * (y0 - y2) / denom if denom != 0 else 0.0
    step = angles_deg[1] - angles_deg[0]
    return angles_deg[i] + frac * step
