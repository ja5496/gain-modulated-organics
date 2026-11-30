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

import numpy as np
from scipy.linalg import block_diag

N_SETTLE_STEPS = 1500   # RK4 steps used by the online probes to settle y/u/a/v (dt=0.1 -> 150 ms)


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

    # c = W_yv^T sqrt(y+) per RF (surround: representative set 1)
    c_cRF = dyn.frame.W.T @ sqrt_y_plus[:N_RF]
    c_surround = (dyn.frame.W.T @ sqrt_y_plus[N_RF:2*N_RF] if dyn.N_SETS >= 2
                  else np.zeros(K))      # no surround set at N_SETS == 1
    dv_cRF_dt = (-v_cRF + g_cRF * c_cRF) / dyn.tau_v                  # Eq. dv
    dv_surround_dt = (-v_surround + g_surround * c_surround) / dyn.tau_v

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
    Surround's settled contribution to the cRF's normalization pool (dyn._surround_msg) after
    n_steps of a constant stimulus, with the gains held at zero (tau_g -> inf) and no surround
    delay. Holds the delayed surround->cRF signal until the real one arrives (run_simulation's
    surround_msg_baseline) - not zero, since the surround is never actually silent.
    '''
    assert dyn.n_lag == 0, "settle the baseline before setting the surround delay"
    tau_g = dyn.tau_g
    dyn.tau_g = np.inf
    try:
        dyn.run_simulation(np.broadcast_to(stimulus[:, None], (stimulus.size, n_steps)))
    finally:
        dyn.tau_g = tau_g
    return dyn._surround_msg(dyn.last_state)


def noisy_c_history(dyn, y_hist, eta_bins, rf_set=0):
    '''c = W_yv^T sqrt(y+)_hat that the gain pathway read during a run_simulation call (Eq. noise),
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
    Noise contribution to the marginal variance of c along every frame direction under the
    reference uniform ensemble, unadapted (g = 0): (K,). For each of n_angles evenly spaced
    orientations the grating is held for settle_ms + measure_ms with the gains at 0; with the
    stimulus constant, the variance over time of the noisy c (cRF) in the measurement window is
    all noise. The offset is its average over orientations, i.e. what the noise adds to
    theta_t = diag(W^T Sigma_target W) when Sigma_target is the response covariance under that
    ensemble. The defaults match the target files (data/target_covs: one RF, contrast 0.8).
    Requires dyn.noise_kind != 'none'; advances dyn's noise generator.
    '''
    assert dyn.noise_kind != 'none', "set_noise first: without noise the offset is 0"
    n_settle, n_measure = to_steps(settle_ms, dyn.dt), to_steps(measure_ms, dyn.dt)
    tau_g = dyn.tau_g
    dyn.tau_g = np.inf    # gains stay at their initial 0
    var_c = []
    try:
        for theta in np.linspace(0, np.pi, n_angles, endpoint=False):
            z = stim_gen.oriented_drive(theta, contrast, region)
            n0 = len(dyn.noise_eta_hist)
            y_hist = dyn.run_simulation(np.broadcast_to(z[:, None], (z.size, n_settle + n_measure)))[0]
            c = noisy_c_history(dyn, y_hist, dyn.noise_eta_hist[n0:], rf_set=0)
            var_c.append(c[:, n_settle:].var(axis=1))
    finally:
        dyn.tau_g = tau_g
    return np.mean(var_c, axis=0)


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
