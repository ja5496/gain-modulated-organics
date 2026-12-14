'''
Tests for the Pal et al. (eLife 2026) intrinsic-noise model in simulation.V1Dynamics_Surround
(set_pal_noise, _pal_rates, _advance_pal_noise, j_of_state, the 'pal' branches of _surround_msg,
_derivatives and run_simulation) and its configuration in analysis/response_tools.py
(PAL_NOISE, configure_pal_noise, reseed_noise, noise_theta_offset). Equations: docs/equations.md,
Eqs. noise_syn and noise_rate, transcription note 9:

    tau_X dX/dt = (RHS of Eq. dX) + f_X,  X in {y, u, a, v}  (none on g, mu)
    df = -f/tau_f dt + sigma_f/sqrt(tau_f) dW                -> Var f = sigma_f^2 / 2
    x+ -> floor(x+ + r_x) for x+ in {y+, u+, a+} wherever read downstream (Eqs. dy, du, da, j)
    dr = -r/tau_r dt + sigma_r sqrt(x+/tau_r) dW             -> Var r = sigma_r^2 x+ / 2

Checks (numbered as in the verification request):
1. RHS with held (f, r) equals an independent per-neuron implementation, incl. surround delay.
2. sigma_f = sigma_r = 0 under 'pal' reproduces the noise-free run.
3. OU statistics of f and r.
4. Stationary covariance of y (and u, a) under synaptic noise only, gains frozen at 0, matches
   the Lyapunov prediction of the Jacobian augmented with the OU f variables (Pal et al.'s
   get_Jacobian_augmented / L D L^T construction), and the exact covariance of the discretized
   scheme (RK4 with f held per step), which quantifies the dt bias.
5. g >= 0 every step under gains_nonneg; chunked run == one run; reseeding reproduces.
6. configure_pal_noise: theta_t offset == variance of the recorded j, reseeding order.
'''

import contextlib
import io
import os
import sys

import numpy as np
import pytest
from scipy.linalg import solve_continuous_lyapunov, solve_discrete_lyapunov

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'analysis'))

import simulation as sim                # noqa: E402
from tunings import V1Tunings           # noqa: E402
from stimuli import StimulusGenerator   # noqa: E402
import response_tools as rt             # noqa: E402

N_RF = 13
FRAME_K182 = os.path.join(REPO, 'data/frames/N13_mercedes_K182_Frame.csv')
FRAME_K91 = os.path.join(REPO, 'data/frames/N13_mercedes_Frame.csv')
FRAME_K26 = os.path.join(REPO, 'data/frames/N13_gaussian_Frame.csv')
TCOV = os.path.join(REPO, 'data/target_covs/uniform_target_covariance_low_c.csv')

def _silence():
    st = contextlib.ExitStack()
    st.enter_context(contextlib.redirect_stdout(io.StringIO()))
    st.enter_context(contextlib.redirect_stderr(io.StringIO()))
    return st


def make_model(n_sets=6, frame=FRAME_K182, **kw):
    with _silence():
        dyn = sim.V1Dynamics_Surround(V1Tunings(N=N_RF), sim.Frame(frame), N_RF=N_RF,
                                      N_SETS=n_sets, target_covariance_path=TCOV, **kw)
    dyn.calibrate_theta_t(C_zz_uniform=dyn.uniform_target_covariance, uniform_target=True,
                          verbose=False)
    return dyn


def run(dyn, stream, **kw):
    with _silence():
        return dyn.run_simulation(stream, **kw)


def random_N_matrix(n_sets, rng):
    '''Random positive N satisfying the representative-surround-copy asserts: every surround set
    gets the same cRF block C and the same surround-surround block D from every surround set.'''
    A = rng.uniform(0.2, 1.5, (N_RF, N_RF))
    C = rng.uniform(0.2, 1.5, (N_RF, N_RF))
    D = rng.uniform(0.2, 1.5, (N_RF, N_RF))
    Nm = np.zeros((N_RF * n_sets, N_RF * n_sets))
    Nm[:N_RF, :N_RF] = A
    for k in range(1, n_sets):
        Nm[:N_RF, k * N_RF:(k + 1) * N_RF] = rng.uniform(0.2, 1.5, (N_RF, N_RF))
        Nm[k * N_RF:(k + 1) * N_RF, :N_RF] = C
        for l in range(1, n_sets):
            Nm[k * N_RF:(k + 1) * N_RF, l * N_RF:(l + 1) * N_RF] = D
    return Nm


# ---------------------------------------------------------------------------------------------
# Independent reference (per-neuron loops; layout from unpack_state only)
# ---------------------------------------------------------------------------------------------

def pal_reference(dyn, s, z, f=None, r=None, surround_msg_delayed=None, cRF_msg_delayed=None,
                  return_cRF_msg=False):
    '''Per-neuron loop over Eqs. dy, du, da, dv, dg, dmu with Pal et al. noise held:
    f, r are dicts keyed like unpack_state (f: y, u_cRF, u_surround, a_cRF, a_surround, v_cRF,
    v_surround; r: y, u_cRF, u_surround, a_cRF, a_surround). u, a expanded to every neuron of
    every set (surround sets share the representative copy), v/g/mu/j per RF (surround uses set 1).
    If surround_msg_delayed is given, the cRF neurons' pool takes the surround's contribution from
    it instead of from the current state; if cRF_msg_delayed is given, the surround neurons' pool
    takes the cRF's contribution from it (symmetric delay, Eq. du_delay). Returns (rhs dict,
    surround -> cRF message (N_RF,), j), plus the cRF -> surround message (N_RF,) if return_cRF_msg.'''
    p = dyn.unpack_state(s)
    W, K = dyn.frame.W, dyn.frame.K
    NS = dyn.N_SETS
    N_TOT = N_RF * NS
    zero_r = dict(y=np.zeros(N_TOT), **{k: np.zeros(N_RF) for k in
                                        ('u_cRF', 'u_surround', 'a_cRF', 'a_surround')})
    r = zero_r if r is None else r
    f = {} if f is None else f
    fz = lambda k, n: f.get(k, np.zeros(n))
    expand = lambda c, sur: np.concatenate([c] + [sur] * (NS - 1))

    y = p['y']
    u = expand(p['u_cRF'], p['u_surround'])
    a = expand(p['a_cRF'], p['a_surround'])
    r_u = expand(r['u_cRF'], r['u_surround'])
    r_a = expand(r['a_cRF'], r['a_surround'])
    f_y = fz('y', N_TOT)
    f_u = expand(fz('u_cRF', N_RF), fz('u_surround', N_RF))
    f_a = expand(fz('a_cRF', N_RF), fz('a_surround', N_RF))

    yp = np.zeros(N_TOT)
    up = np.zeros(N_TOT)
    ap = np.zeros(N_TOT)
    for n in range(N_TOT):
        yp[n] = max(max(y[n], 0.0) ** 2 + r['y'][n], 0.0)      # Eq. noise_rate on y+
        up[n] = max(max(u[n], 0.0) ** 0.5 + r_u[n], 0.0)       # Eq. noise_rate on u+
        ap[n] = max(max(a[n], 0.0) + r_a[n], 0.0)              # Eq. noise_rate on a+
    sq = np.sqrt(yp)
    j = {'cRF': np.array([sum(W[i, k] * sq[i] for i in range(N_RF)) for k in range(K)]),
         'surround': (np.array([sum(W[i, k] * sq[N_RF + i] for i in range(N_RF)) for k in range(K)])
                      if NS >= 2 else np.zeros(K))}
    v_of_set = [p['v_cRF']] + [p['v_surround']] * (NS - 1)

    msg = np.zeros(N_RF)
    for n in range(N_RF):
        msg[n] = sum(dyn.N_matrix[n, m] * yp[m] * up[m] ** 2 for m in range(N_RF, N_TOT))
    msg_c = np.zeros(N_RF)   # cRF -> representative surround set (set 1)
    if NS >= 2:
        for i in range(N_RF):
            msg_c[i] = sum(dyn.N_matrix[N_RF + i, m] * yp[m] * up[m] ** 2 for m in range(N_RF))

    dy, du, da = np.zeros(N_TOT), np.zeros(N_TOT), np.zeros(N_TOT)
    for n in range(N_TOT):
        set_idx, i = divmod(n, N_RF)
        rec = sum(dyn.W_yy[n, m] * sq[m] for m in range(N_TOT)) / (1 + ap[n])
        fb = up[n] * sum(W[i, k] * v_of_set[set_idx][k] for k in range(K))
        dy[n] = (-y[n] + dyn.beta * z[n] + rec - fb + f_y[n]) / dyn.tau_y
        if n < N_RF and surround_msg_delayed is not None:
            pool = (sum(dyn.N_matrix[n, m] * yp[m] * up[m] ** 2 for m in range(N_RF))
                    + surround_msg_delayed[n])
        elif n >= N_RF and cRF_msg_delayed is not None:
            pool = (sum(dyn.N_matrix[n, m] * yp[m] * up[m] ** 2 for m in range(N_RF, N_TOT))
                    + cRF_msg_delayed[n % N_RF])
        else:
            pool = sum(dyn.N_matrix[n, m] * yp[m] * up[m] ** 2 for m in range(N_TOT))
        du[n] = (-u[n] + (dyn.sigma / 2) ** 2 + pool + f_u[n]) / dyn.tau_u
        da[n] = (-a[n] + up[n] + a[n] * up[n] + f_a[n]) / dyn.tau_a
    out = dict(y=dy, u_cRF=du[:N_RF], u_surround=du[N_RF:2 * N_RF],
               a_cRF=da[:N_RF], a_surround=da[N_RF:2 * N_RF])
    for k in ('cRF', 'surround'):
        out[f'v_{k}'] = (-p[f'v_{k}'] + p[f'g_{k}'] * j[k] + fz(f'v_{k}', K)) / dyn.tau_v
        out[f'g_{k}'] = ((j[k] - p[f'mu_{k}']) ** 2 - dyn.theta_t) / dyn.tau_g
        out[f'mu_{k}'] = (-p[f'mu_{k}'] + j[k]) / dyn.tau_mu
    return (out, msg, j, msg_c) if return_cRF_msg else (out, msg, j)


def random_held_noise(dyn, rng, f_scale=0.05, r_scale=0.05):
    '''Random f (dict) and r (dict) and the same values written into the model's held state.
    Scales are large so that rectification of x+ + r is exercised (r < -x+ happens).'''
    NS, K = dyn.N_SETS, dyn.frame.K
    N_TOT = N_RF * NS
    f = dict(y=rng.normal(0, f_scale, N_TOT),
             **{k: rng.normal(0, f_scale, N_RF) for k in ('u_cRF', 'u_surround', 'a_cRF', 'a_surround')},
             v_cRF=rng.normal(0, f_scale, K), v_surround=rng.normal(0, f_scale, K))
    r = dict(y=rng.normal(0, r_scale, N_TOT),
             **{k: rng.normal(0, r_scale, N_RF) for k in ('u_cRF', 'u_surround', 'a_cRF', 'a_surround')})
    F = np.zeros(dyn.state_size)
    Fv = dyn.unpack_state(F)          # views into F
    for k, val in f.items():
        Fv[k][:] = val
    Rfull = np.zeros(dyn.state_size)
    Rv = dyn.unpack_state(Rfull)
    for k, val in r.items():
        Rv[k][:] = val
    dyn._pal_f = F
    dyn._pal_r = Rfull[:dyn._off_g_cRF].copy()
    return f, r


# ---------------------------------------------------------------------------------------------
# Check 1: right-hand side
# ---------------------------------------------------------------------------------------------

def test_pal_mask_and_time_constants():
    '''f is nonzero exactly on y, u, a, v (not g, mu) and couples through each variable's own tau.'''
    dyn = make_model()
    dyn.set_pal_noise(seed=0)
    p_f = dyn.unpack_state(dyn._pal_f)
    p_tau = dyn.unpack_state(dyn._pal_tau)
    for k in ('y', 'u_cRF', 'u_surround', 'a_cRF', 'a_surround', 'v_cRF', 'v_surround'):
        assert np.all(p_f[k] != 0), k
    for k in ('g_cRF', 'g_surround', 'mu_cRF', 'mu_surround'):
        assert np.all(p_f[k] == 0), k
    taus = dict(y=dyn.tau_y, u_cRF=dyn.tau_u, u_surround=dyn.tau_u, a_cRF=dyn.tau_a,
                a_surround=dyn.tau_a, v_cRF=dyn.tau_v, v_surround=dyn.tau_v)
    for k, t in taus.items():
        assert np.all(p_tau[k] == t), k
    assert dyn._pal_r.shape == (dyn._off_g_cRF,) and np.all(dyn._pal_r == 0)


@pytest.mark.parametrize('n_lag_ms, symmetric', [(0.0, True), (0.5, True), (0.5, False)])
@pytest.mark.parametrize('custom_N', [False, True])
def test_pal_rhs_matches_reference(n_lag_ms, symmetric, custom_N):
    rng = np.random.default_rng(10 + int(custom_N) + int(10 * n_lag_ms))
    n_sets = 4
    kw = dict(N_matrix=random_N_matrix(n_sets, rng) * 0.05) if custom_N else {}
    dyn = make_model(n_sets=n_sets, **kw)
    dyn.set_pal_noise(sigma_f=0.01, sigma_r=0.001, seed=1)
    dyn.set_surround_delay(n_lag_ms, symmetric=symmetric)
    sg = StimulusGenerator(N=N_RF, N_RF=N_RF, N_SETS=n_sets)
    for trial in range(3):
        s = rng.uniform(-0.2, 1.0, dyn.state_size)
        z = sg.oriented_drive(rng.uniform(0, np.pi), rng.uniform(0.1, 1), 'adapt CRF only')
        f, r = random_held_noise(dyn, rng)
        delayed = rng.uniform(0, 0.5, N_RF)
        delayed_c = rng.uniform(0, 0.5, N_RF)
        got = dyn.unpack_state(dyn._derivatives(s, z, delayed, delayed_c))
        ref, msg, j, msg_c = pal_reference(
            dyn, s, z, f, r, surround_msg_delayed=delayed if dyn.n_lag > 0 else None,
            cRF_msg_delayed=delayed_c if (dyn.n_lag > 0 and symmetric) else None, return_cRF_msg=True)
        for k in ref:
            np.testing.assert_allclose(got[k], ref[k], rtol=1e-11, atol=1e-11,
                                       err_msg=f'lag {n_lag_ms}, symmetric {symmetric}, custom_N {custom_N}: {k}')
        # The messages the run loop buffers (computed from the finalized state, same held r)
        np.testing.assert_allclose(dyn._surround_msg(s), msg, rtol=1e-11, atol=1e-13)
        np.testing.assert_allclose(dyn._cRF_msg(s), msg_c, rtol=1e-11, atol=1e-13)
        # j_of_state reads the same noisy rates as the right-hand side
        jc, js = dyn.j_of_state(s)
        np.testing.assert_allclose(jc, j['cRF'], rtol=1e-11, atol=1e-13)
        np.testing.assert_allclose(js, j['surround'], rtol=1e-11, atol=1e-13)


def test_pal_delayed_message_in_run_loop():
    '''With surround_delay > 0, the surround -> cRF and cRF -> surround messages recorded after
    step t equal the reference messages from that step's state and the r held during that step.'''
    n_sets = 3
    dyn = make_model(n_sets=n_sets)
    dyn.set_pal_noise(sigma_f=0.01, sigma_r=0.01, seed=5)
    dyn.set_surround_delay(1.0)
    sg = StimulusGenerator(N=N_RF, N_RF=N_RF, N_SETS=n_sets)
    z = sg.oriented_drive(0.4, 0.8, 'adapt CRF and surround')
    held_r, states = [], []
    orig = dyn._advance_pal_noise

    def spy(state):
        held_r.append(dyn._pal_r.copy())
        states.append(state.copy())
        orig(state)
    dyn._advance_pal_noise = spy
    n = 200
    out = run(dyn, np.tile(z[:, None], n))
    msg_hist = out[-1]
    for t in (50, 120, 199):
        dyn._pal_r = held_r[t]
        r = dyn.unpack_state(np.concatenate([held_r[t], np.zeros(dyn.state_size - held_r[t].size)]))
        _, msg, _, msg_c = pal_reference(dyn, states[t], z, r=r, return_cRF_msg=True)
        np.testing.assert_allclose(msg_hist[:, t], msg, rtol=1e-11, atol=1e-13)
        np.testing.assert_allclose(dyn.cRF_msg_hist[:, t], msg_c, rtol=1e-11, atol=1e-13)


# ---------------------------------------------------------------------------------------------
# Check 2: zero noise amplitude reproduces the noise-free model
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize('delay', [0.0, 0.5])
def test_zero_amplitude_equals_noise_free(delay):
    n_sets = 3
    sg = StimulusGenerator(N=N_RF, N_RF=N_RF, N_SETS=n_sets)
    rng = np.random.default_rng(2)
    stream = np.repeat(np.stack([sg.oriented_drive(th, 0.8, 'adapt CRF and surround')
                                 for th in rng.uniform(0, np.pi, 10)], axis=1), 100, axis=1)
    outs = []
    for pal in (False, True):
        dyn = make_model(n_sets=n_sets, gains_nonneg=True)
        dyn.tau_g = 20.0
        dyn.set_surround_delay(delay)
        if pal:
            dyn.set_pal_noise(sigma_f=0.0, sigma_r=0.0, seed=0)
        outs.append(run(dyn, stream))
    diff = max(np.max(np.abs(a - b)) for a, b in zip(*outs))
    print(f'\n[check 2] delay {delay}: max |pal(0,0) - noise-free| over all histories = {diff:.3e}')
    assert diff <= 1e-12, diff


# ---------------------------------------------------------------------------------------------
# Check 3: OU statistics
# ---------------------------------------------------------------------------------------------

def test_f_ou_variance_and_autocorrelation():
    dyn = make_model(n_sets=2, frame=FRAME_K26)
    sigma_f, tau_f = 0.01, 1.0
    dyn.set_pal_noise(sigma_f=sigma_f, tau_f=tau_f, sigma_r=0.0, seed=7)
    n = 50000
    mask = dyn._pal_f_mask
    F = np.empty((n, int(mask.sum())))
    s = np.zeros(dyn.state_size)
    for t in range(n):
        F[t] = dyn._pal_f[mask]
        dyn._advance_pal_noise(s)
    assert np.all(dyn._pal_f[~mask] == 0)
    var = F.var(axis=0).mean()
    rho = np.exp(-dyn.dt / tau_f)
    n_eff = F.size * (1 - rho ** 2) / (1 + rho ** 2)
    se = (sigma_f ** 2 / 2) * np.sqrt(2 / n_eff)
    print(f'\n[check 3] Var f = {var:.5e}, sigma_f^2/2 = {sigma_f**2/2:.5e}, ratio {var/(sigma_f**2/2):.4f} '
          f'+- {se/(sigma_f**2/2):.4f}')
    assert abs(var - sigma_f ** 2 / 2) < 5 * se
    for lag in (1, 5, 10, 20):
        ac = np.mean(F[lag:] * F[:-lag]) / np.mean(F * F)
        print(f'  lag {lag * dyn.dt:.1f} ms: autocorr {ac:.4f}, exp(-lag/tau_f) {np.exp(-lag * dyn.dt / tau_f):.4f}')
        assert abs(ac - np.exp(-lag * dyn.dt / tau_f)) < 0.01


def test_r_ou_variance_at_fixed_rate():
    dyn = make_model(n_sets=2, frame=FRAME_K26)
    sigma_r, tau_r = 0.001, 1.0
    dyn.set_pal_noise(sigma_f=0.0, sigma_r=sigma_r, tau_r=tau_r, seed=8)
    rng = np.random.default_rng(0)
    s = np.zeros(dyn.state_size)
    pv = dyn.unpack_state(s)
    pv['y'][:] = rng.uniform(-0.2, 0.8, pv['y'].size)        # some negative: rate 0
    for k in ('u_cRF', 'u_surround'):
        pv[k][:] = rng.uniform(-0.05, 0.3, N_RF)
    for k in ('a_cRF', 'a_surround'):
        pv[k][:] = rng.uniform(-0.2, 1.5, N_RF)
    rate = np.concatenate([np.maximum(pv['y'], 0) ** 2,
                           np.maximum(pv['u_cRF'], 0) ** 0.5, np.maximum(pv['u_surround'], 0) ** 0.5,
                           np.maximum(pv['a_cRF'], 0), np.maximum(pv['a_surround'], 0)])
    np.testing.assert_allclose(dyn._pal_rates(s), rate, rtol=1e-15, atol=0)
    for t in range(200):   # burn in from r = 0
        dyn._advance_pal_noise(s)
    n = 60000
    R = np.empty((n, rate.size))
    for t in range(n):
        dyn._advance_pal_noise(s)
        R[t] = dyn._pal_r
    pos = rate > 0
    assert np.all(R[:, ~pos] == 0), 'zero rate must give zero rate noise'
    pred = sigma_r ** 2 * rate[pos] / 2
    ratio = R[:, pos].var(axis=0) / pred
    rho = np.exp(-dyn.dt / tau_r)
    n_eff = n * (1 - rho ** 2) / (1 + rho ** 2)
    se1 = np.sqrt(2 / n_eff)
    se_pool = se1 / np.sqrt(pos.sum())
    print(f'\n[check 3] Var r / (sigma_r^2 rate / 2): mean {ratio.mean():.4f} +- {se_pool:.4f}, '
          f'min {ratio.min():.3f}, max {ratio.max():.3f} (per-component SE {se1:.3f})')
    assert abs(ratio.mean() - 1) < 4 * se_pool
    assert np.all(np.abs(ratio - 1) < 5 * se1)


# ---------------------------------------------------------------------------------------------
# Check 4: linearized (Lyapunov) prediction of the stationary covariance
# ---------------------------------------------------------------------------------------------

LIN_SETS = 2
LIN_SIGMA_F = 0.01
LIN_STIM = ('no adaptation', 0.8)   # uniform baseline drive: every y* >> its noise s.d.


def _fast_index(dyn):
    K = dyn.frame.K
    return np.r_[0:dyn._off_g_cRF, dyn._off_v_cRF:dyn._off_v_surround + K]


def _ref_vec(dyn, s, z):
    ref = pal_reference(dyn, s, z)[0]
    full = np.zeros(dyn.state_size)
    pv = dyn.unpack_state(full)
    for k, v in ref.items():
        pv[k][:] = v
    return full


def linear_theory(dyn, z, s_star, dt):
    '''Jacobian of the deterministic RHS (independent reference, central differences) on the fast
    subsystem (y, u, a, v; g frozen at 0, mu excluded), augmented with one OU f per variable as in
    Pal et al.'s get_Jacobian_augmented: [x; f]' = [[J, T^-1], [0, -I/tau_f]] [x; f] + noise with
    intensity sigma_f^2/tau_f on f. Returns the continuous-time stationary covariance P_c, the
    stationary covariance P_d of the discretized scheme (one RK4 step with f held, then the exact
    OU update of f), the discrete transition matrix Fd and the eigenvalues of J.'''
    idx = _fast_index(dyn)
    n = idx.size
    J = np.zeros((n, n))
    for c, i in enumerate(idx):
        h = 1e-6
        e = np.zeros(dyn.state_size)
        e[i] = h
        J[:, c] = (_ref_vec(dyn, s_star + e, z)[idx] - _ref_vec(dyn, s_star - e, z)[idx]) / (2 * h)
    taus = dyn._pal_tau[idx]
    tau_f = dyn.pal_params['tau_f']
    sf = dyn.pal_params['sigma_f']
    Ja = np.block([[J, np.diag(1 / taus)], [np.zeros((n, n)), -np.eye(n) / tau_f]])
    Q = np.zeros((2 * n, 2 * n))
    Q[n:, n:] = np.eye(n) * sf ** 2 / tau_f
    Pc = solve_continuous_lyapunov(Ja, -Q)
    # discretized: x_{k+1} = R x_k + dt Phi T^-1 f_k ; f_{k+1} = rho f_k + sd sqrt(1-rho^2) xi
    hJ = dt * J
    I = np.eye(n)
    R = I + hJ + hJ @ hJ / 2 + hJ @ hJ @ hJ / 6 + hJ @ hJ @ hJ @ hJ / 24
    Phi = I + hJ / 2 + hJ @ hJ / 6 + hJ @ hJ @ hJ / 24
    rho = np.exp(-dt / tau_f)
    Fd = np.block([[R, dt * Phi @ np.diag(1 / taus)], [np.zeros((n, n)), rho * I]])
    Qd = np.zeros((2 * n, 2 * n))
    Qd[n:, n:] = I * (sf ** 2 / 2) * (1 - rho ** 2)
    Pd = solve_discrete_lyapunov(Fd, Qd)
    return Pc, Pd, Fd, np.linalg.eigvals(J), idx


def variance_se(Fd, Pd, rows, n_samples, max_lag=20000):
    '''SE of the sample variance of the selected rows (and of their mean, normalized by the
    predicted variances) for n_samples of the stationary discrete Gaussian process:
    Cov(s_i^2, s_j^2) = (2/n) sum_{k=-inf}^{inf} C_ij(k)^2, C(k) = Fd^k Pd.'''
    v = np.diag(Pd)[rows]
    M = Pd.copy()
    acc = np.zeros((rows.size, rows.size))
    for k in range(max_lag):
        C = M[np.ix_(rows, rows)]
        acc += C ** 2 + (C.T ** 2 if k > 0 else 0)
        if k % 50 == 0 and np.max(np.abs(C)) < 1e-6 * v.max():
            break
        M = Fd @ M
    cov = 2 * acc / n_samples
    se = np.sqrt(np.diag(cov))
    cov_norm = cov / np.outer(v, v)
    se_mean_ratio = np.sqrt(cov_norm.sum()) / rows.size
    return se, se_mean_ratio


def stationary_run(dt, sigma_f, T_ms, seed, chunk=10000):
    dyn = make_model(n_sets=LIN_SETS, frame=FRAME_K91, dt=dt)
    dyn.tau_g = np.inf
    sg = StimulusGenerator(N=N_RF, N_RF=N_RF, N_SETS=LIN_SETS)
    z = sg.oriented_drive(np.pi / 2, LIN_STIM[1], LIN_STIM[0])
    run(dyn, np.tile(z[:, None], int(round(300 / dt))))            # noise-free settle (300 ms)
    s_star = dyn.last_state.copy()
    dyn.set_pal_noise(sigma_f=sigma_f, sigma_r=0.0, seed=seed)
    n_burn = int(round(50 / dt))
    run(dyn, np.tile(z[:, None], n_burn), initial_state=s_star)
    n_total = int(round(T_ms / dt))
    stream = np.tile(z[:, None], chunk)
    y_l, u_l, a_l = [], [], []
    state = dyn.last_state
    done = 0
    while done < n_total:
        m = min(chunk, n_total - done)
        out = run(dyn, stream[:, :m], initial_state=state)
        state = dyn.last_state
        assert np.all(out[5] == 0) and np.all(out[6] == 0), 'gains must stay frozen at 0'
        y_l.append(out[0][:N_RF].copy())
        u_l.append(out[1].copy())
        a_l.append(out[3].copy())
        done += m
    return dyn, z, s_star, np.hstack(y_l), np.hstack(u_l), np.hstack(a_l)


def _report_and_check(dyn, z, s_star, Y, U, A, dt, label):
    Pc, Pd, Fd, ev, idx = linear_theory(dyn, z, s_star, dt)
    assert ev.real.max() < 0, f'unstable fixed point: max Re {ev.real.max()}'
    pos = {int(i): c for c, i in enumerate(idx)}
    rows_y = np.array([pos[i] for i in range(N_RF)])
    rows_u = np.array([pos[dyn._off_u_cRF + i] for i in range(N_RF)])
    rows_a = np.array([pos[dyn._off_a_cRF + i] for i in range(N_RF)])
    n = Y.shape[1]
    y_star = s_star[:N_RF]
    sd_pred = np.sqrt(np.diag(Pc)[rows_y])
    print(f'\n[check 4 {label}] dt = {dt} ms, T = {n * dt / 1000:.1f} s; slowest mode '
          f'{-1 / ev.real.max():.2f} ms, fastest {-1 / ev.real.min():.3f} ms; '
          f'min y*/sd = {np.min(y_star / sd_pred):.2f}; min y in run = {Y.min():.4f}')
    results = {}
    for name, X, rows in (('y', Y, rows_y), ('u', U, rows_u), ('a', A, rows_a)):
        sim_var = X.var(axis=1)
        pc, pd = np.diag(Pc)[rows], np.diag(Pd)[rows]
        se, se_mean = variance_se(Fd, Pd, rows, n)
        r_d, r_c = sim_var / pd, sim_var / pc
        print(f'  {name}: sim/theory_cont per neuron = {np.array2string(r_c, precision=3)}')
        print(f'  {name}: sim/theory_disc mean {r_d.mean():.4f} +- {se_mean:.4f} '
              f'(per-neuron SE ~{np.median(se / pd):.4f}); sim/theory_cont mean {r_c.mean():.4f}; '
              f'dt bias theory_disc/theory_cont = {np.mean(pd / pc):.4f}')
        results[name] = (r_d, se / pd, r_d.mean(), se_mean, pd / pc)
    # off-diagonal structure of the cRF y covariance
    Cs = np.cov(Y)
    Cd = Pd[np.ix_(rows_y, rows_y)]
    rel = np.linalg.norm(Cs - Cd) / np.linalg.norm(Cd)
    print(f'  y cov: ||C_sim - C_disc||_F / ||C_disc||_F = {rel:.4f}')
    return results


@pytest.fixture(scope='module')
def lin_run_dt01():
    return stationary_run(dt=0.1, sigma_f=LIN_SIGMA_F, T_ms=20000.0, seed=11)


def test_linearized_covariance_dt01(lin_run_dt01):
    dyn, z, s_star, Y, U, A = lin_run_dt01
    res = _report_and_check(dyn, z, s_star, Y, U, A, 0.1, 'dt=0.1')
    for name in ('y', 'u', 'a'):
        r_d, se_rel, mean_r, se_mean, _ = res[name]
        assert np.all(np.abs(r_d - 1) < 4 * se_rel), (name, r_d, se_rel)
        assert abs(mean_r - 1) < 3 * se_mean, (name, mean_r, se_mean)


def test_linearized_covariance_dt005():
    '''dt halving: the same check at dt = 0.05 ms (shorter window, 10 s).'''
    dyn, z, s_star, Y, U, A = stationary_run(dt=0.05, sigma_f=LIN_SIGMA_F, T_ms=10000.0, seed=12)
    res = _report_and_check(dyn, z, s_star, Y, U, A, 0.05, 'dt=0.05')
    for name in ('y', 'u', 'a'):
        r_d, se_rel, mean_r, se_mean, _ = res[name]
        assert np.all(np.abs(r_d - 1) < 4 * se_rel), (name, r_d, se_rel)
        assert abs(mean_r - 1) < 3 * se_mean, (name, mean_r, se_mean)


def test_discretization_bias_converges():
    '''Deterministic part of the dt check: the stationary covariance of the discretized scheme
    approaches the continuous Lyapunov solution as dt -> 0 (f held over each step).'''
    biases = {}
    for dt in (0.1, 0.05, 0.025):
        dyn = make_model(n_sets=LIN_SETS, frame=FRAME_K91, dt=dt)
        dyn.tau_g = np.inf
        sg = StimulusGenerator(N=N_RF, N_RF=N_RF, N_SETS=LIN_SETS)
        z = sg.oriented_drive(np.pi / 2, LIN_STIM[1], LIN_STIM[0])
        run(dyn, np.tile(z[:, None], int(round(300 / dt))))
        s_star = dyn.last_state.copy()
        dyn.set_pal_noise(sigma_f=LIN_SIGMA_F, sigma_r=0.0, seed=0)
        Pc, Pd, _, _, idx = linear_theory(dyn, z, s_star, dt)
        rows = np.arange(N_RF)   # y cRF are the first entries of idx
        biases[dt] = np.mean(np.diag(Pd)[rows] / np.diag(Pc)[rows]) - 1
    print('\n[check 4] dt bias of Var y (theory_disc/theory_cont - 1): '
          + ', '.join(f'dt={k}: {v:+.4%}' for k, v in biases.items()))
    assert abs(biases[0.05]) < abs(biases[0.1]) and abs(biases[0.025]) < abs(biases[0.05])


# ---------------------------------------------------------------------------------------------
# Check 5: gain clamp, chunking, reseeding
# ---------------------------------------------------------------------------------------------

def _adapt_stream(n_sets, n_blocks=30, block=50, seed=0):
    sg = StimulusGenerator(N=N_RF, N_RF=N_RF, N_SETS=n_sets)
    rng = np.random.default_rng(seed)
    return np.repeat(np.stack([sg.oriented_drive(th, c, 'adapt CRF and surround')
                               for th, c in zip(rng.uniform(0, np.pi, n_blocks),
                                                rng.uniform(0.2, 1.0, n_blocks))], axis=1),
                     block, axis=1)


def test_gain_clamp_every_step_under_pal_noise():
    n_sets = 3
    dyn = make_model(n_sets=n_sets, gains_nonneg=True)
    dyn.tau_g = 5.0          # fast gains so they move (and hit the clamp) within 150 ms
    K = dyn.frame.K
    # Phase 1: constant input from the settled g = 0 state with mu = j*, so (j - mu)^2 ~ noise
    # variance << theta_t and every gain decays from g0 at ~theta_t/tau_g onto the clamp.
    # Phase 2: switching gratings, so (j - mu)^2 > theta_t and gains grow again.
    sg = StimulusGenerator(N=N_RF, N_RF=N_RF, N_SETS=n_sets)
    z = sg.oriented_drive(np.pi / 2, 0.8, 'adapt CRF and surround')
    tau_g = dyn.tau_g
    dyn.tau_g = np.inf
    run(dyn, np.tile(z[:, None], 2000))
    s0 = dyn.last_state.copy()
    s0[dyn._off_mu_cRF:dyn._off_mu_cRF + K] = dyn.frame.W.T @ s0[:N_RF]
    s0[dyn._off_mu_surround:dyn._off_mu_surround + K] = dyn.frame.W.T @ s0[N_RF:2 * N_RF]
    s0[dyn._off_g_cRF:dyn._off_g_cRF + 2 * K] = dyn.theta_t.max() * 30.0 / 5.0   # 0 by ~30 ms
    dyn.tau_g = 5.0
    dyn.set_pal_noise(seed=3)
    stream = np.concatenate([np.tile(z[:, None], 600), _adapt_stream(n_sets, n_blocks=12)], axis=1)
    out = run(dyn, stream, initial_state=s0)
    g_c, g_s = out[5], out[6]
    print(f'\n[check 5] min g = {min(g_c.min(), g_s.min()):.3e}; fraction of (k, t) at 0: '
          f'{np.mean(g_c == 0):.3f} (cRF), {np.mean(g_s == 0):.3f} (surround); '
          f'max g = {max(g_c.max(), g_s.max()):.3e}')
    assert g_c.min() >= 0 and g_s.min() >= 0
    assert np.any(g_c == 0) and np.any(g_c > 0), 'clamp not exercised'


def test_chunked_run_reproduces_long_run():
    n_sets = 3
    stream = _adapt_stream(n_sets, n_blocks=12)
    outs = []
    for split in (None, 230):
        dyn = make_model(n_sets=n_sets, gains_nonneg=True)
        dyn.tau_g = 20.0
        dyn.set_pal_noise(seed=4)
        if split is None:
            outs.append(run(dyn, stream))
        else:
            a = run(dyn, stream[:, :split])
            b = run(dyn, stream[:, split:], initial_state=dyn.last_state)
            outs.append(tuple(np.concatenate([x, y], axis=1) for x, y in zip(a, b)))
    for k, (x, y) in enumerate(zip(*outs)):
        if k == len(outs[0]) - 1:
            continue   # surround_msg_hist is a per-call buffer; identical anyway at delay 0
        np.testing.assert_array_equal(x, y, err_msg=f'history {k}')


def test_reseeding_reproduces():
    n_sets = 3
    stream = _adapt_stream(n_sets, n_blocks=6)
    dyn = make_model(n_sets=n_sets, gains_nonneg=True)
    dyn.set_pal_noise(seed=9)
    a = run(dyn, stream)
    b = run(dyn, stream)               # generator continues: different noise
    dyn.set_pal_noise(seed=9)          # reseed: same as the first run
    c = run(dyn, stream)
    dyn2 = make_model(n_sets=n_sets, gains_nonneg=True)
    dyn2.set_pal_noise(seed=9)
    d = run(dyn2, stream)
    dyn2.set_pal_noise(seed=10)
    e = run(dyn2, stream)
    for x, y, w in zip(a, c, d):
        np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(x, w)
    assert not np.array_equal(a[0], b[0])
    assert not np.array_equal(a[0], e[0])


# ---------------------------------------------------------------------------------------------
# Check 6: configure_pal_noise / reseed_noise / noise_theta_offset
# ---------------------------------------------------------------------------------------------

def test_configure_pal_noise_offset_and_seeding():
    n_sets = 2
    sg = StimulusGenerator(N=N_RF, N_RF=N_RF, N_SETS=n_sets)
    noise = dict(rt.PAL_NOISE, seed=21)
    dyn = make_model(n_sets=n_sets, frame=FRAME_K91, gains_nonneg=True)
    theta0 = dyn.theta_t.copy()
    with _silence():
        cfg = rt.configure_pal_noise(dyn, sg, noise)
    offset = cfg['theta_offset']
    np.testing.assert_allclose(dyn.theta_t, theta0 + noise['theta_offset_scale'] * offset, rtol=1e-14)
    assert dyn.tau_g == make_model(n_sets=n_sets, frame=FRAME_K91).tau_g and not dyn.record_j

    # Independent recomputation: fresh model, generator seeded with seed + 1, the 13 reference
    # gratings (contrast 0.8, cRF only, g = 0) for 100 + 400 ms each; j from the rectified y_hist
    # and the r held during each step (recorded by a spy), variance over the last 400 ms.
    ref = make_model(n_sets=n_sets, frame=FRAME_K91, gains_nonneg=True)
    ref.tau_g = np.inf
    ref.set_pal_noise(sigma_f=noise['sigma_f'], tau_f=noise['tau_f'], sigma_r=noise['sigma_r'],
                      tau_r=noise['tau_r'], seed=noise['seed'] + 1)
    held = []
    orig = ref._advance_pal_noise
    ref._advance_pal_noise = lambda st: (held.append(ref._pal_r[:N_RF].copy()), orig(st))
    var_j = []
    W = ref.frame.W
    for theta in np.linspace(0, np.pi, 13, endpoint=False):
        z = sg.oriented_drive(theta, 0.8, 'adapt CRF only')
        held.clear()
        y = run(ref, np.tile(z[:, None], 5000))[0][:N_RF]
        r = np.array(held).T
        j = W.T @ np.sqrt(np.maximum(y ** 2 + r, 0))
        var_j.append(j[:, 1000:].var(axis=1))
    expected = np.mean(var_j, axis=0)
    print(f'\n[check 6] offset mean {offset.mean():.4e} (min {offset.min():.3e}, max {offset.max():.3e}); '
          f'theta_t before mean {theta0.mean():.4e}; max rel diff vs recomputation '
          f'{np.max(np.abs(offset - expected) / expected):.2e}')
    np.testing.assert_allclose(offset, expected, rtol=1e-9)

    # After configuring, the generator is the one seeded with `seed` (fresh f draw from it)
    fresh = make_model(n_sets=n_sets, frame=FRAME_K91, gains_nonneg=True)
    fresh.set_pal_noise(**{k: noise[k] for k in ('sigma_f', 'tau_f', 'sigma_r', 'tau_r')}, seed=noise['seed'])
    np.testing.assert_array_equal(dyn._pal_f, fresh._pal_f)
    np.testing.assert_array_equal(dyn._pal_r, fresh._pal_r)
    assert dyn._noise_rng.bit_generator.state == fresh._noise_rng.bit_generator.state

    # reseed_noise == set_pal_noise with the configured parameters and the new seed
    rt.reseed_noise(dyn, cfg, 33)
    fresh.set_pal_noise(**{k: noise[k] for k in ('sigma_f', 'tau_f', 'sigma_r', 'tau_r')}, seed=33)
    np.testing.assert_array_equal(dyn._pal_f, fresh._pal_f)
    assert dyn.pal_params == fresh.pal_params
    assert dyn._noise_rng.bit_generator.state == fresh._noise_rng.bit_generator.state
