'''
Independent verification (model-verifier) of the cRF <-> surround conduction delay in
simulation.V1Dynamics_Surround (commit ce01c98, Eq. du with delay Delta = n_lag dt).

Intended equations (q_m = y_m^+ (u_m^+)^2, y^+ = floor(y)^2, u^+ = floor(u)^(1/2)):
    cRF neuron i:      tau_u du_i/dt = -u_i + (sigma/2)^2 + sum_{m in cRF} N_im q_m(t) + sum_{m in S} N_im q_m(t - Delta)
    surround neuron i: tau_u du_i/dt = -u_i + (sigma/2)^2 + sum_{m in S}   N_im q_m(t) + sum_{m in cRF} N_im q_m(t - Delta)
One-way (symmetric_delay=False): the surround reads the cRF at time t. u, a, g, v, mu keep one cRF
copy and one representative surround copy (surround set 1). Discretization: fixed-step RK4; the
delayed term is sampled once per step from the state after step t - n_lag and held across the 4
stages; a baseline (2, N_RF) message pair before that.

Nothing here calls _surround_msg / _cRF_msg / _delay_msgs to build a reference: the references
below use their own per-neuron loops, or full-vector q histories with a delay mask on N.

Checks:
  1. RHS vs a per-neuron loop reference (N_SETS 3 and 6, non-uniform N, symmetric and one-way).
  2. Whole run (own RK4 with full q history) vs run_simulation, gains adapting, g >= 0 per step.
  3. Delay 0: symmetric flag ignored; equals the pre-change model (git ce01c98~1) bit for bit;
     the one-way delay equals the pre-change delayed model bit for bit.
  4. Stability of the delayed fast subsystem (gains frozen) at Delta = 40 ms on the full model.
  5. Gain adaptation sanity (informative) with the 40 ms symmetric delay.
'''
import contextlib
import importlib.util
import io
import os
import subprocess
import sys

import numpy as np
import pytest
from scipy.linalg import block_diag
from scipy.signal import argrelmax

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'analysis'))
import simulation as sim                # noqa: E402
from tunings import V1Tunings           # noqa: E402
from stimuli import StimulusGenerator   # noqa: E402

sim.tqdm = lambda x, **k: x

N_RF = 13
FRAME = os.path.join(REPO, 'data/frames/N13_mercedes_K182_Frame.csv')
TCOV = os.path.join(REPO, 'data/target_covs/uniform_target_covariance_mid_c.csv')


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


def constrained_N(rng, n_rf, n_sets):
    '''Random non-uniform N satisfying the representative-copy constraints: every surround set
    k >= 2 receives set 1's cRF weights, and set k's surround blocks summed over source sets equal
    set 1's. Individual surround blocks differ between sets.'''
    NT = n_rf * n_sets
    N = rng.uniform(0.2, 1.5, (NT, NT))

    def blk(k, j):
        return N[k*n_rf:(k+1)*n_rf, j*n_rf:(j+1)*n_rf]
    for k in range(2, n_sets):
        N[k*n_rf:(k+1)*n_rf, :n_rf] = N[n_rf:2*n_rf, :n_rf]
    target = sum(blk(1, j).copy() for j in range(1, n_sets))
    for k in range(2, n_sets):
        others = sum(blk(k, j).copy() for j in range(1, n_sets - 1))
        N[k*n_rf:(k+1)*n_rf, (n_sets-1)*n_rf:] = target - others
    return N


def make_model(n_sets, N_matrix=None, symmetric=True, delay=0.0, module=sim, **kw):
    with quiet():
        extra = dict(symmetric_delay=symmetric) if module is sim else {}
        dyn = module.V1Dynamics_Surround(V1Tunings(N=N_RF), module.Frame(FRAME), N_RF=N_RF,
                                         N_SETS=n_sets, target_covariance_path=TCOV,
                                         gains_nonneg=True, surround_delay=delay,
                                         N_matrix=N_matrix, **extra, **kw)
        dyn.calibrate_theta_t(C_zz_uniform=dyn.uniform_target_covariance, uniform_target=True,
                              verbose=False)
    return dyn


# ----------------------------------------------------------------------------- references
class Params:
    '''Parameters copied from a model instance (values, not code).'''
    def __init__(self, dyn):
        self.n, self.S = dyn.N_RF, dyn.N_SETS
        self.NT = self.n * self.S
        self.W = dyn.frame.W.copy()
        self.K = self.W.shape[1]
        self.Wyy = dyn.v1.W_yy.copy()
        self.N = dyn.N_matrix.copy()
        self.theta = dyn.theta_t.copy()
        self.sigma, self.beta = dyn.sigma, dyn.beta
        self.tau = dict(y=dyn.tau_y, u=dyn.tau_u, a=dyn.tau_a, g=dyn.tau_g, v=dyn.tau_v, mu=dyn.tau_mu)
        # state layout (from the docstring/unpack_state: y, u_c, u_s, a_c, a_s, g_c, g_s, v_c, v_s, mu_c, mu_s)
        n, K, NT = self.n, self.K, self.NT
        sizes = [('y', NT), ('u_c', n), ('u_s', n), ('a_c', n), ('a_s', n), ('g_c', K), ('g_s', K),
                 ('v_c', K), ('v_s', K), ('mu_c', K), ('mu_s', K)]
        self.sl, off = {}, 0
        for name, s in sizes:
            self.sl[name] = slice(off, off + s)
            off += s
        self.size = off
        assert self.size == dyn.state_size

    def delay_mask(self, delayed, symmetric):
        '''D[i, m] True where the contribution of m to i's pool arrives Delta late.'''
        n, NT = self.n, self.NT
        D = np.zeros((NT, NT), bool)
        if delayed and self.S >= 2:
            D[:n, n:] = True                 # surround -> cRF
            if symmetric:
                D[n:, :n] = True             # cRF -> surround
        return D


def ref_rhs_loop(P, state, z, q_past=None, symmetric=True):
    '''Per-neuron reference of the full RHS. q_past: full (NT,) pool drives at t - Delta, or None
    for no delay.'''
    n, S, NT, K = P.n, P.S, P.NT, P.K
    st = {k: state[s] for k, s in P.sl.items()}
    y = st['y']

    def rep(i):                    # 0 = cRF copy, 1 = representative surround copy
        return 0 if i < n else 1

    def u_of(i):
        return (st['u_c'] if rep(i) == 0 else st['u_s'])[i % n]

    def a_of(i):
        return (st['a_c'] if rep(i) == 0 else st['a_s'])[i % n]

    def v_of(i):
        return st['v_c'] if rep(i) == 0 else st['v_s']

    def yplus(m):
        return max(y[m], 0.0) ** 2

    def uplus(m):
        return max(u_of(m), 0.0) ** 0.5

    q = [yplus(m) * uplus(m) ** 2 for m in range(NT)]
    dy = np.zeros(NT)
    for i in range(NT):
        s0 = (i // n) * n
        rec = sum(P.Wyy[i % n, l] * max(y[s0 + l], 0.0) for l in range(n))   # W_yy sqrt(y+), within the RF
        fb = sum(P.W[i % n, k] * v_of(i)[k] for k in range(K))
        dy[i] = (-y[i] + P.beta * z[i] + rec / (1.0 + max(a_of(i), 0.0)) - uplus(i) * fb) / P.tau['y']
    du = {}
    for name, rows in (('u_c', range(0, n)), ('u_s', range(n, 2*n))):
        out = np.zeros(n)
        for i in rows:
            pool = 0.0
            for m in range(NT):
                cross = (i < n) != (m < n)
                late = q_past is not None and cross and (i < n or symmetric)
                pool += P.N[i, m] * (q_past[m] if late else q[m])
            out[i % n] = (-u_of(i) + (P.sigma / 2) ** 2 + pool) / P.tau['u']
        du[name] = out
    da = {}
    for name, rows in (('a_c', range(0, n)), ('a_s', range(n, 2*n))):
        da[name] = np.array([(-a_of(i) + uplus(i) + a_of(i) * uplus(i)) / P.tau['a'] for i in rows])
    rest = {}
    for tag, s0 in (('c', 0), ('s', n)):
        c = np.array([sum(P.W[l, k] * max(y[s0 + l], 0.0) for l in range(n)) for k in range(K)])
        g, v, mu = st['g_' + tag], st['v_' + tag], st['mu_' + tag]
        rest['g_' + tag] = ((c - mu) ** 2 - P.theta) / P.tau['g']
        rest['v_' + tag] = (-v + g * c) / P.tau['v']
        rest['mu_' + tag] = (-mu + c) / P.tau['mu']
    return np.concatenate([dy, du['u_c'], du['u_s'], da['a_c'], da['a_s'], rest['g_c'], rest['g_s'],
                           rest['v_c'], rest['v_s'], rest['mu_c'], rest['mu_s']])


def q_full(P, state):
    '''Full (NT,) pool drives y+ (u+)^2 of a state.'''
    st = {k: state[s] for k, s in P.sl.items()}
    u = np.concatenate([st['u_c']] + [st['u_s']] * (P.S - 1))
    return np.maximum(st['y'], 0.0) ** 2 * np.maximum(u, 0.0)


def ref_rhs_vec(P, state, z, delayed_pool, D):
    '''Vectorised reference. delayed_pool: (NT,) delayed contributions to every neuron's pool
    ((N*D) @ q_past, or the baseline in the cRF / set-1 rows).'''
    n, S = P.n, P.S
    st = {k: state[s] for k, s in P.sl.items()}
    y = st['y']
    rep = lambda c, s: np.concatenate([c] + [s] * (S - 1))
    u, a = rep(st['u_c'], st['u_s']), rep(st['a_c'], st['a_s'])
    sy = np.maximum(y, 0.0)
    up = np.sqrt(np.maximum(u, 0.0))
    q = sy ** 2 * up ** 2
    pool = np.where(D, 0.0, P.N) @ q + delayed_pool
    fb = np.concatenate([P.W @ st['v_c']] + [P.W @ st['v_s']] * (S - 1))
    dy = (-y + P.beta * z + block_diag(*[P.Wyy] * S) @ sy / (1 + np.maximum(a, 0.0)) - up * fb) / P.tau['y']
    du = (-u + (P.sigma / 2) ** 2 + pool) / P.tau['u']
    da = (-a + up + a * up) / P.tau['a']
    out = [dy, du[:n], du[n:2*n], da[:n], da[n:2*n]]
    cs = {'c': P.W.T @ sy[:n], 's': P.W.T @ sy[n:2*n]}
    out += [((cs[t] - st['mu_' + t]) ** 2 - P.theta) / P.tau['g'] for t in 'cs']
    out += [(-st['v_' + t] + st['g_' + t] * cs[t]) / P.tau['v'] for t in 'cs']
    out += [(-st['mu_' + t] + cs[t]) / P.tau['mu'] for t in 'cs']
    return np.concatenate(out)


def ref_run(P, stream, x0, n_lag, symmetric, baseline, dt):
    '''Own RK4 loop with an explicit full-vector q history. Returns states after every step and
    the number of clamp events.'''
    n = P.n
    D = P.delay_mask(n_lag > 0, symmetric)
    ND = np.where(D, P.N, 0.0)
    x = x0.copy()
    q_hist, xs, clamps = [], [], 0
    gsl = slice(P.sl['g_c'].start, P.sl['g_s'].stop)
    for t in range(stream.shape[1]):
        z = stream[:, t]
        if n_lag > 0 and t - n_lag >= 0:
            dpool = ND @ q_hist[t - n_lag]
        else:
            dpool = np.zeros(P.NT)
            if n_lag > 0:
                dpool[:n] = baseline[0]
                if symmetric:
                    dpool[n:2*n] = baseline[1]
        f = lambda s: ref_rhs_vec(P, s, z, dpool, D)
        k1 = f(x)
        k2 = f(x + 0.5 * dt * k1)
        k3 = f(x + 0.5 * dt * k2)
        k4 = f(x + dt * k3)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        clamps += int(np.sum(x[gsl] < 0))
        x[gsl] = np.maximum(x[gsl], 0.0)
        q_hist.append(q_full(P, x))
        xs.append(x.copy())
    return np.array(xs).T, clamps


def random_state(rng, P, signed=True):
    x = np.zeros(P.size)
    lo = -0.3 if signed else 0.0
    x[P.sl['y']] = rng.uniform(lo, 0.6, P.NT)
    for k in ('u_c', 'u_s'):
        x[P.sl[k]] = rng.uniform(lo * 0.1, 0.1, P.n)
    for k in ('a_c', 'a_s'):
        x[P.sl[k]] = rng.uniform(lo, 0.8, P.n)
    for k in ('g_c', 'g_s'):
        x[P.sl[k]] = rng.uniform(-0.05 if signed else 0.0, 0.2, P.K)
    for k in ('v_c', 'v_s', 'mu_c', 'mu_s'):
        x[P.sl[k]] = rng.uniform(lo * 0.2, 0.2, P.K)
    return x


# ============================================================================ 1. RHS
@pytest.mark.parametrize('n_sets', [3, 6])
@pytest.mark.parametrize('symmetric', [True, False])
def test_rhs_matches_per_neuron_reference(n_sets, symmetric):
    rng = np.random.default_rng(100 + n_sets + 10 * symmetric)
    dyn = make_model(n_sets, N_matrix=constrained_N(rng, N_RF, n_sets), symmetric=symmetric, delay=2.0)
    dyn.tau_g, dyn.tau_mu = 20.0, 50.0
    P = Params(dyn)
    assert dyn.n_lag == 20
    worst = 0.0
    for trial in range(3):
        x_now, x_past = random_state(rng, P), random_state(rng, P)
        z = rng.uniform(0, 0.3, P.NT)
        q_past = q_full(P, x_past)
        # delayed messages from my own per-neuron sums over q_past
        n = P.n
        s_msg = np.array([sum(P.N[i, m] * q_past[m] for m in range(n, P.NT)) for i in range(n)])
        c_msg = np.array([sum(P.N[i, m] * q_past[m] for m in range(n)) for i in range(n, 2 * n)])
        ref = ref_rhs_loop(P, x_now, z, q_past=q_past, symmetric=symmetric)
        got = dyn._derivatives(x_now.copy(), z, s_msg, c_msg if symmetric else None)
        err = np.max(np.abs(got - ref) / (1e-12 + np.abs(ref)).clip(min=1.0))
        worst = max(worst, err)
        np.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-10)
        # the vectorised reference used by the whole-run check agrees with the loop
        D = P.delay_mask(True, symmetric)
        np.testing.assert_allclose(ref_rhs_vec(P, x_now, z, np.where(D, P.N, 0) @ q_past, D), ref,
                                   rtol=1e-10, atol=1e-10)
        # the messages the model clocks agree with the per-neuron sums
        np.testing.assert_allclose(dyn._surround_msg(x_past), s_msg, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(dyn._cRF_msg(x_past), c_msg, rtol=1e-12, atol=1e-14)
        # undelayed reference vs the model at delay 0
        dyn.set_surround_delay(0.0)
        ref0 = ref_rhs_loop(P, x_now, z, q_past=None)
        np.testing.assert_allclose(dyn._derivatives(x_now.copy(), z, 0.0, None), ref0, rtol=1e-10, atol=1e-10)
        dyn.set_surround_delay(2.0)
    print(f'[RHS n_sets={n_sets} symmetric={symmetric}] worst scaled err {worst:.2e}')


# ============================================================================ 2. whole run
def random_stream(rng, n_sets, n_steps, hold=20):
    sg = StimulusGenerator(N_RF=N_RF, N_SETS=n_sets, num_angles=N_RF, tuning_width=0.75)
    cols = []
    for _ in range(int(np.ceil(n_steps / hold))):
        # independent orientation/contrast per set, so cRF and every surround set differ
        z = np.concatenate([sg.oriented_drive(rng.uniform(0, np.pi), rng.uniform(0, 1), 'adapt CRF only')[:N_RF]
                            for _ in range(n_sets)])
        cols.append(np.repeat(z[:, None], hold, axis=1))
    return np.concatenate(cols, axis=1)[:, :n_steps]


@pytest.mark.parametrize('delay,symmetric', [(1.0, True), (2.5, True), (4.0, True), (2.5, False), (4.0, False)])
def test_whole_run_matches_own_rk4(delay, symmetric):
    rng = np.random.default_rng(int(delay * 10) + 7 * symmetric)
    n_sets, n_steps = 4, 900
    dyn = make_model(n_sets, N_matrix=constrained_N(rng, N_RF, n_sets), symmetric=symmetric, delay=delay)
    dyn.tau_g, dyn.tau_mu = 20.0, 50.0
    P = Params(dyn)
    x0 = random_state(rng, P, signed=False)
    x0[P.sl['g_c']] *= rng.integers(0, 2, P.K)          # some gains start at 0 -> clamp exercised
    x0[P.sl['g_s']] *= rng.integers(0, 2, P.K)
    stream = random_stream(rng, n_sets, n_steps)
    baseline = rng.uniform(0.001, 0.05, (2, N_RF))
    with quiet():
        out = dyn.run_simulation(stream, initial_state=x0.copy(), surround_msg_baseline=baseline)
    (y_h, uc, us, ac, as_, gc, gs, vc, vs, muc, mus, _) = out
    X, clamps = ref_run(P, stream, x0, dyn.n_lag, symmetric, baseline, dyn.dt)
    # g >= 0 at every step (model histories)
    assert gc.min() >= 0 and gs.min() >= 0
    pairs = dict(y=(y_h, np.maximum(X[P.sl['y']], 0)), u_c=(uc, X[P.sl['u_c']]), u_s=(us, X[P.sl['u_s']]),
                 a_c=(ac, X[P.sl['a_c']]), a_s=(as_, X[P.sl['a_s']]), g_c=(gc, X[P.sl['g_c']]),
                 g_s=(gs, X[P.sl['g_s']]), v_c=(vc, X[P.sl['v_c']]), v_s=(vs, X[P.sl['v_s']]),
                 mu_c=(muc, X[P.sl['mu_c']]), mu_s=(mus, X[P.sl['mu_s']]))
    errs = {k: np.max(np.abs(a - b)) / max(1.0, np.max(np.abs(b))) for k, (a, b) in pairs.items()}
    print(f'[run delay={delay} sym={symmetric}] n_lag={dyn.n_lag} clamps={clamps} '
          f'g_c range [{gc.min():.3g}, {gc.max():.3g}] worst err {max(errs.values()):.2e} ({max(errs, key=errs.get)})')
    for k, (a, b) in pairs.items():
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-11, err_msg=k)
    np.testing.assert_allclose(dyn.last_state, X[:, -1], rtol=1e-9, atol=1e-11)
    assert clamps > 0, 'clamp never exercised - test not discriminating'
    assert np.max(np.abs(gc[:, -1] - x0[P.sl['g_c']])) > 1e-3, 'gains did not adapt'
    # discrimination: the reference with n_lag +- 1 differs from the model by far more than the tolerance
    for dl in (-1, 1):
        Xd, _ = ref_run(P, stream[:, :400], x0, dyn.n_lag + dl, symmetric, baseline, dyn.dt)
        assert np.max(np.abs(Xd[P.sl['u_c']] - uc[:, :400])) > 1e-7
        assert np.max(np.abs(Xd[P.sl['u_s']] - us[:, :400])) > 1e-7 or not symmetric


# ============================================================================ 3. delay 0
def test_delay_zero_symmetric_flag_ignored_and_rhs_ignores_messages():
    rng = np.random.default_rng(3)
    n_sets, n_steps = 4, 600
    N = constrained_N(rng, N_RF, n_sets)
    runs = {}
    for sym in (True, False):
        dyn = make_model(n_sets, N_matrix=N, symmetric=sym, delay=0.0)
        dyn.tau_g, dyn.tau_mu = 20.0, 50.0
        P = Params(dyn)
        x0 = random_state(np.random.default_rng(5), P, signed=False)
        stream = random_stream(np.random.default_rng(6), n_sets, n_steps)
        with quiet():
            runs[sym] = dyn.run_simulation(stream, initial_state=x0.copy(),
                                           surround_msg_baseline=rng.uniform(0, 1, (2, N_RF)))
        # at n_lag = 0 the delayed arguments are never read
        x = random_state(rng, P)
        z = rng.uniform(0, 0.3, P.NT)
        a = dyn._derivatives(x.copy(), z, 0.0, None)
        b = dyn._derivatives(x.copy(), z, rng.normal(size=N_RF) * 1e3, rng.normal(size=N_RF) * 1e3)
        assert np.array_equal(a, b)
        # delay below dt/2 rounds to n_lag 0
        dyn.set_surround_delay(0.04)
        assert dyn.n_lag == 0 and not dyn.delays_cRF_msg
    for A, B in zip(runs[True], runs[False]):
        assert np.array_equal(A, B)
    # and the undelayed reference
    X, _ = ref_run(P, stream, x0, 0, True, None, dyn.dt)
    np.testing.assert_allclose(runs[True][1], X[P.sl['u_c']], rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(runs[True][0], np.maximum(X[P.sl['y']], 0), rtol=1e-9, atol=1e-11)


def _load_pre_change_module(tmpdir):
    try:
        src = subprocess.run(['git', 'show', 'ce01c98~1:ORGaNICs_Whitening/simulation.py'], cwd=REPO,
                             capture_output=True, text=True, check=True).stdout
    except Exception as e:   # pragma: no cover
        pytest.skip(f'git history unavailable: {e}')
    path = os.path.join(tmpdir, 'simulation_pre_delay.py')
    with open(path, 'w') as f:
        f.write(src)
    spec = importlib.util.spec_from_file_location('simulation_pre_delay', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.tqdm = lambda x, **k: x
    return mod


@pytest.mark.parametrize('delay', [0.0, 3.0])
def test_bitwise_equal_to_pre_change_model(tmp_path, delay):
    '''delay 0 (symmetric default) and the one-way delay reproduce the pre-change model exactly.'''
    old = _load_pre_change_module(str(tmp_path))
    rng = np.random.default_rng(11)
    n_sets, n_steps = 4, 700
    N = constrained_N(rng, N_RF, n_sets)
    new_dyn = make_model(n_sets, N_matrix=N, symmetric=(delay == 0.0), delay=delay)
    old_dyn = make_model(n_sets, N_matrix=N, delay=delay, module=old)
    for d in (new_dyn, old_dyn):
        d.tau_g, d.tau_mu = 20.0, 50.0
    P = Params(new_dyn)
    x0 = random_state(rng, P, signed=False)
    stream = random_stream(rng, n_sets, n_steps)
    base = rng.uniform(0, 0.05, N_RF)
    with quiet():
        a = new_dyn.run_simulation(stream, initial_state=x0.copy(), surround_msg_baseline=base)
        b = old_dyn.run_simulation(stream, initial_state=x0.copy(), surround_msg_baseline=base)
    for A, B in zip(a, b):
        assert np.array_equal(A, B)


# ============================================================================ 4. stability
def full_model():
    dyn = make_model(6)
    dyn.tau_g = np.inf
    sg = StimulusGenerator(N_RF=N_RF, N_SETS=6, num_angles=N_RF, tuning_width=0.75)
    return dyn, sg


def settle(dyn, z, g, n_steps=6000):
    dyn.set_surround_delay(0.0)
    x0 = np.zeros(dyn.state_size)
    K = dyn.frame.K
    x0[dyn._off_g_cRF:dyn._off_g_cRF + 2 * K] = g
    with quiet():
        dyn.run_simulation(np.broadcast_to(z[:, None], (z.size, n_steps)).copy(), initial_state=x0)
    return dyn.last_state.copy()


def fast_idx(dyn):
    K = dyn.frame.K
    return np.r_[0:dyn._off_g_cRF, dyn._off_v_cRF:dyn._off_v_cRF + 2 * K]   # y, u, a, v


def perturbation_run(dyn, z, xs, delay, symmetric, n_steps, seed=0):
    rng = np.random.default_rng(seed)
    dyn.set_surround_delay(delay, symmetric=symmetric)
    base = dyn._delay_msgs(xs)
    x0 = xs.copy()
    N_TOT = dyn.N_RF * dyn.N_SETS
    sl = np.r_[0:N_TOT, dyn._off_u_cRF:dyn._off_g_cRF]   # y, u, a
    x0[sl] = xs[sl] * (1 + 0.1 * rng.uniform(-1, 1, sl.size))
    with quiet():
        out = dyn.run_simulation(np.broadcast_to(z[:, None], (z.size, n_steps)).copy(),
                                 initial_state=x0, surround_msg_baseline=base)
    y, uc, us, ac, as_ = out[:5]
    vc, vs = out[7], out[8]
    ys = np.maximum(xs[:N_TOT], 0)
    U = lambda o: xs[o:o + dyn.N_RF][:, None]
    K = dyn.frame.K
    dev = np.concatenate([y - ys[:, None], uc - U(dyn._off_u_cRF), us - U(dyn._off_u_surround),
                          ac - U(dyn._off_a_cRF), as_ - U(dyn._off_a_surround),
                          vc - xs[dyn._off_v_cRF:dyn._off_v_cRF + K, None],
                          vs - xs[dyn._off_v_surround:dyn._off_v_surround + K, None]])
    d0 = np.linalg.norm(np.concatenate([x0[:N_TOT].clip(0) - ys, (x0 - xs)[dyn._off_u_cRF:dyn._off_g_cRF]]))
    return np.linalg.norm(dev, axis=0), d0, uc[0] - xs[dyn._off_u_cRF]


@pytest.mark.parametrize('location', ['adapt CRF and surround', 'adapt CRF only'])
@pytest.mark.parametrize('gain', [0.0, 0.02])
def test_delayed_fast_subsystem_is_stable(location, gain):
    dyn, sg = full_model()
    z = sg.oriented_drive(np.pi / 2, 1.0, location)
    xs = settle(dyn, z, gain)
    # fixed point: residual of the fast subsystem, and validity (z' >= 0)
    r = dyn._derivatives(xs.copy(), z, 0.0, None)[fast_idx(dyn)]
    W = dyn.frame.W
    zp = np.linalg.solve(np.eye(N_RF) + gain * W @ W.T, z.reshape(6, N_RF).T)
    n_neg_zp = int(np.sum(zp < 0))
    # undelayed Jacobian of the fast subsystem (g, mu frozen), central differences
    idx = fast_idx(dyn)
    J = np.zeros((idx.size, idx.size))
    for c, j in enumerate(idx):
        h = 1e-7 * max(1.0, abs(xs[j]))
        xp, xm = xs.copy(), xs.copy()
        xp[j] += h
        xm[j] -= h
        J[:, c] = (dyn._derivatives(xp, z, 0.0, None)[idx] - dyn._derivatives(xm, z, 0.0, None)[idx]) / (2 * h)
    lam = np.linalg.eigvals(J)
    T = 10000   # 1 s
    res = {}
    for name, delay, sym in (('none', 0.0, True), ('sym40', 40.0, True), ('oneway40', 40.0, False)):
        d, d0, u_dev = perturbation_run(dyn, z, xs, delay, sym, T)
        t_ms = np.arange(1, T + 1) * dyn.dt
        late = d[(t_ms > 500) & (t_ms <= 1000)]
        m = (d < 1e-3 * d0) & (d > 1e-9 * d0)      # above roundoff, past the initial transient
        rate = -np.polyfit(t_ms[m], np.log(d[m]), 1)[0] if m.sum() > 20 else np.nan
        ld = np.log10(d / d0 + 1e-300)
        echoes = [p for p in argrelmax(ld, order=50)[0] if ld[p] > -12][:4]
        res[name] = dict(d0=d0, d100=d[999], d300=d[2999], dmax_late=late.max(), rate=rate, peak=d.max(),
                         echoes=', '.join(f'{t_ms[p]:.0f}ms:{d[p] / d0:.1e}' for p in echoes))
    print(f'\n[stability {location} g={gain}] max|fast residual| {np.abs(r).max():.2e}, z\'<0: {n_neg_zp}, '
          f'max Re(lambda) undelayed J {lam.real.max():.4g}/ms')
    for k, v in res.items():
        print(f'   {k:8s} d0 {v["d0"]:.3e} peak {v["peak"]:.3e} d(100ms) {v["d100"]:.3e} d(300ms) {v["d300"]:.3e} '
              f'max d(500-1000ms) {v["dmax_late"]:.3e} envelope decay {v["rate"]:.4g}/ms '
              f'local maxima of d/d0 [{v["echoes"]}]')
    assert np.abs(r).max() < 1e-6
    assert lam.real.max() < 0
    for k, v in res.items():
        assert np.isfinite(v['peak'])
        assert v['dmax_late'] < 1e-2 * v['d0'], k


# ============================================================================ 5. adaptation (informative)
def adaptation_stats(delay, T_ms=3000.0, window_ms=1000.0, seed=0, location='adapt CRF and surround'):
    dyn = make_model(6)
    dyn.tau_g, dyn.tau_mu = 100.0, 400.0
    n_steps = int(round(T_ms / dyn.dt))
    sg = StimulusGenerator(N_RF=N_RF, N_SETS=6, num_angles=N_RF, stream_length=n_steps,
                           tuning_width=0.75, contrast=0.8)
    base = 0.0
    if delay > 0:
        import response_tools as rt
        with quiet():
            base = rt.start_surround_delay(dyn, sg, delay=delay)
    np.random.seed(seed)
    stream = sg.generate_surround_ensembles(location, biased=False, duration=300)
    stream = np.concatenate([stream, np.repeat(stream[:, -1:], n_steps - stream.shape[1], 1)], 1)
    dyn.record_j = True
    with quiet():
        out = dyn.run_simulation(stream, surround_msg_baseline=base)
    gc, gs, muc, mus = out[5], out[6], out[9], out[10]
    w = slice(n_steps - int(round(window_ms / dyn.dt)), n_steps)
    stats = {}
    for tag, g, j, mu in (('cRF', gc, dyn.j_cRF_hist, muc), ('surround', gs, dyn.j_surround_hist, mus)):
        var = np.mean((j[:, w] - mu[:, w]) ** 2, axis=1)
        pos = g[:, w].min(axis=1) > 0
        ratio = var[pos] / dyn.theta_t[pos]
        pinned = int(np.sum(g[:, -1] == 0))
        stats[tag] = dict(n_pos=int(pos.sum()), pinned=pinned, ratio=ratio,
                          g_traj=g[:, ::5000], g_min=g.min(), ok=bool(np.all(np.isfinite(g))))
    return stats


@pytest.mark.parametrize('delay', [0.0, 40.0])
def test_gain_adaptation_sanity(delay):
    st = adaptation_stats(delay)
    for tag, s in st.items():
        r = s['ratio']
        q = np.percentile(r, [10, 50, 90]) if r.size else [np.nan] * 3
        print(f'\n[adapt delay={delay} {tag}] positive {s["n_pos"]}/182 pinned(end) {s["pinned"]} '
              f'var/theta p10/50/90 {q[0]:.3g}/{q[1]:.3g}/{q[2]:.3g}; mean g over K at 0,0.5,..,2.5 s: '
              f'{np.round(s["g_traj"].mean(axis=0), 4)}')
        assert s['ok'] and s['g_min'] >= 0
