'''
Tests for the cRF <-> surround conduction delay of simulation.V1Dynamics_Surround
(docs/equations.md, Eq. du_delay). With delay Delta = n_lag dt and pool drive q = y+ * (u+)^2:

    cRF neuron i:       tau_u du_i/dt = -u_i + (sigma/2)^2 + sum_{m in cRF} N_im q_m(t)
                                                          + sum_{m in S}   N_im q_m(t - Delta)
    surround neuron i:  tau_u du_i/dt = -u_i + (sigma/2)^2 + sum_{m in S}   N_im q_m(t)
                                                          + sum_{m in cRF} N_im q_m(t - Delta)   (symmetric)

(one-way, symmetric_delay=False: the surround reads the cRF at time t). The delayed messages are
sampled once per RK4 step from the state after step t - n_lag, and held at a baseline before that.

The right-hand side against independent per-neuron references is tested in test_pal_noise.py
(test_pal_rhs_matches_reference, symmetric and one-way) and test_simulation_variants.py
(test_rhs_matches_equations_..., and the regression tests, which compare whole delayed runs with
the independent batched implementation of simulation_variants.py). This file tests the behaviour:
  1. delay 0: symmetric and one-way settings are bit-identical (the delay code is not reached);
  2. causality: after a cRF-only onset, the surround's u does not move until Delta has elapsed
     (symmetric), and moves at once (one-way); the mirror case for a surround-only onset;
  3. the delay does not move the fixed point (gains frozen);
  4. a run split into chunks with surround_msg_baseline='continue' equals one long run;
  5. invalid baselines are rejected.
'''
import contextlib
import io
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'analysis'))
import simulation as sim                # noqa: E402
from tunings import V1Tunings           # noqa: E402
from stimuli import StimulusGenerator   # noqa: E402
import response_tools as rt             # noqa: E402

sim.tqdm = lambda x, **k: x

N_RF = 13
FRAME = os.path.join(REPO, 'data/frames/N13_mercedes_K182_Frame.csv')
TCOV = os.path.join(REPO, 'data/target_covs/uniform_target_covariance_mid_c.csv')
N_SETS = 4


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


def make_model(symmetric=True, **kw):
    with quiet():
        dyn = sim.V1Dynamics_Surround(V1Tunings(N=N_RF), sim.Frame(FRAME), N_RF=N_RF, N_SETS=N_SETS,
                                      target_covariance_path=TCOV, gains_nonneg=True,
                                      symmetric_delay=symmetric, **kw)
        dyn.calibrate_theta_t(C_zz_uniform=dyn.uniform_target_covariance, uniform_target=True,
                              verbose=False)
    return dyn


SG = StimulusGenerator(N_RF=N_RF, N_SETS=N_SETS, num_angles=N_RF, tuning_width=0.75)


def run(dyn, stream, **kw):
    with quiet():
        return dyn.run_simulation(stream, **kw)


def blank_settled(dyn, settle_ms=300.0):
    '''Blank-settled state and delayed-message baseline (no delay while settling).'''
    blank = SG.oriented_drive(0.0, 0.0, 'no adaptation')
    with quiet():
        base = rt.settled_surround_msg(dyn, blank, rt.to_steps(settle_ms, dyn.dt))
    return dyn.last_state.copy(), base


def test_delay_zero_symmetric_equals_one_way_bitwise():
    rng = np.random.default_rng(0)
    stream = np.repeat(rng.uniform(0, 0.6, (N_RF * N_SETS, 6)), 150, axis=1)
    outs = []
    for symmetric in (True, False):
        dyn = make_model(symmetric)
        dyn.tau_g = 20.0
        outs.append(run(dyn, stream))
    for a, b in zip(*outs):
        assert np.array_equal(a, b)


@pytest.mark.parametrize('onset', ['cRF', 'surround'])
def test_causality_of_the_delay(onset):
    '''Start from the blank steady state with the blank baseline and switch on a stimulus in one
    region only, gains frozen at 0. The other region's u is driven only by its own (unchanged,
    blank) pool and the delayed message, so it stays exactly at its blank value for the first
    n_lag steps under the symmetric delay, and starts moving at once without it.'''
    route = 'adapt CRF only' if onset == 'cRF' else 'adapt surround only'
    z = SG.oriented_drive(np.pi / 2, 1.0, route)
    delay = 4.0
    moved_at = {}
    for symmetric in (True, False):
        dyn = make_model(symmetric)
        dyn.tau_g = np.inf
        state0, base = blank_settled(dyn)
        dyn.set_surround_delay(delay)
        n_lag = dyn.n_lag
        n = 3 * n_lag
        out = run(dyn, np.tile(z[:, None], n), initial_state=state0, surround_msg_baseline=base)
        other_u = out[2] if onset == 'cRF' else out[1]       # u_surround or u_cRF, (N_RF, n)
        u_blank = dyn.unpack_state(state0)['u_surround' if onset == 'cRF' else 'u_cRF']
        dev = np.abs(other_u - u_blank[:, None]).max(axis=0)
        moved = np.nonzero(dev > 1e-10)[0]
        moved_at[symmetric] = int(moved[0]) if moved.size else n
        # The stimulated region's own u moves at once in both cases
        own_u = out[1] if onset == 'cRF' else out[2]
        assert np.abs(own_u[:, 0] - dyn.unpack_state(state0)['u_cRF' if onset == 'cRF' else 'u_surround']).max() > 1e-10
    print(f'\n[{onset} onset, delay {delay} ms = {n_lag} steps] other region first moves at step '
          f'{moved_at[True]} (symmetric), {moved_at[False]} (one-way)')
    # State after step t uses the message from the state after step t - n_lag: the first
    # stimulus-driven message (state after step 0) is read at step n_lag.
    if onset == 'cRF':
        assert moved_at[True] == n_lag
        assert moved_at[False] == 0
    else:   # the cRF reads the surround late in both settings
        assert moved_at[True] == n_lag and moved_at[False] == n_lag


def test_delay_does_not_move_the_fixed_point():
    '''Gains frozen at 0 and a constant full-field stimulus: after settling, the delayed and
    undelayed runs reach the same state (the delayed message then equals the current one).'''
    z = SG.oriented_drive(0.7, 0.8, 'adapt CRF and surround')
    finals = []
    for delay, symmetric in ((0.0, True), (4.0, True), (4.0, False)):
        dyn = make_model(symmetric)
        dyn.tau_g = np.inf
        state0, base = blank_settled(dyn)
        dyn.set_surround_delay(delay)
        run(dyn, np.tile(z[:, None], 6000), initial_state=state0, surround_msg_baseline=base)
        s = dyn.unpack_state(dyn.last_state)
        finals.append(np.concatenate([s['y'], s['u_cRF'], s['u_surround'], s['a_cRF'], s['a_surround']]))
    err = max(np.abs(f - finals[0]).max() for f in finals[1:])
    print(f'\n[fixed point] max |delayed - undelayed| after 600 ms: {err:.2e}')
    assert err < 1e-9


@pytest.mark.parametrize('symmetric', [True, False])
def test_chunked_run_with_continue_equals_one_run(symmetric):
    rng = np.random.default_rng(3)
    stream = np.repeat(rng.uniform(0, 0.6, (N_RF * N_SETS, 12)), 100, axis=1)
    dyn = make_model(symmetric)
    dyn.tau_g, dyn.tau_mu = 20.0, 50.0
    state0, base = blank_settled(dyn)
    dyn.set_surround_delay(4.0)                            # 40 steps
    full = run(dyn, stream, initial_state=state0, surround_msg_baseline=base)
    full_c = None if dyn.cRF_msg_hist is None else dyn.cRF_msg_hist.copy()
    parts, parts_c, state = [], [], state0
    for k, m in enumerate([130, 25, 10, 400, 635]):       # some chunks shorter than n_lag
        a = sum([130, 25, 10, 400, 635][:k])
        parts.append(run(dyn, stream[:, a:a + m], initial_state=state,
                         surround_msg_baseline=base if k == 0 else 'continue'))
        state = dyn.last_state.copy()
        if symmetric:
            parts_c.append(dyn.cRF_msg_hist)
    for i in range(len(full)):
        assert np.array_equal(np.concatenate([p[i] for p in parts], axis=1), full[i]), i
    if symmetric:
        assert np.array_equal(np.concatenate(parts_c, axis=1), full_c)


def test_invalid_baselines_are_rejected():
    dyn = make_model(True)
    dyn.set_surround_delay(1.0)
    z = np.tile(SG.oriented_drive(0.3, 0.5, 'adapt CRF and surround')[:, None], 20)
    with pytest.raises(ValueError):
        run(dyn, z, surround_msg_baseline=np.zeros(N_RF))   # (N_RF,): cRF -> surround undefined
    with pytest.raises(ValueError):
        dyn._derivatives(np.zeros(dyn.state_size), z[:, 0], np.zeros(N_RF))   # no cRF_msg_delayed
    fresh = make_model(True)
    fresh.set_surround_delay(1.0)
    with pytest.raises(AssertionError):
        run(fresh, z, surround_msg_baseline='continue')     # nothing to continue
    # the one-way delay still accepts the (N_RF,) surround -> cRF baseline
    dyn.set_surround_delay(1.0, symmetric=False)
    run(dyn, z, surround_msg_baseline=np.zeros(N_RF))
    # continuing a one-way delay line under the symmetric delay is refused (it has no cRF -> surround line)
    dyn.set_surround_delay(1.0, symmetric=True)
    with pytest.raises(AssertionError):
        run(dyn, z, surround_msg_baseline='continue')
