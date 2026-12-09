'''Independent end-to-end checks of Figure 2's closed form (analysis/power_law.py: breakdown_variant).

tests/test_power_law_rates.py checks steady_state_rates against the offline fixed point, but with a pool
lambda written in the test itself, so it does not exercise the pool, the constant C, the curves or the
scatter / fit pipeline inside breakdown_variant. Here every output of breakdown_variant is rebuilt from
the model's own fixed point (response_tools.get_response_offline, Eq. y_steady with gains zero) with the
adaptation imposed by scaling the drive of the adapted receptive-field sets:
  - drive magnitude of the adapted sets A = C p^(B/2), B = NORMATIVE_BETA, C such that A(p_min) = A0;
  - rates floor(y)^2, magnitude ||floor(y)^2|| of the cRF block;
  - 'large' test: every set carries the probe (unadapted sets at A0); 'same': only the adapted sets.
Each probe is built at its own orientation (not reused from orientation 0), so the closed form's use of a
single drive shape for all probes is tested as well. Non-integer k is realized by one set whose squared
magnitude is the fractional mix f A^2 + (1 - f) A0^2 (or f A^2 for a same-size test): with an all-ones
normalization pool only the sum of squared drives enters the denominator, so this is an exact
fixed-point realization of the closed form's pool.'''

import itertools
import os
import sys

import numpy as np
import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, 'analysis'))

import power_law as PL                                       # noqa: E402
from response_tools import get_response_offline              # noqa: E402
from simulation import Frame, V1Dynamics_Surround            # noqa: E402
from stimuli import StimulusGenerator                        # noqa: E402
from tunings import V1Tunings                                # noqa: E402

N_RF, N_SETS = PL.N_RF, PL.N_SETS
B = PL.NORMATIVE_BETA


@pytest.fixture(scope='module')
def model():
    dyn = V1Dynamics_Surround(V1Tunings(N=N_RF), Frame(csv_path=PL.FRAME_PATH), dt=PL.DT, N_RF=N_RF,
                              N_SETS=N_SETS, target_covariance_path=PL.TARGET_COV_PATH, gains_nonneg=True)
    stim = StimulusGenerator(N_RF=N_RF, N_SETS=N_SETS, num_angles=N_RF, stream_length=1,
                             contrast=PL.ADAPT_CONTRAST)
    return dyn, stim


def offline_cRF_rate_magnitude(dyn, stim, theta, c, A, k, test):
    '''||floor(y)^2|| of the cRF block at the model's fixed point (gains zero) for a probe at
    orientation theta and contrast c, the first k sets (k may be fractional) adapted to magnitude A.'''
    probe = stim.oriented_drive(theta, c, 'adapt CRF and surround').reshape(N_SETS, N_RF)
    A0 = np.linalg.norm(probe[0])
    scale = np.ones(N_SETS) if test == 'large' else np.zeros(N_SETS)
    n_full = int(np.floor(k + 1e-12))
    scale[:n_full] = A / A0
    f = k - n_full
    if f > 1e-12:
        mix = f * A ** 2 + ((1 - f) * A0 ** 2 if test == 'large' else 0.0)
        scale[n_full] = np.sqrt(mix) / A0
    drive = (probe * scale[:, None]).ravel()
    assert np.all(drive >= 0)                                         # z' >= 0: nothing rectified
    rates = get_response_offline(dyn, drive, np.zeros((drive.size, drive.size)))
    return np.linalg.norm(rates[:N_RF])


def independent_variant(dyn, stim, c, sizes, test):
    angles = np.linspace(0, np.pi, PL.PROBE_RES, endpoint=False)
    P = {e: np.cosh(kap * np.cos(angles - np.deg2rad(cen))) / (np.pi * np.i0(kap))
         for e, (cen, kap) in PL.ENVIRONMENTS.items()}
    A0 = np.linalg.norm(stim.oriented_drive(0.0, c, 'adapt CRF and surround')[:N_RF])
    p_min = min(v.min() for v in P.values())
    p_max = max(v.max() for v in P.values())
    C = A0 / p_min ** (B / 2)                                         # A(p_min) = A0 for any sign of B
    pairs = list(itertools.combinations(PL.ENVIRONMENTS, 2))
    x = np.concatenate([np.log10(P[X] / P[Y]) for X, Y in pairs])
    p = np.logspace(np.log10(p_min), np.log10(p_max), 300)
    curves, ys, summary = [], [], []
    for k in sizes:
        Rp = np.array([offline_cRF_rate_magnitude(dyn, stim, 0.0, c, C * q ** (B / 2), k, test) for q in p])
        curves.append(Rp / Rp[-1])
        R = {e: np.array([offline_cRF_rate_magnitude(dyn, stim, th, c, C * q ** (B / 2), k, test)
                          for th, q in zip(angles, P[e])]) for e in P}
        y = np.concatenate([np.log10(R[X] / R[Y]) for X, Y in pairs])
        ys.append(y)
        slope = np.sum(x * y) / np.sum(x ** 2)
        r2 = 1 - np.sum((y - slope * x) ** 2) / np.sum((y - y.mean()) ** 2)
        summary.append((k, slope / B, r2))
    return dict(p=p, curves=np.array(curves), x=x, y=np.array(ys), summary=np.array(summary), C=C, A0=A0, P=P)


def test_production_drive_is_the_large_test_block(model):
    '''closed_form_breakdown takes z_cRF from the 'adapt CRF only' routing; the closed-form pool assumes
    every set of a large test carries that same drive (magnitude A0).'''
    _, stim = model
    for c in PL.CONTRAST_SERIES:
        z_cRF = stim.oriented_drive(0.0, c, 'adapt CRF only')[:N_RF]
        large = stim.oriented_drive(0.0, c, 'adapt CRF and surround').reshape(N_SETS, N_RF)
        np.testing.assert_array_equal(large, np.tile(z_cRF, (N_SETS, 1)))


def test_probe_magnitude_is_orientation_independent(model):
    '''The closed form reuses the orientation-0 drive for every probe; valid only if ||z|| and ||z^2|| are
    the same at all probe orientations (probes at the neuron preferences).'''
    _, stim = model
    angles = np.linspace(0, np.pi, PL.PROBE_RES, endpoint=False)
    for c in (0.05, 0.8):
        Z = np.array([stim.oriented_drive(th, c, 'adapt CRF and surround')[:N_RF] for th in angles])
        np.testing.assert_allclose(np.linalg.norm(Z, axis=1), np.linalg.norm(Z[0]), rtol=1e-13)
        np.testing.assert_allclose(np.linalg.norm(Z ** 2, axis=1), np.linalg.norm(Z[0] ** 2), rtol=1e-13)


@pytest.mark.parametrize('test', PL.VARIANT_TESTS)
@pytest.mark.parametrize('c', [0.05, 0.8])
def test_breakdown_variant_matches_offline_fixed_point(model, test, c):
    '''Every output of breakdown_variant (C, A0, curves, scatter log ratios, fit summary) equals the same
    pipeline built from the model's offline fixed point, for whole and fractional adaptor sizes.'''
    dyn, stim = model
    sizes = [share * N_SETS for share in PL.ADAPTED_SHARES]          # 1.2, 2.4, 3.6, 4.8, 6
    ref = independent_variant(dyn, stim, c, sizes, test)
    v = PL.breakdown_variant(stim.oriented_drive(0.0, c, 'adapt CRF only')[:N_RF], dyn.sigma, ref['P'], sizes, test)
    np.testing.assert_allclose(v['A0'], ref['A0'], rtol=1e-14)
    np.testing.assert_allclose(v['C'], ref['C'], rtol=1e-12)
    np.testing.assert_allclose(v['p'], ref['p'], rtol=1e-14)
    np.testing.assert_allclose(v['x'], ref['x'], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(v['curves'], ref['curves'], rtol=1e-10)
    np.testing.assert_allclose(v['y'], ref['y'], rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(v['summary'], ref['summary'], rtol=1e-9, atol=1e-12)


def test_rarest_probe_unadapted_and_adaptation_only_suppresses(model):
    '''C puts the rarest probe at A0; every other probe has A <= A0 (B < 0: gains can only suppress).'''
    dyn, stim = model
    z = stim.oriented_drive(0.0, PL.PROBE_CONTRAST, 'adapt CRF only')[:N_RF]
    P = PL.environment_densities(np.linspace(0, np.pi, PL.PROBE_RES, endpoint=False))
    v = PL.breakdown_variant(z, dyn.sigma, P, [N_SETS], 'large')
    p_all = np.concatenate(list(P.values()))
    A = v['C'] * p_all ** (B / 2)
    np.testing.assert_allclose(A.max(), v['A0'], rtol=1e-12)
    assert np.all(A <= v['A0'] * (1 + 1e-12))


def test_one_adapted_rf_large_test_preserves_most_of_the_power_law(model):
    '''Sanity of direction: with the unadapted surround dominating the pool the exponent ratio is near 1,
    and filling the pool with adapted RFs reduces it monotonically (row 1 of Figure 2).'''
    dyn, stim = model
    z = stim.oriented_drive(0.0, PL.PROBE_CONTRAST, 'adapt CRF only')[:N_RF]
    P = PL.environment_densities(np.linspace(0, np.pi, PL.PROBE_RES, endpoint=False))
    v = PL.breakdown_variant(z, dyn.sigma, P, [share * N_SETS for share in PL.ADAPTED_SHARES], 'large')
    ratios = v['summary'][:, 1]
    assert np.all(np.diff(ratios) < 0)
    assert 0 < ratios[-1] < ratios[0] <= 1
