'''Checks of the closed-form firing-rate version of Figure 2 (analysis/power_law.py: steady_state_rates,
breakdown_variant) against the model's own offline fixed point (response_tools.get_response_offline,
Eq. y_steady with gains frozen) and against the membrane-potential closed form it replaces.'''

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


@pytest.fixture(scope='module')
def model():
    dyn = V1Dynamics_Surround(V1Tunings(N=N_RF), Frame(csv_path=PL.FRAME_PATH), dt=PL.DT, N_RF=N_RF,
                              N_SETS=N_SETS, target_covariance_path=PL.TARGET_COV_PATH, gains_nonneg=True)
    stim = StimulusGenerator(N_RF=N_RF, N_SETS=N_SETS, num_angles=N_RF, stream_length=1, contrast=1.0)
    return dyn, stim


def test_pool_is_all_ones_and_drive_nonnegative(model):
    '''The closed form assumes an all-ones normalization pool and z' >= 0 (no rectification).'''
    dyn, stim = model
    assert np.all(dyn.N_matrix == 1)
    for c in PL.CONTRAST_SERIES:
        assert np.all(stim.oriented_drive(0.0, c, 'adapt CRF and surround') > 0)


@pytest.mark.parametrize('test', PL.VARIANT_TESTS)
@pytest.mark.parametrize('k', range(1, N_SETS + 1))
@pytest.mark.parametrize('c', [0.05, 0.8])
def test_closed_form_rates_match_offline_fixed_point(model, test, k, c):
    '''For whole numbers of adapted RFs, the closed-form cRF rates equal the model's offline fixed point
    (gains zero, adaptation imposed by scaling the drive of the k adapted sets) to 1e-12, at the rarest,
    a middle and the most common probe density.'''
    dyn, stim = model
    full = stim.oriented_drive(0.0, c, 'adapt CRF and surround')
    z = full[:N_RF]
    A0 = np.linalg.norm(z)
    for A in (A0, 0.5 * A0, 0.1 * A0):
        drive = np.zeros(N_RF * N_SETS) if test == 'same' else full.copy()
        drive[:k * N_RF] = full[:k * N_RF] * A / A0          # the k adapted sets, cRF first
        offline = get_response_offline(dyn, drive, np.zeros((drive.size, drive.size)))[:N_RF]
        unadapted = (N_SETS - k) * A0 ** 2 if test == 'large' else 0.0
        closed = PL.steady_state_rates(z, A, lambda a: dyn.sigma ** 2 + unadapted + k * a ** 2)
        np.testing.assert_allclose(closed, offline, rtol=1e-12, atol=1e-15)


def test_rates_are_squared_membrane_magnitudes(model):
    '''With the drive scaled (shape fixed), ||floor(y)^2|| = kappa ||y||^2 with kappa = ||z^2|| / ||z||^2, so
    log rate ratios are exactly twice the membrane-potential log ratios at exponent B/2.'''
    dyn, stim = model
    z = stim.oriented_drive(0.0, PL.PROBE_CONTRAST, 'adapt CRF only')[:N_RF]
    A0, s = np.linalg.norm(z), dyn.sigma
    A = A0 * np.logspace(-1, 0, 7)
    for k in (1.2, 3.6, 6.0):
        pool = lambda a: s ** 2 + (N_SETS - k) * A0 ** 2 + k * a ** 2
        rate_mag = np.linalg.norm(PL.steady_state_rates(z, A, pool), axis=0)
        membrane_mag = A / np.sqrt(pool(A))                   # the replaced closed form, ||y||
        kappa = np.linalg.norm(z ** 2) / A0 ** 2
        np.testing.assert_allclose(rate_mag, kappa * membrane_mag ** 2, rtol=1e-12)


def test_breakdown_variant_uses_rates(model):
    '''Before normalization the rates follow p^B with B = NORMATIVE_BETA (drive exponent B / 2), and the
    fit summary is normalized by B.'''
    dyn, stim = model
    P = PL.environment_densities(np.linspace(0, np.pi, PL.PROBE_RES, endpoint=False))
    z = stim.oriented_drive(0.0, PL.PROBE_CONTRAST, 'adapt CRF only')[:N_RF]
    v = PL.breakdown_variant(z, dyn.sigma, P, [6.0], 'large')
    assert v['beta'] == PL.NORMATIVE_BETA and v['beta_membrane'] == PL.NORMATIVE_BETA / 2
    np.testing.assert_allclose(v['no_norm'], (v['p'] / v['p'].max()) ** PL.NORMATIVE_BETA, rtol=1e-12)
    beta_fit, r2 = PL.fit_power_law(v['x'], v['y'][0])
    np.testing.assert_allclose(v['summary'][0, 1:], [beta_fit / PL.NORMATIVE_BETA, r2], rtol=1e-12)
