'''
Tests for analysis/adapt_ensembles.py.

run_adaptation_phase: for a condition whose ensemble is routed to one region only
(ADAPT_LOCATION_FOR_COND), the other region only sees the flat baseline, so its gains, v and mu
are zeroed (docstring). This must hold for every such condition, whatever its name (e.g.
'uniform adaptation' is routed cRF-only).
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

import adapt_ensembles as AE                        # noqa: E402
from simulation import Frame, V1Dynamics_Surround   # noqa: E402
from tunings import V1Tunings                       # noqa: E402
from stimuli import StimulusGenerator               # noqa: E402

N_STEPS = 3000   # 300 ms: long enough for the surround gains to leave 0 under the flat baseline


def setup():
    with contextlib.redirect_stdout(io.StringIO()):
        dyn = V1Dynamics_Surround(V1Tunings(N=AE.N_RF), Frame(csv_path=AE.FRAME_PATH), dt=AE.DT,
                                  N_RF=AE.N_RF, N_SETS=AE.N_SETS,
                                  target_covariance_path=AE.TARGET_COV_PATH, gains_nonneg=True)
        dyn.calibrate_theta_t(C_zz_uniform=dyn.uniform_target_covariance, uniform_target=True)
    gen = StimulusGenerator(N_RF=AE.N_RF, N_SETS=AE.N_SETS, num_angles=AE.N_RF, stream_length=N_STEPS,
                            tuning_width=AE.TUNING_WIDTH, contrast=AE.ENSEMBLE_CONTRAST)
    return dyn, gen


SINGLE_REGION = [c for c, loc in AE.ADAPT_LOCATION_FOR_COND.items()
                 if loc in ('adapt CRF only', 'adapt surround only') and c != 'no adaptation']


@pytest.mark.parametrize('cond', SINGLE_REGION)
def test_unstimulated_region_zeroed(cond):
    dyn, gen = setup()
    np.random.seed(0)
    with contextlib.redirect_stdout(io.StringIO()):
        g_cRF, g_sur, v_cRF, v_sur, mu_cRF, mu_sur, _ = AE.run_adaptation_phase(dyn, gen, cond, history={})
    if AE.ADAPT_LOCATION_FOR_COND[cond] == 'adapt CRF only':
        unstim, stim = (g_sur, v_sur, mu_sur), g_cRF
    else:
        unstim, stim = (g_cRF, v_cRF, mu_cRF), g_sur
    for x in unstim:
        assert np.all(x == 0)
    assert np.any(stim > 0)
