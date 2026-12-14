'''
alternative_rules.py

Supplementary Note 4 (draft): alternative adaptation rules in the same circuit. Each rule is run
through the protocol of analysis/adapt_single_stimulus.py (Fig. 1 of the main text) with
everything else held the same.

Rules (columns of the figure):
  covariance   Covariance homeostasis (the model of the main text): frame N13_mercedes_K182,
               tau_g dg/dt = (j - mu)^2 - theta_t, theta_t = diag(W^T Sigma_target W).
  variance     Variance normalization: identity frame (K = N_RF = 13, interneuron k reads and
               feeds back onto principal neuron k only); gain dynamics unchanged, so
               theta_t = diag(Sigma_target).
  first_order  First-order homeostasis: identity frame; tau_g dg/dt = j - theta_1 (no mean
               subtraction), with j = W^T sqrt(y+) = floor(y) and theta_1 the mean, over
               orientations, of the unadapted (g = 0) fixed-point response y of the cRF neurons to
               a large grating at contrast 0.8. Feedback is unchanged (u+ * W v, v -> g * j).

In every case the gains are clamped to g >= 0, and the probe responses are computed from the
analytical fixed point (Eq. S17), which holds for any feedback of the form W D(g) W^T.

Rows of the figure (Fig. 1b,c of the main text, from adapt_single_stimulus.py):
  1  contrast-response functions of the cRF population (mean firing rate of the 13 cRF neurons)
     at the adaptor orientation
  2  tuning curves of the flank neuron (69.2 deg, 20.8 deg from the 90 deg adaptor)
The gain trajectories and membrane-potential curves are still saved in the .npz.

Run from ORGaNICs_Whitening/:
    python supplementary/alternative_rules.py            # simulate, save .npz, plot
    python supplementary/alternative_rules.py --plot     # replot from the saved .npz
    python supplementary/alternative_rules.py --smoke    # short adaptation (smoke test, not saved)
    add --fano F to put Poisson-like noise (Fano factor F) in the gain pathway; outputs get a
    _fanoF suffix
    add --protocol ensemble to adapt as in adapt_ensembles.py (biased ensemble, 8.4 s, 40 ms
    surround delay) instead of to one prolonged adaptor; outputs get an _ensemble suffix
'''

import argparse
import datetime
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, 'analysis'))
sys.path.insert(0, HERE)

import plotstyle as ps                                                # noqa: E402  (Agg backend)
import matplotlib.pyplot as plt                                       # noqa: E402

from simulation import Frame, V1Dynamics_Surround                     # noqa: E402
from stimuli import StimulusGenerator                                 # noqa: E402
from tunings import V1Tunings                                         # noqa: E402
from response_tools import (offline_gain_operator, get_response_offline,  # noqa: E402
                            curve_peak_deg, to_steps, settled_surround_msg, start_surround_delay)
import adapt_single_stimulus as ASS                                   # noqa: E402
import adapt_ensembles as AE                                          # noqa: E402

RULES = ['covariance', 'variance', 'first_order']
RULE_LABEL = {'covariance': 'Covariance homeostasis',
              'variance': 'Variance normalization',
              'first_order': 'First-order equalization'}
ADAPTOR_LABEL = {'no adaptation': 'No adaptation', 'adapt CRF only': 'Small adaptor',
                 'adapt surround only': 'Annulus adaptor', 'adapt CRF and surround': 'Large adaptor'}
OUT_NAME = None                 # figure basename override (CLI --out)
FIRST_ORDER_CONTRAST = 0.8      # contrast of the large grating that sets theta_1
N_TARGET_ANGLES = 180           # orientations averaged to obtain theta_1
GAIN_SUBSAMPLE = 10             # store every 10th step of the gain trajectories
FANO = 0.0                      # Fano factor of the Poisson-like noise in the gain pathway (CLI --fano)
PROTOCOL = 'single'             # 'single' (adapt_single_stimulus.py) or 'ensemble' (adapt_ensembles.py)
NOISE = None                    # optional dict(kind, loc, amp, bin_steps) applied by build() (noise_sweep.py)
VAR_NOISE = None                # optional noise dict applied to the variance-normalization rule only (CLI --variance-noise)
VAR_SCALE = 1.0                 # variance-normalization targets = VAR_SCALE * diag(Sigma_target) (CLI --var-scale)

RESULTS_BASE = os.path.join(HERE, 'results', 'alternative_rules')
FIG_STEM = os.path.join(HERE, 'figures', 'fig_alternative_rules')


def _suffix():
    return (('' if PROTOCOL == 'single' else f'_{PROTOCOL}') + ('' if FANO == 0 else f'_fano{FANO:g}')
            + ('' if VAR_SCALE == 1 else f'_varscale{VAR_SCALE:g}')
            + ('' if VAR_NOISE is None else '_varnoise'))


def results_path():
    return RESULTS_BASE + _suffix() + '.npz'


def fig_base():
    return os.path.join(HERE, 'figures', OUT_NAME) if OUT_NAME else FIG_STEM + _suffix()


class GainRuleDynamics(V1Dynamics_Surround):
    '''V1Dynamics_Surround with optional noise and an optional first-order gain rule. Eqs. dg and
    dmu (and, for noise_loc='response', Eq. dv) are recomputed here; every other equation is the
    parent's. With noise_kind='none' and first_order=False the derivatives are identical to
    V1Dynamics_Surround's.

    Noise (xi ~ N(0, 1), independent per neuron, held for noise_bin_steps time steps and across
    the four RK4 evaluations of each step; the cRF and the representative surround set get
    independent samples, and every surround set shares the representative sample, as the model's
    shared surround copy requires):
      noise_kind   'white'    s + amp * xi                (constant variance amp^2)
                   'poisson'  s + sqrt(amp * s+) * xi     (variance = Fano factor amp x signal, the
                                                           Gaussian approximation in stimuli.py)
      noise_loc    'gain'      s = r = sqrt(y+) as read by the gain pathway only: j in Eqs. dg, dmu
                   'response'  s = r as read by the adaptation interneurons: j in Eqs. dv, dg, dmu
                   'input'     s = z, the input drive of every principal cell (whole circuit)
    '''

    noise_kind = 'none'
    noise_loc = 'gain'
    noise_amp = 0.0
    noise_bin_steps = 1
    first_order = False  # tau_g dg/dt = j - theta_first instead of (j - mu)^2 - theta_t
    theta_first = None   # (K,) first-order targets

    _calls = 0
    _xi = None

    def _noise(self, s, xi):
        if self.noise_kind == 'white':
            return s + self.noise_amp * xi
        return s + np.sqrt(self.noise_amp * np.maximum(s, 0.0)) * xi

    def _derivatives(self, state, z_t, surround_msg_delayed, cRF_msg_delayed=None):
        K, N_RF, N_SETS, W = self.frame.K, self.N_RF, self.N_SETS, self.frame.W
        # run_simulation evaluates _derivatives 4 times per RK4 step
        if self._calls % 4 == 0 and (self._calls // 4) % self.noise_bin_steps == 0:
            self._xi = np.random.standard_normal((2, N_RF))
        self._calls += 1
        noisy = self.noise_kind != 'none'

        if noisy and self.noise_loc == 'input':
            z_t = self._noise(z_t, np.concatenate([self._xi[0]] + [self._xi[1]] * (N_SETS - 1)))
        d = super()._derivatives(state, z_t, surround_msg_delayed, cRF_msg_delayed)

        r = np.maximum(state[:N_RF * N_SETS], 0.0)          # sqrt(y+) = floor(y)
        r_sets = [r[:N_RF], r[N_RF:2 * N_RF] if N_SETS >= 2 else np.zeros(N_RF)]
        offs = [(self._off_g_cRF, self._off_mu_cRF, self._off_v_cRF),
                (self._off_g_surround, self._off_mu_surround, self._off_v_surround)]
        for s, (off_g, off_mu, off_v) in enumerate(offs):
            r_s = (self._noise(r_sets[s], self._xi[s])
                   if noisy and self.noise_loc in ('gain', 'response') else r_sets[s])
            j = W.T @ r_s
            mu = state[off_mu:off_mu + K]
            if self.first_order:
                d[off_g:off_g + K] = (j - self.theta_first) / self.tau_g             # first-order rule
            else:
                d[off_g:off_g + K] = ((j - mu) ** 2 - self.theta_t) / self.tau_g      # Eq. dg
            d[off_mu:off_mu + K] = (-mu + j) / self.tau_mu                             # Eq. dmu
            if noisy and self.noise_loc == 'response':
                g = state[off_g:off_g + K]
                d[off_v:off_v + K] = (-state[off_v:off_v + K] + g * j) / self.tau_v    # Eq. dv
        return d


def identity_frame(n):
    return SimpleNamespace(W=np.eye(n), dim=n, K=n)


def build(rule, stim_gen, target_cov_path=None):
    tunings = V1Tunings(N=ASS.N_RF)
    frame = Frame(csv_path=ASS.FRAME_PATH) if rule == 'covariance' else identity_frame(ASS.N_RF)
    dyn = GainRuleDynamics(tunings, frame, dt=ASS.DT, N_RF=ASS.N_RF, N_SETS=ASS.N_SETS,
                           target_covariance_path=target_cov_path or ASS.TARGET_COV_PATH,
                           gains_nonneg=True)
    if FANO > 0:   # --fano: Poisson-like noise in the gain pathway, resampled every step
        dyn.noise_kind, dyn.noise_loc, dyn.noise_amp, dyn.noise_bin_steps = 'poisson', 'gain', FANO, 1
    noise = NOISE if NOISE is not None else (VAR_NOISE if rule == 'variance' else None)
    if noise is not None:
        dyn.noise_kind, dyn.noise_loc = noise['kind'], noise['loc']
        dyn.noise_amp, dyn.noise_bin_steps = noise['amp'], noise['bin_steps']
    dyn.first_order = rule == 'first_order'
    dyn.calibrate_theta_t(C_zz_uniform=dyn.uniform_target_covariance, uniform_target=True,
                          verbose=False)
    if rule == 'variance':
        dyn.theta_t = VAR_SCALE * dyn.theta_t
    if rule == 'first_order':
        # Mean unadapted (g = 0) fixed-point response of the cRF neurons to a large grating at
        # contrast 0.8, averaged over orientations: one target shared by every interneuron.
        M0 = np.zeros((dyn.N_RF * dyn.N_SETS,) * 2)
        angles = np.linspace(0, np.pi, N_TARGET_ANGLES, endpoint=False)
        probes = np.stack([stim_gen.oriented_drive(a, FIRST_ORDER_CONTRAST, 'adapt CRF and surround')
                           for a in angles], axis=1)
        y0 = get_response_offline(dyn, probes, M0, rectify=False)[:dyn.N_RF]
        dyn.theta_first = np.full(frame.K, np.maximum(y0, 0).mean())
        dyn.theta_t = dyn.theta_first.copy()   # only used by run_adaptation_phase's printout
    return dyn


def adapt_single(rule, stim_gen, adapt_steps):
    '''Fig. 1 protocol (adapt_single_stimulus.py): one prolonged adaptor per condition.'''
    dyn = build(rule, stim_gen)
    ASS.ADAPTATION_STEPS = adapt_steps
    ASS.SIM_HISTORY.clear()
    msg = start_surround_delay(dyn, stim_gen)   # 40 ms cRF <-> surround delay, as in adapt_single_stimulus.py
    frozen = {cond: ASS.run_adaptation_phase(dyn, stim_gen, cond, msg)[:2] for cond in ASS.CONDITIONS}
    g_hist = ASS.SIM_HISTORY['adapt CRF and surround']
    return dyn, frozen, g_hist, ASS.ADAPTOR_THETA


def adapt_ensemble(rule, stim_gen, adapt_steps):
    '''Fig. 3 protocol (adapt_ensembles.run_adaptation_phase): biased ensemble (adaptor shown 1/3
    of the time) of 30 ms gratings at contrast 0.8, routed per condition; low-contrast target;
    40 ms cRF <-> surround delay, with the settled baseline signals before they arrive. As in
    adapt_ensembles.py, the region that only sees the flat baseline has its gains zeroed.'''
    dyn = build(rule, stim_gen, AE.TARGET_COV_PATH)
    flat = stim_gen.oriented_drive(0.0, 0.0, 'no adaptation')
    msg = settled_surround_msg(dyn, flat, AE.BASELINE_SETTLE_STEPS)
    dyn.set_surround_delay(AE.SURROUND_DELAY)
    AE.SIM_HISTORY.clear()
    K = dyn.frame.K
    frozen = {'no adaptation': (np.zeros(K), np.zeros(K))}
    for cond in ASS.CONDITIONS[1:]:
        frozen[cond] = AE.run_adaptation_phase(dyn, stim_gen, cond, surround_msg_baseline=msg)[:2]
    g_hist = AE.SIM_HISTORY['adapt CRF and surround']['g_cRF_hist']
    adaptor_theta = stim_gen.theta_inputs[stim_gen.num_angles // 2]
    return dyn, frozen, g_hist, adaptor_theta


def run_rule(rule, stim_gen, adapt_steps):
    print(f'\n=== {RULE_LABEL[rule]} ({PROTOCOL}) ===')
    adapt = adapt_single if PROTOCOL == 'single' else adapt_ensemble
    dyn, frozen, g_hist, adaptor_theta = adapt(rule, stim_gen, adapt_steps)
    bad = [c for c, v in frozen.items() if not np.all(np.isfinite(np.asarray(v)))]
    if bad:
        raise FloatingPointError(f'non-finite gains after adaptation in {bad}')
    assert all(np.all(np.asarray(v) >= 0) for v in frozen.values())

    crf = slice(0, ASS.N_RF)
    full = lambda th, c: stim_gen.oriented_drive(th, c, 'adapt CRF and surround')
    M = {cond: offline_gain_operator(dyn, *frozen[cond]) for cond in ASS.CONDITIONS}
    zmin = {}

    def respond(cond, probes, rectify=True):
        zp = np.linalg.solve(np.eye(probes.shape[0]) + M[cond], probes)
        zmin[cond] = min(zmin.get(cond, np.inf), zp[crf].min())
        return get_response_offline(dyn, probes, M[cond], rectify=rectify)

    # Contrast-response functions at the adaptor orientation: mean firing rate of the cRF
    # population (l2 norm kept for comparison with adapt_single_stimulus.py)
    P_c = np.stack([full(adaptor_theta, c) for c in ASS.CRF_CONTRASTS], axis=1)
    rates_c = {cond: respond(cond, P_c)[crf] for cond in ASS.CONDITIONS}
    crf_curves = {cond: rates_c[cond].mean(axis=0) for cond in ASS.CONDITIONS}
    crf_l2 = {cond: np.linalg.norm(rates_c[cond], axis=0) for cond in ASS.CONDITIONS}

    # Row 3: flank-neuron tuning curves
    angles = np.linspace(0, np.pi, ASS.N_PROBES, endpoint=False)
    P_t = np.stack([full(a, ASS.PROBE_CONTRAST) for a in angles], axis=1)
    adaptor_idx = stim_gen.num_angles // 2
    flank_idx = (adaptor_idx - 1) % ASS.N_RF
    flank = {cond: respond(cond, P_t)[crf][flank_idx] for cond in ASS.CONDITIONS}

    # Row 4: membrane potential of the adaptor-tuned cRF neuron vs contrast
    vm = {cond: respond(cond, P_c, rectify=False)[crf][adaptor_idx] for cond in ASS.CONDITIONS}

    g_hist = g_hist[:, ::GAIN_SUBSAMPLE]
    out = {'adaptor_deg': np.degrees(adaptor_theta)}
    for cond in ASS.CONDITIONS:
        key = cond.replace(' ', '_')
        out[f'{rule}/crf/{key}'] = crf_curves[cond]
        out[f'{rule}/crf_l2/{key}'] = crf_l2[cond]
        out[f'{rule}/flank/{key}'] = flank[cond]
        out[f'{rule}/vm/{key}'] = vm[cond]
        out[f'{rule}/g_cRF_final/{key}'] = frozen[cond][0]
        out[f'{rule}/g_surround_final/{key}'] = frozen[cond][1]
        out[f'{rule}/zprime_min/{key}'] = zmin[cond]
    out[f'{rule}/g_hist'] = g_hist
    out[f'{rule}/theta'] = dyn.theta_first if rule == 'first_order' else dyn.theta_t
    out[f'{rule}/flank_idx'] = flank_idx
    if PROTOCOL == 'ensemble':
        out[f'{rule}/theta_note'] = 'theta from ' + os.path.basename(AE.TARGET_COV_PATH)
    return out


def simulate(smoke=False):
    np.random.seed(0)
    if PROTOCOL == 'single':
        adapt_ms = 200.0 if smoke else 4200.0
        stim_gen = StimulusGenerator(N_RF=ASS.N_RF, N_SETS=ASS.N_SETS, num_angles=ASS.N_RF,
                                     tuning_width=ASS.TUNING_WIDTH)
    else:
        adapt_ms = 300.0 if smoke else AE.ADAPTATION_DURATION
        stim_gen = StimulusGenerator(N_RF=AE.N_RF, N_SETS=AE.N_SETS, num_angles=AE.N_RF,
                                     stream_length=to_steps(adapt_ms, ASS.DT, 'adapt_ms'),
                                     tuning_width=AE.TUNING_WIDTH, contrast=AE.ENSEMBLE_CONTRAST)
    adapt_steps = to_steps(adapt_ms, ASS.DT, 'adapt_ms')
    out = {}
    for rule in RULES:
        out.update(run_rule(rule, stim_gen, adapt_steps))
    out['adapt_ms'] = adapt_ms
    out['crf_contrasts'] = ASS.CRF_CONTRASTS
    out['probe_angles_deg'] = np.degrees(np.linspace(0, np.pi, ASS.N_PROBES, endpoint=False))
    out['gain_t_ms'] = np.arange(0, adapt_steps, GAIN_SUBSAMPLE) * ASS.DT + ASS.DT
    if smoke:
        report(out)
        return
    os.makedirs(os.path.dirname(results_path()), exist_ok=True)
    np.savez(results_path(), **out)
    single = PROTOCOL == 'single'
    params = dict(seed=0, protocol=PROTOCOL, dt_ms=ASS.DT, adapt_ms=adapt_ms,
                  adaptor_theta_deg=float(out['adaptor_deg']),
                  adaptor_contrast=ASS.ADAPTOR_CONTRAST if single else AE.ENSEMBLE_CONTRAST,
                  probe_contrast=ASS.PROBE_CONTRAST,
                  surround_delay_ms=AE.SURROUND_DELAY, symmetric_delay=True,
                  stimulus_ms=None if single else AE.STIMULUS_DURATION,
                  target_cov=os.path.basename(ASS.TARGET_COV_PATH if single else AE.TARGET_COV_PATH),
                  frame=os.path.basename(ASS.FRAME_PATH),
                  first_order_contrast=FIRST_ORDER_CONTRAST, rules=RULE_LABEL, fano=FANO, var_scale=VAR_SCALE,
                  variance_noise=VAR_NOISE,
                  git_commit=subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO_ROOT,
                                            capture_output=True, text=True).stdout.strip(),
                  date=datetime.datetime.now().isoformat(timespec='seconds'))
    with open(results_path().replace('.npz', '_params.json'), 'w') as f:
        json.dump(params, f, indent=2)
    print('saved', results_path())


def report(d):
    ang = d['probe_angles_deg']
    for rule in RULES:
        print(f"\n{RULE_LABEL[rule]}: theta = {np.unique(np.round(d[f'{rule}/theta'], 6))[:4]}")
        ctrl = curve_peak_deg(d[f'{rule}/flank/no_adaptation'], ang)
        for cond in ASS.CONDITIONS:
            key = cond.replace(' ', '_')
            g = d[f'{rule}/g_cRF_final/{key}']
            gs = d[f'{rule}/g_surround_final/{key}']
            shift = ((curve_peak_deg(d[f'{rule}/flank/{key}'], ang) - ctrl + 90) % 180) - 90
            r = d[f'{rule}/crf/{key}'] / d[f'{rule}/crf/no_adaptation'].max()
            print(f"  {cond:24s} g_cRF>1e-3: {np.sum(g > 1e-3):3d}/{g.size} (max {g.max():.3g}), "
                  f"g_surr max {gs.max():.3g} | CRF at c=1: {r[-1]:.3f}, at c=0.1: "
                  f"{r[np.argmin(abs(d['crf_contrasts'] - 0.1))]:.3f} | flank shift {shift:+.2f} deg | "
                  f"min z' {float(d[f'{rule}/zprime_min/{key}']):+.3g}")


def plot():
    d = dict(np.load(results_path()))
    report(d)
    ps.apply()
    C, ang = d['crf_contrasts'], d['probe_angles_deg']
    adaptor_deg = float(d['adaptor_deg']) if 'adaptor_deg' in d else np.degrees(ASS.ADAPTOR_THETA)
    colors = dict(ASS.CONDITION_COLOR)
    colors['adapt CRF only'] = '#E6B800'      # darker yellow so it reads on white

    fig, axes = plt.subplots(2, 3, figsize=(ps.FULL_WIDTH, 100 * ps.MM))
    fig.subplots_adjust(left=0.1, right=0.98, top=0.9, bottom=0.11, wspace=0.42, hspace=0.55)

    for j, rule in enumerate(RULES):
        ax_c, ax_t = axes[:, j]
        ax_c.set_title(RULE_LABEL[rule], fontsize=10, fontweight='bold', pad=10)

        norm = d[f'{rule}/crf/no_adaptation'].max()
        for cond in ASS.CONDITIONS:
            ax_c.plot(C, d[f'{rule}/crf/{cond.replace(" ", "_")}'] / norm, color=colors[cond], lw=1.25,
                      label=ADAPTOR_LABEL[cond])
        ax_c.set_xscale('log')
        ax_c.set_xlabel('Contrast')
        ax_c.set_ylim(bottom=0)

        flank_conds = ['no adaptation', 'adapt surround only', 'adapt CRF only']
        ctrl = curve_peak_deg(d[f'{rule}/flank/no_adaptation'], ang)
        fnorm = d[f'{rule}/flank/no_adaptation'].max()
        for cond in flank_conds:
            curve = d[f'{rule}/flank/{cond.replace(" ", "_")}']
            shift = ((curve_peak_deg(curve, ang) - ctrl + 90) % 180) - 90
            lab = None if cond == 'no adaptation' else fr'$\Delta\theta$ = {shift:+.2f}°'
            ax_t.plot(ang, curve / fnorm, color=colors[cond], lw=1.25, label=lab)
        ps.ref_line(ax_t, ctrl, axis='v')
        ax_t.annotate('', xy=(adaptor_deg, 0.80), xytext=(adaptor_deg, 0.97),
                      xycoords=('data', 'axes fraction'), textcoords=('data', 'axes fraction'),
                      arrowprops=dict(arrowstyle='-|>', color='black', lw=1.0, mutation_scale=8))
        ax_t.set_xlim(0, 180)
        ax_t.set_xticks([0, 90, 180])
        ax_t.set_xlabel('Stimulus (°)')
        ax_t.set_ylim(bottom=0)
        ax_t.legend(loc='upper right', fontsize=7, handlelength=1.0, bbox_to_anchor=(1.05, 1.0))

        if j == 0:
            ax_c.set_ylabel('Norm. response')
            ax_t.set_ylabel('Norm. response')

    # shared y ranges across columns
    for row in (0, 1):
        hi = max(ax.get_ylim()[1] for ax in axes[row])
        for ax in axes[row]:
            ax.set_ylim(0, hi)
    axes[0, 0].legend(loc='upper left', fontsize=7, handlelength=1.2)

    ps.label_panels(fig, axes.T.ravel())
    os.makedirs(os.path.dirname(fig_base()), exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(f'{fig_base()}.{ext}', dpi=ps.DPI)
    print('saved', fig_base() + '.{pdf,png}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--plot', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--fano', type=float, default=0.0,
                    help='Fano factor of the Poisson-like noise in the gain pathway (0 = none)')
    ap.add_argument('--protocol', choices=['single', 'ensemble'], default='single',
                    help="adaptation protocol: 'single' (adapt_single_stimulus.py) or 'ensemble' (adapt_ensembles.py)")
    ap.add_argument('--var-scale', type=float, default=1.0,
                    help='scale factor on the variance-normalization targets only')
    ap.add_argument('--variance-noise', action='store_true',
                    help='Poisson-like noise in the gain pathway (rho = 1: noise s.d. equal to the '
                         'unadapted signal of the adaptor-tuned neuron; the strongest setting of '
                         'noise_sweep.py) for the variance-normalization rule only')
    ap.add_argument('--out', default=None, help='figure basename (default: fig_alternative_rules + suffixes)')
    a = ap.parse_args()
    OUT_NAME = a.out
    FANO = a.fano
    if a.variance_noise:
        # rho = 1 at s_ref = unadapted response of the adaptor-tuned cRF neuron to the cRF adaptor
        _sg = StimulusGenerator(N_RF=ASS.N_RF, N_SETS=ASS.N_SETS, num_angles=ASS.N_RF,
                                tuning_width=ASS.TUNING_WIDTH)
        _dyn = build('variance', _sg)
        _z = _sg.oriented_drive(ASS.ADAPTOR_THETA, ASS.ADAPTOR_CONTRAST, 'adapt CRF only')
        _sref = float(get_response_offline(_dyn, _z, np.zeros((_z.size,) * 2), rectify=False)[:ASS.N_RF].max())
        VAR_NOISE = dict(kind='poisson', loc='gain', amp=_sref, bin_steps=to_steps(1.0, ASS.DT))
        print(f'variance-rule noise: Poisson, gain pathway, F = {_sref:.4f}, 1 ms bins')
    VAR_SCALE = a.var_scale
    PROTOCOL = a.protocol
    if a.smoke:
        simulate(smoke=True)
    else:
        if not a.plot:
            simulate()
        plot()
