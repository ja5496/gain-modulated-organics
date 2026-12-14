'''
noise_single_stimulus.py (exploratory)

Does output noise on the principal cells keep the gains from collapsing under a single, constant
adaptor? Noise: Poisson spike-count noise on what the principal cells transmit
(simulation.V1Dynamics_Surround.set_noise, Eq. noise), configured as in
response_tools.configure_noise: Fano factor F = rho^2 * s_ref, so rho is the noise
s.d. / mean per 1 ms bin of the most strongly driven cRF neuron, and optionally theta_t is raised
by the noise variance of j under the reference ensemble (response_tools.noise_theta_offset).

  kind 'rate'       noise on the firing rate y+ = floor(y)^2; j reads sqrt of the noisy rate
  kind 'sqrt_rate'  noise on floor(y) = sqrt(y+), the signal j reads directly

For every configuration (CONFIGS) and adaptor (cRF only, surround only, cRF + surround), the
adaptor of adapt_single_stimulus.py is held for TOTAL_MS from a zero state, in CHUNK_MS chunks.
Gains and rectified y are recorded every RECORD_MS and the full adaptation state is kept at
SNAPSHOT_MS (4.2 s is adapt_single_stimulus.ADAPTATION_DURATION; 0.4, 4 and 40 s are the durations
of Fig. 2; 2.1 s is the duration Fig. 1 quotes). Over the last LATE_MS the time average of
(j - mu)^2, with j as the gain pathway read it (noise included), is accumulated per frame
direction for the verification of Eq. dg's fixed point.

Adaptation phases are then probed as in adapt_single_stimulus.py (online=False): noise-free
closed-form fixed points with the gains frozen at each snapshot.

Run from ORGaNICs_Whitening/:
    python analysis/noise_single_stimulus.py           # simulate (N_WORKERS processes), save, plot
    python analysis/noise_single_stimulus.py --plot    # replot from the saved results
    python analysis/noise_single_stimulus.py --smoke   # 2 configs, cRF adaptor, 2 s (saved under smoke/)
Outputs (results/ is gitignored): results/noise_single_stimulus/{runs.npz, params.json, summary.json,
fig_*.png, fig_*.pdf}
'''

import argparse
import contextlib
import datetime
import io
import json
import os
import subprocess
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('TQDM_DISABLE', '1')

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path[:0] = [REPO_ROOT, HERE]

import numpy as np                                                      # noqa: E402
import matplotlib                                                       # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                         # noqa: E402

import adapt_single_stimulus as ASS                                     # noqa: E402
from simulation import Frame, V1Dynamics_Surround                       # noqa: E402
from stimuli import StimulusGenerator                                   # noqa: E402
from tunings import V1Tunings                                           # noqa: E402
from response_tools import (offline_gain_operator, get_response_offline,  # noqa: E402
                            curve_peak_deg, to_steps, noisy_j_history, configure_noise,
                            start_surround_delay, SURROUND_DELAY)

plt.style.use(os.path.join(REPO_ROOT, 'figures', 'paper.mplstyle'))

# ---- Protocol ----
TOTAL_MS = 40000.0
CHUNK_MS = 100.0                 # divides every snapshot time and is a whole number of noise bins
RECORD_MS = 20.0
SNAPSHOT_MS = [400.0, 2100.0, 4200.0, 40000.0]
FIG_SNAPSHOTS_MS = [4200.0, 40000.0]
LATE_MS = 10000.0                # window (at the end) for the time average of (j - mu)^2
ACTIVE_TOL = 1e-3                # a gain counts as active above this (adapt_single_stimulus.py's threshold)
SEED = 0
N_WORKERS = 3
FINE_C = np.logspace(-2, 0, 200)  # contrasts for c50 (summary only)

ADAPT_CONDS = ['adapt CRF only', 'adapt surround only', 'adapt CRF and surround']
ADAPTED_RF = {'adapt CRF only': 'cRF', 'adapt surround only': 'surround', 'adapt CRF and surround': 'cRF'}

CONFIGS = [
    dict(name='none', kind='none', rho=0.0, rescale=False),
    dict(name='sqrt_rate_rho0.25', kind='sqrt_rate', rho=0.25, rescale=True),
    dict(name='sqrt_rate_rho0.5', kind='sqrt_rate', rho=0.5, rescale=True),
    dict(name='sqrt_rate_rho1', kind='sqrt_rate', rho=1.0, rescale=True),
    dict(name='sqrt_rate_rho0.5_fixedtheta', kind='sqrt_rate', rho=0.5, rescale=False),
    dict(name='rate_rho0.5', kind='rate', rho=0.5, rescale=True),
    dict(name='rate_rho1', kind='rate', rho=1.0, rescale=True),
    dict(name='rate_rho0.5_fixedtheta', kind='rate', rho=0.5, rescale=False),
]
KIND_LABEL = {'none': 'No noise', 'rate': r'Poisson on $y^+$',
              'sqrt_rate': r'Poisson on $\lfloor y \rfloor$'}

OUT_DIR = os.path.join(REPO_ROOT, 'results', 'noise_single_stimulus')


def config_label(cfg):
    if cfg['kind'] == 'none':
        return 'No noise'
    lab = fr"{KIND_LABEL[cfg['kind']]}, $\rho$ = {cfg['rho']:g}"
    return lab + ('' if cfg['rescale'] else r', $\theta_t$ unscaled')


def build_model():
    with contextlib.redirect_stdout(io.StringIO()):
        dyn = V1Dynamics_Surround(V1Tunings(N=ASS.N_RF), Frame(csv_path=ASS.FRAME_PATH), dt=ASS.DT,
                                  N_RF=ASS.N_RF, N_SETS=ASS.N_SETS,
                                  target_covariance_path=ASS.TARGET_COV_PATH, gains_nonneg=True)
        dyn.calibrate_theta_t(C_zz_uniform=dyn.uniform_target_covariance, uniform_target=True,
                              verbose=False)
    stim_gen = StimulusGenerator(N_RF=ASS.N_RF, N_SETS=ASS.N_SETS, num_angles=ASS.N_RF,
                                 tuning_width=ASS.TUNING_WIDTH)
    return dyn, stim_gen


# ==========================================================================
# Simulation
# ==========================================================================

def calibrate_job(cfg):
    '''s_ref, Fano factor and theta_t offset of one noise configuration; on failure (e.g. the
    normalization circuit diverging under strong noise) returns dict(error=...) instead.'''
    try:
        return _calibrate_job(cfg)
    except Exception as e:
        print(f"[calibrate {cfg['name']}] FAILED: {e!r}", flush=True)
        return cfg['name'], dict(error=repr(e))


def _calibrate_job(cfg):
    dyn, stim_gen = build_model()
    noise = dict(kind=cfg['kind'], rho=cfg['rho'], seed=SEED, theta_offset_scale=1.0 if cfg['rescale'] else 0.0)
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()) as log:
        info = configure_noise(dyn, stim_gen, noise)
    msg = [l.strip() for l in log.getvalue().splitlines() if l.strip().startswith('noise:')]
    print(f"[calibrate {cfg['name']}] {msg[-1]} ({time.time() - t0:.0f} s)", flush=True)
    return cfg['name'], dict(s_ref=float(info['s_ref']), fano=float(info['fano']),
                             theta_offset=info['theta_offset'])


def adapt_job(args):
    '''Hold one adaptor for total_ms; returns recorded gains/y, snapshots, late-window stats and the
    largest u reached. On failure returns dict(cfg, cond, error) so the rest of the sweep is kept.'''
    try:
        return _adapt_job(args)
    except Exception as e:
        print(f"[adapt {args[0]['name']} | {args[1]}] FAILED: {e!r}", flush=True)
        return dict(cfg=args[0]['name'], cond=args[1], error=repr(e))


def _adapt_job(args):
    cfg, cond, calib, total_ms, snapshot_ms, late_ms = args
    dyn, stim_gen = build_model()
    noisy = cfg['kind'] != 'none'
    if noisy:
        dyn.set_noise(cfg['kind'], fano=calib['fano'], bin_ms=1.0, seed=SEED)
        dyn.theta_t = dyn.theta_t + calib['theta_offset']
    with contextlib.redirect_stdout(io.StringIO()):
        delay_line = start_surround_delay(dyn, stim_gen)   # 40 ms cRF <-> surround delay, Eq. du_delay
    dyn.noise_eta_hist.clear()
    K, N_RF, N_TOT, W = dyn.frame.K, dyn.N_RF, dyn.N_RF * dyn.N_SETS, dyn.frame.W

    n_chunk, n_total = to_steps(CHUNK_MS, dyn.dt), to_steps(total_ms, dyn.dt)
    assert n_total % n_chunk == 0 and n_chunk % dyn.noise_bin_steps == 0
    rec_every = to_steps(RECORD_MS, dyn.dt)
    assert n_chunk % rec_every == 0
    snap_steps = {to_steps(ms, dyn.dt): ms for ms in snapshot_ms}
    late_start = n_total - to_steps(late_ms, dyn.dt)

    stream = np.broadcast_to(stim_gen.oriented_drive(ASS.ADAPTOR_THETA, ASS.ADAPTOR_CONTRAST, cond)[:, None],
                             (N_TOT, n_chunk))
    rec = {k: [] for k in ('g_cRF', 'g_surround', 'y')}
    snaps, late_sum, late_n = {}, {'cRF': np.zeros(K), 'surround': np.zeros(K)}, 0
    late_g = {'cRF': [], 'surround': []}
    state, done, t0 = None, 0, time.time()
    u_max = u_max_late = 0.0     # Eq. da has no fixed point once u+ >= 1 (u >= 1)
    n_transient = to_steps(50.0, dyn.dt)
    while done < n_total:
        with contextlib.redirect_stdout(io.StringIO()):
            out = dyn.run_simulation(stream, initial_state=state, surround_msg_baseline=delay_line)
        delay_line = 'continue'   # later chunks continue the delay line of the previous one
        state = dyn.last_state.copy()
        y_hist, g_c, g_s, mu_c, mu_s = out[0], out[5], out[6], out[9], out[10]
        u = np.concatenate([out[1], out[2]])
        u_max = max(u_max, float(u.max()))
        if done + n_chunk > n_transient:
            u_max_late = max(u_max_late, float(u[:, max(0, n_transient - done):].max()))
        sel = slice(rec_every - 1, None, rec_every)
        rec['g_cRF'].append(g_c[:, sel].astype(np.float32))
        rec['g_surround'].append(g_s[:, sel].astype(np.float32))
        rec['y'].append(y_hist[:, sel].astype(np.float32))
        if done + n_chunk > late_start:
            i0 = max(0, late_start - done)
            for rf_set, rf, mu in ((0, 'cRF', mu_c), (1, 'surround', mu_s)):
                j = (noisy_j_history(dyn, y_hist, dyn.noise_eta_hist, rf_set) if noisy
                     else W.T @ y_hist[rf_set * N_RF:(rf_set + 1) * N_RF])
                late_sum[rf] += ((j[:, i0:] - mu[:, i0:]) ** 2).sum(axis=1)
            late_n += n_chunk - i0
            late_g['cRF'].append(g_c[:, i0:])
            late_g['surround'].append(g_s[:, i0:])
        dyn.noise_eta_hist.clear()
        done += n_chunk
        if done in snap_steps:
            p = dyn.unpack_state(state)
            snaps[snap_steps[done]] = {k: p[k].copy() for k in ('g_cRF', 'g_surround', 'mu_cRF', 'mu_surround')}
    res = dict(cfg=cfg['name'], cond=cond, runtime_s=time.time() - t0, u_max=u_max,
               u_max_after_50ms=u_max_late,
               t_rec_ms=(np.arange(n_total // rec_every) + 1) * RECORD_MS,
               theta_t=dyn.theta_t.copy(), snapshots=snaps,
               **{f'{k}_rec': np.concatenate(v, axis=1) for k, v in rec.items()})
    for rf in ('cRF', 'surround'):
        g_late = np.concatenate(late_g[rf], axis=1)
        res[f'late_resid2_{rf}'] = late_sum[rf] / late_n
        res[f'late_g_mean_{rf}'] = g_late.mean(axis=1)
        res[f'late_g_std_{rf}'] = g_late.std(axis=1)
        res[f'late_g_drift_{rf}'] = g_late[:, -1] - g_late[:, 0]
    print(f"[adapt {cfg['name']} | {cond}] {res['runtime_s']:.0f} s", flush=True)
    return res


def run(configs, conds, total_ms, snapshot_ms, late_ms, out_dir):
    from multiprocessing import Pool
    t0 = time.time()
    noisy_cfgs = [c for c in configs if c['kind'] != 'none']
    with Pool(N_WORKERS) as pool:
        calib = dict(pool.map(calibrate_job, noisy_cfgs, chunksize=1))
        calib['none'] = dict(s_ref=0.0, fano=0.0, theta_offset=np.zeros(build_model()[0].frame.K))
        failed = {n: {'calibration': c['error']} for n, c in calib.items() if 'error' in c}
        jobs = [(c, cond, calib[c['name']], total_ms, snapshot_ms, late_ms)
                for c in configs if c['name'] not in failed for cond in conds]
        # longest (noisy) jobs first
        results = pool.map(adapt_job, sorted(jobs, key=lambda j: j[0]['kind'] == 'none'), chunksize=1)
    print(f"all simulations: {time.time() - t0:.0f} s")
    for r in results:
        if 'error' in r:
            failed.setdefault(r['cfg'], {})[r['cond']] = r['error']
    results = [r for r in results if 'error' not in r]
    calib = {n: c for n, c in calib.items() if 'error' not in c}

    arrays = {}
    for r in results:
        key = f"{r['cfg']}/{r['cond'].replace(' ', '_')}"
        for k, v in r.items():
            if k in ('cfg', 'cond', 'runtime_s', 'u_max', 'u_max_after_50ms'):
                continue
            if k == 'snapshots':
                for ms, d in v.items():
                    for name, arr in d.items():
                        arrays[f'{key}/snap{int(ms)}/{name}'] = arr
            else:
                arrays[f'{key}/{k}'] = v
    for name, c in calib.items():
        arrays[f'{name}/theta_offset'] = c['theta_offset']
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, 'runs.npz'), **arrays)
    params = dict(
        configs=configs, conditions=conds, total_ms=total_ms, chunk_ms=CHUNK_MS, record_ms=RECORD_MS,
        snapshot_ms=snapshot_ms, late_ms=late_ms, seed=SEED, noise_bin_ms=1.0, dt=ASS.DT,
        surround_delay_ms=SURROUND_DELAY, symmetric_delay=True,
        adaptor_theta=ASS.ADAPTOR_THETA, adaptor_contrast=ASS.ADAPTOR_CONTRAST,
        frame=os.path.relpath(ASS.FRAME_PATH, REPO_ROOT), target_cov=os.path.relpath(ASS.TARGET_COV_PATH, REPO_ROOT),
        calibration={n: dict(s_ref=c['s_ref'], fano=c['fano'], theta_offset_mean=float(np.mean(c['theta_offset'])))
                     for n, c in calib.items()},
        runtime_s={f"{r['cfg']}/{r['cond']}": round(r['runtime_s'], 1) for r in results},
        u_max={f"{r['cfg']}/{r['cond']}": [r['u_max'], r['u_max_after_50ms']] for r in results},
        failed=failed,
        git_commit=subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO_ROOT, capture_output=True,
                                  text=True).stdout.strip(),
        git_dirty=bool(subprocess.run(['git', 'status', '--porcelain'], cwd=REPO_ROOT, capture_output=True,
                                      text=True).stdout.strip()),
        date=datetime.datetime.now().isoformat(timespec='seconds'))
    with open(os.path.join(out_dir, 'params.json'), 'w') as f:
        json.dump(params, f, indent=2)
    print('saved', out_dir)


# ==========================================================================
# Probes (as adapt_single_stimulus.py with online=False) and summary metrics
# ==========================================================================

def load(out_dir):
    d = np.load(os.path.join(out_dir, 'runs.npz'))
    with open(os.path.join(out_dir, 'params.json')) as f:
        params = json.load(f)
    return d, params


def snapshot_gains(d, cfg_name, cond, ms, K):
    if cond == 'no adaptation':
        return np.zeros(K), np.zeros(K)
    key = f"{cfg_name}/{cond.replace(' ', '_')}/snap{int(ms)}"
    return d[f'{key}/g_cRF'], d[f'{key}/g_surround']


def probe_curves(dyn, stim_gen, gains):
    '''gains: cond -> (g_cRF, g_surround). Returns the panels of adapt_single_stimulus.py:
    crf[cond] (N_CONTRASTS,) mean cRF rate vs contrast; flank[cond] (N_PROBES,); and the summary
    rates on FINE_C.'''
    crf_slice = slice(0, ASS.N_RF)
    P_c = np.stack([stim_gen.oriented_drive(ASS.ADAPTOR_THETA, c, 'adapt CRF and surround')
                    for c in ASS.CRF_CONTRASTS], axis=1)
    P_f = np.stack([stim_gen.oriented_drive(ASS.ADAPTOR_THETA, c, 'adapt CRF and surround') for c in FINE_C], axis=1)
    angles = np.linspace(0, np.pi, ASS.N_PROBES, endpoint=False)
    P_t = np.stack([stim_gen.oriented_drive(a, ASS.PROBE_CONTRAST, 'adapt CRF and surround') for a in angles], axis=1)
    flank_idx = (stim_gen.num_angles // 2 - 1) % ASS.N_RF
    out = dict(crf={}, flank={}, fine={})
    for cond, (g_c, g_s) in gains.items():
        M = offline_gain_operator(dyn, g_c, g_s)
        out['crf'][cond] = get_response_offline(dyn, P_c, M)[crf_slice].mean(axis=0)
        out['fine'][cond] = get_response_offline(dyn, P_f, M)[crf_slice].mean(axis=0)
        out['flank'][cond] = get_response_offline(dyn, P_t, M)[crf_slice][flank_idx]
    return out


def c50(curve, half):
    i = int(np.argmax(curve >= half))
    if curve[i] < half:
        return np.nan
    if i == 0:
        return FINE_C[0]
    x0, x1 = np.log(FINE_C[i - 1]), np.log(FINE_C[i])
    return float(np.exp(x0 + (half - curve[i - 1]) / (curve[i] - curve[i - 1]) * (x1 - x0)))


def summary_metrics(curves):
    ang = np.degrees(np.linspace(0, np.pi, ASS.N_PROBES, endpoint=False))
    ctrl = curve_peak_deg(curves['flank']['no adaptation'], ang)
    shift = lambda c: float(((curve_peak_deg(curves['flank'][c], ang) - ctrl + 90) % 180) - 90)
    ref = curves['fine']['no adaptation']
    return dict(
        response_gain_cRF=float(curves['fine']['adapt CRF only'][-1] / ref[-1]),
        facilitation_surround=float(curves['fine']['adapt surround only'][-1] / ref[-1]),
        rate_c1_both=float(curves['fine']['adapt CRF and surround'][-1] / ref[-1]),
        c50_ratio_both=c50(curves['fine']['adapt CRF and surround'], ref[-1] / 2) / c50(ref, ref[-1] / 2),
        shift_cRF_deg=shift('adapt CRF only'), shift_surround_deg=shift('adapt surround only'))


def gain_checks(d, cfg_name, cond, late_ms):
    '''Verification of Eq. dg over the late window, for the adapted RF: active gains should hold
    <(j - mu)^2> = theta_t (no drift); pinned gains (g = 0) should have <(j - mu)^2> <= theta_t.'''
    key = f"{cfg_name}/{cond.replace(' ', '_')}"
    rf = ADAPTED_RF[cond]
    theta = d[f'{key}/theta_t']
    g_end = d[f'{key}/g_{rf}_rec'][:, -1].astype(float)
    resid2 = d[f'{key}/late_resid2_{rf}']
    active = g_end > ACTIVE_TOL
    ratio = resid2 / theta
    drift = d[f'{key}/late_g_drift_{rf}']
    g_std = d[f'{key}/late_g_std_{rf}']
    out = dict(n_active_end=int(active.sum()), K=int(theta.size),
               g_mean_end=float(g_end.mean()), g_max_end=float(g_end.max()),
               n_active_4200=int((d[f'{key}/snap4200/g_{rf}'] > ACTIVE_TOL).sum()) if f'{key}/snap4200/g_{rf}' in d else None)
    if active.any():
        out.update(active_ratio_median=float(np.median(ratio[active])),
                   active_ratio_q05_q95=[float(np.quantile(ratio[active], q)) for q in (0.05, 0.95)],
                   # drift over the late window, relative to the gain's own size
                   active_rel_drift_median=float(np.median(np.abs(drift[active]) / g_end[active])),
                   active_rel_std_median=float(np.median(g_std[active] / g_end[active])))
    if (~active).any():
        out.update(pinned_frac_resid2_below_theta=float(np.mean(ratio[~active] <= 1.0)),
                   pinned_ratio_median=float(np.median(ratio[~active])))
    return out


# ==========================================================================
# Figures
# ==========================================================================

MM = 1 / 25.4
COND_SHORT = {'adapt CRF only': 'cRF adaptor', 'adapt surround only': 'Surround adaptor',
              'adapt CRF and surround': 'cRF + surround adaptor'}


def family_configs(params, kind):
    return [c for c in params['configs'] if c['kind'] in ('none', kind)]


def fig_gains(d, params, kind, out_dir):
    cfgs = family_configs(params, kind)
    conds = params['conditions']
    fig, axes = plt.subplots(len(cfgs), len(conds), figsize=(183 * MM, 30 * MM * len(cfgs) + 12 * MM),
                             sharex=True, squeeze=False, layout='constrained')
    for i, cfg in enumerate(cfgs):
        ymax = 0
        for j, cond in enumerate(conds):
            ax = axes[i, j]
            key = f"{cfg['name']}/{cond.replace(' ', '_')}"
            rf = ADAPTED_RF[cond]
            t = d[f'{key}/t_rec_ms'] / 1000
            g = d[f'{key}/g_{rf}_rec']
            ax.plot(t, g.T, color='#0072B2', lw=0.3, alpha=0.25)
            ax.plot(t, g.mean(axis=0), color='black', lw=1.0)
            for ms in params['snapshot_ms']:
                ax.axvline(ms / 1000, color='#7F7F7F', lw=0.4, ls=':', zorder=0)
            n4 = int((g[:, np.argmin(np.abs(t - 4.2))] > ACTIVE_TOL).sum())
            ne = int((g[:, -1] > ACTIVE_TOL).sum())
            ax.text(0.98, 0.95, f'Active: {n4} at 4.2 s, {ne} at {t[-1]:g} s',
                    transform=ax.transAxes, ha='right', va='top', fontsize=5.5)
            ymax = max(ymax, float(g.max()))
            if i == 0:
                ax.set_title(f"{COND_SHORT[cond]} (g$_{{\\mathrm{{{rf}}}}}$)")
            if i == len(cfgs) - 1:
                ax.set_xlabel('Adaptation time (s)')
            if j == 0:
                ax.set_ylabel(config_label(cfg) + '\nGain', fontsize=6)
        for ax in axes[i]:
            ax.set_ylim(0, 1.08 * ymax if ymax > 0 else 1)
    fig.suptitle(f'Gains vs. time ({KIND_LABEL[kind]}); thin: all {g.shape[0]} gains, '
                 'black: mean, dotted: snapshot times', fontsize=7)
    return save(fig, out_dir, f'fig_gains_{kind}')


def fig_single_stimulus(d, params, kind, out_dir, dyn, stim_gen, curves_cache):
    '''adapt_single_stimulus.py's figure (CRF and flank tuning) per config, at FIG_SNAPSHOTS_MS.'''
    cfgs = family_configs(params, kind)
    snaps = [ms for ms in FIG_SNAPSHOTS_MS if ms in params['snapshot_ms']]
    fig, axes = plt.subplots(len(cfgs), 2 * len(snaps), figsize=(183 * MM, 30 * MM * len(cfgs) + 12 * MM),
                             squeeze=False, layout='constrained')
    ang = np.degrees(np.linspace(0, np.pi, ASS.N_PROBES, endpoint=False))
    adaptor_deg = np.degrees(ASS.ADAPTOR_THETA)
    for i, cfg in enumerate(cfgs):
        for s, ms in enumerate(snaps):
            cur = curves_cache[(cfg['name'], ms)]
            ax_c, ax_f = axes[i, 2 * s], axes[i, 2 * s + 1]
            norm = cur['crf']['no adaptation'].max()
            for cond in ASS.CONDITIONS:
                if cond == 'no adaptation' or cond in params['conditions']:
                    ax_c.plot(ASS.CRF_CONTRASTS, cur['crf'][cond] / norm, color=ASS.CONDITION_COLOR[cond],
                              lw=1.2, label=ASS.CONDITION_LABEL[cond])
            ax_c.set_xscale('log')
            ax_c.set_ylim(bottom=0)
            ctrl = curve_peak_deg(cur['flank']['no adaptation'], ang)
            fnorm = cur['flank']['no adaptation'].max()
            txt = []
            for cond in ['no adaptation', 'adapt surround only', 'adapt CRF only']:
                if cond != 'no adaptation' and cond not in params['conditions']:
                    continue
                ax_f.plot(ang, cur['flank'][cond] / fnorm, color=ASS.CONDITION_COLOR[cond], lw=1.2)
                if cond != 'no adaptation':
                    sh = ((curve_peak_deg(cur['flank'][cond], ang) - ctrl + 90) % 180) - 90
                    txt.append((cond, f'{sh:+.2f}°'))
            for k, (cond, t) in enumerate(txt):
                ax_f.text(0.98, 0.95 - 0.13 * k, fr'$\Delta\theta$ = {t}', transform=ax_f.transAxes,
                          ha='right', va='top', fontsize=5.5,
                          color='#B8860B' if cond == 'adapt CRF only' else ASS.CONDITION_COLOR[cond])
            ax_f.axvline(ctrl, color='grey', ls='--', lw=0.5, zorder=0)
            ax_f.annotate('', xy=(adaptor_deg, 0.80), xytext=(adaptor_deg, 0.97),
                          xycoords=('data', 'axes fraction'), textcoords=('data', 'axes fraction'),
                          arrowprops=dict(arrowstyle='-|>', color='black', lw=0.8, mutation_scale=6))
            ax_f.set_xlim(0, 180)
            ax_f.set_xticks([0, 90, 180])
            ax_f.set_ylim(bottom=0)
            if i == 0:
                ax_c.set_title(f'Contrast response, {ms / 1000:g} s')
                ax_f.set_title(f'Flank tuning, {ms / 1000:g} s')
            if i == len(cfgs) - 1:
                ax_c.set_xlabel('Contrast')
                ax_f.set_xlabel('Stimulus orientation (deg)')
            if s == 0:
                ax_c.set_ylabel(config_label(cfg) + '\nNorm. response', fontsize=6)
    axes[0, 0].legend(fontsize=5, frameon=False, loc='upper left')
    return save(fig, out_dir, f'fig_single_stimulus_{kind}')


def fig_active(d, params, out_dir):
    conds = params['conditions']
    fig, axes = plt.subplots(2, len(conds), figsize=(183 * MM, 85 * MM), sharex=True, squeeze=False,
                             layout='constrained')
    colors = {'none': '#000000', 'sqrt_rate_rho0.25': '#56B4E9', 'sqrt_rate_rho0.5': '#0072B2',
              'sqrt_rate_rho1': '#003B5C', 'sqrt_rate_rho0.5_fixedtheta': '#0072B2',
              'rate_rho0.5': '#D55E00', 'rate_rho1': '#7A2E00', 'rate_rho0.5_fixedtheta': '#D55E00'}
    for j, cond in enumerate(conds):
        rf = ADAPTED_RF[cond]
        for cfg in params['configs']:
            key = f"{cfg['name']}/{cond.replace(' ', '_')}"
            t = d[f'{key}/t_rec_ms'] / 1000
            g = d[f'{key}/g_{rf}_rec']
            ls = '--' if not cfg['rescale'] and cfg['kind'] != 'none' else '-'
            kw = dict(color=colors.get(cfg['name'], 'grey'), ls=ls, lw=1.0, label=config_label(cfg))
            axes[0, j].plot(t, (g > ACTIVE_TOL).sum(axis=0), **kw)
            axes[1, j].plot(t, g.mean(axis=0), **kw)
        axes[0, j].set_title(f"{COND_SHORT[cond]} (g$_{{\\mathrm{{{rf}}}}}$)")
        axes[1, j].set_xlabel('Adaptation time (s)')
        axes[1, j].set_yscale('symlog', linthresh=1e-3)
        for a in axes[:, j]:
            a.axvline(4.2, color='#7F7F7F', lw=0.4, ls=':', zorder=0)
    axes[0, 0].set_ylabel(f'Active gains (> {ACTIVE_TOL:g}, of {g.shape[0]})')
    axes[1, 0].set_ylabel('Mean gain')
    axes[0, -1].legend(fontsize=5, frameon=False, loc='center right')
    return save(fig, out_dir, 'fig_active_gains')


def save(fig, out_dir, name):
    paths = [os.path.join(out_dir, f'{name}.{ext}') for ext in ('pdf', 'png')]
    for p in paths:
        fig.savefig(p, dpi=250)
    plt.close(fig)
    return paths


def analyze_and_plot(out_dir):
    d, params = load(out_dir)
    failed = params.get('failed', {})
    for name, why in failed.items():
        print(f"FAILED (excluded from figures and summary): {name}: {why}")
    params = dict(params, configs=[c for c in params['configs'] if c['name'] not in failed])
    dyn, stim_gen = build_model()
    curves_cache, summary = {}, {}
    for cfg in params['configs']:
        for ms in params['snapshot_ms']:
            gains = {'no adaptation': snapshot_gains(d, cfg['name'], 'no adaptation', ms, dyn.frame.K)}
            for cond in params['conditions']:
                gains[cond] = snapshot_gains(d, cfg['name'], cond, ms, dyn.frame.K)
            for cond in ['adapt CRF only', 'adapt surround only', 'adapt CRF and surround']:
                gains.setdefault(cond, gains['no adaptation'])
            curves_cache[(cfg['name'], ms)] = probe_curves(dyn, stim_gen, gains)
            summary.setdefault(cfg['name'], {})[f'{ms / 1000:g} s'] = summary_metrics(curves_cache[(cfg['name'], ms)])
        summary[cfg['name']]['gain_checks'] = {cond: gain_checks(d, cfg['name'], cond, params['late_ms'])
                                               for cond in params['conditions']}
        summary[cfg['name']]['fano'] = params['calibration'].get(cfg['name'], {}).get('fano', 0.0)
        summary[cfg['name']]['u_max_all_after_50ms'] = {cond: params['u_max'][f"{cfg['name']}/{cond}"]
                                                        for cond in params['conditions']}
        summary[cfg['name']]['theta_offset_mean'] = float(np.mean(d[f"{cfg['name']}/theta_offset"]))
    summary['theta_t_mean_noise_free'] = float(np.mean(d[f"none/{params['conditions'][0].replace(' ', '_')}/theta_t"]))
    with open(os.path.join(out_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    paths = []
    kinds = sorted({c['kind'] for c in params['configs']} - {'none'})
    for kind in kinds:
        paths += fig_gains(d, params, kind, out_dir)
        paths += fig_single_stimulus(d, params, kind, out_dir, dyn, stim_gen, curves_cache)
    paths += fig_active(d, params, out_dir)
    print('figures:', *[p for p in paths if p.endswith('.png')], sep='\n  ')
    print_summary(summary, params)


def print_summary(summary, params):
    print(f"\ntheta_t (noise-free) mean = {summary['theta_t_mean_noise_free']:.4g}")
    for cfg in params['configs']:
        s = summary[cfg['name']]
        print(f"\n== {cfg['name']}: F = {s['fano']:.4g}, theta_t offset mean = {s['theta_offset_mean']:.4g}")
        for cond, (u_all, u_late) in s['u_max_all_after_50ms'].items():
            if u_all >= 1:
                print(f"  WARNING {cond}: u reached {u_all:.3g} (after 50 ms: {u_late:.3g}); "
                      f"u+ >= 1 means Eq. da had no fixed point")
        for cond, gc in s['gain_checks'].items():
            line = f"  {cond:24s} active {gc['n_active_4200']}/{gc['K']} at 4.2 s -> {gc['n_active_end']} at end; " \
                   f"mean g {gc['g_mean_end']:.4g}, max {gc['g_max_end']:.4g}"
            if 'active_ratio_median' in gc:
                line += (f"; active <(j-mu)^2>/theta median {gc['active_ratio_median']:.3f} "
                         f"[5-95%: {gc['active_ratio_q05_q95'][0]:.3f}, {gc['active_ratio_q05_q95'][1]:.3f}], "
                         f"rel. drift {gc['active_rel_drift_median']:.3f}, rel. sd {gc['active_rel_std_median']:.3f}")
            if 'pinned_frac_resid2_below_theta' in gc:
                line += f"; pinned with <(j-mu)^2> <= theta: {gc['pinned_frac_resid2_below_theta']:.2f}"
            print(line)
        for snap in [f'{ms / 1000:g} s' for ms in params['snapshot_ms']]:
            m = s[snap]
            print(f"  {snap:>5}: cRF resp. gain {m['response_gain_cRF']:.3f}, surround facil. {m['facilitation_surround']:.3f}, "
                  f"both: rate@c=1 {m['rate_c1_both']:.3f}, c50 ratio {m['c50_ratio_both']:.3f}; "
                  f"shift cRF {m['shift_cRF_deg']:+.2f} deg, surround {m['shift_surround_deg']:+.2f} deg")


# ==========================================================================
# Steady-state check (--steady): skip the mu transient and ask only whether the gains' noisy
# steady state under the cRF adaptor is nonzero.
# ==========================================================================

STEADY_SETTLE_MS = 200.0    # gains frozen at 0, tau_mu shortened so mu settles onto <j>
STEADY_TAU_MU_SETTLE = 20.0
STEADY_RUN_MS = 5000.0
STEADY_CONFIGS = ['none', 'sqrt_rate_rho0.5', 'sqrt_rate_rho0.5_fixedtheta', 'rate_rho0.5',
                  'rate_rho0.5_fixedtheta']


def steady_job(cfg):
    '''cRF adaptor from the unadapted state with mu already at <j> (g = 0); then STEADY_RUN_MS of
    the full dynamics. Returns the cRF gain trajectory and late-window Eq. dg statistics.'''
    dyn, stim_gen = build_model()
    noisy = cfg['kind'] != 'none'
    if noisy:
        with contextlib.redirect_stdout(io.StringIO()):
            info = configure_noise(dyn, stim_gen, dict(kind=cfg['kind'], rho=cfg['rho'], seed=SEED,
                                                       theta_offset_scale=1.0 if cfg['rescale'] else 0.0))
    K, N_RF, W = dyn.frame.K, dyn.N_RF, dyn.frame.W
    z = stim_gen.oriented_drive(ASS.ADAPTOR_THETA, ASS.ADAPTOR_CONTRAST, 'adapt CRF only')
    n_chunk = to_steps(CHUNK_MS, dyn.dt)
    stream = np.broadcast_to(z[:, None], (z.size, n_chunk))
    with contextlib.redirect_stdout(io.StringIO()):
        delay_line = start_surround_delay(dyn, stim_gen)   # 40 ms cRF <-> surround delay, Eq. du_delay
    dyn.noise_eta_hist.clear()
    tau_g, tau_mu = dyn.tau_g, dyn.tau_mu
    dyn.tau_g, dyn.tau_mu = np.inf, STEADY_TAU_MU_SETTLE
    state = None
    for _ in range(to_steps(STEADY_SETTLE_MS, dyn.dt) // n_chunk):
        with contextlib.redirect_stdout(io.StringIO()):
            dyn.run_simulation(stream, initial_state=state, surround_msg_baseline=delay_line)
        delay_line = 'continue'
        state = dyn.last_state.copy()
        dyn.noise_eta_hist.clear()
    dyn.tau_g, dyn.tau_mu = tau_g, tau_mu
    n_run = to_steps(STEADY_RUN_MS, dyn.dt)
    late_start = n_run - to_steps(2000.0, dyn.dt)
    g_rec, y_rec, resid, n_late, done = [], [], np.zeros(K), 0, 0
    rec_every = to_steps(RECORD_MS, dyn.dt)
    while done < n_run:
        with contextlib.redirect_stdout(io.StringIO()):
            out = dyn.run_simulation(stream, initial_state=state, surround_msg_baseline='continue')
        state = dyn.last_state.copy()
        g_rec.append(out[5][:, rec_every - 1::rec_every])
        y_rec.append(out[0][:N_RF, rec_every - 1::rec_every])
        if done >= late_start:
            j = noisy_j_history(dyn, out[0], dyn.noise_eta_hist, 0) if noisy else W.T @ out[0][:N_RF]
            resid += ((j - out[9]) ** 2).sum(axis=1)
            n_late += n_chunk
        dyn.noise_eta_hist.clear()
        done += n_chunk
    return dict(cfg=cfg['name'], g=np.concatenate(g_rec, axis=1), y=np.concatenate(y_rec, axis=1),
                theta=dyn.theta_t.copy(), resid2=resid / n_late,
                fano=info['fano'] if noisy else 0.0)


def steady_state_check(out_dir):
    from multiprocessing import Pool
    cfgs = [c for c in CONFIGS if c['name'] in STEADY_CONFIGS]
    t0 = time.time()
    with Pool(N_WORKERS) as pool:
        res = pool.map(steady_job, cfgs, chunksize=1)
    print(f'steady-state check: {time.time() - t0:.0f} s')
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, 'steady.npz'),
                        **{f"{r['cfg']}/{k}": v for r in res for k, v in r.items() if k != 'cfg'})
    with open(os.path.join(out_dir, 'steady_params.json'), 'w') as f:
        json.dump(dict(configs=cfgs, settle_ms=STEADY_SETTLE_MS, tau_mu_settle=STEADY_TAU_MU_SETTLE,
                       run_ms=STEADY_RUN_MS, late_ms=2000.0, seed=SEED, adaptor='adapt CRF only',
                       adaptor_contrast=ASS.ADAPTOR_CONTRAST, noise_bin_ms=1.0,
                       surround_delay_ms=SURROUND_DELAY, symmetric_delay=True,
                       git_commit=subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO_ROOT,
                                                 capture_output=True, text=True).stdout.strip(),
                       date=datetime.datetime.now().isoformat(timespec='seconds')), f, indent=2)
    dyn, stim_gen = build_model()
    P = np.stack([stim_gen.oriented_drive(ASS.ADAPTOR_THETA, c, 'adapt CRF and surround') for c in (1.0,)], 1)
    r0 = get_response_offline(dyn, P, offline_gain_operator(dyn, np.zeros(182), np.zeros(182)))[:ASS.N_RF].mean()
    fig, axes = plt.subplots(1, len(res), figsize=(183 * MM, 45 * MM), sharex=True, layout='constrained')
    t = (np.arange(res[0]['g'].shape[1]) + 1) * RECORD_MS / 1000
    for ax, r in zip(axes, res):
        cfg = next(c for c in cfgs if c['name'] == r['cfg'])
        active = r['g'][:, -1] > ACTIVE_TOL
        ratio = r['resid2'] / r['theta']
        r1 = get_response_offline(dyn, P, offline_gain_operator(dyn, r['g'][:, -1], np.zeros(182)))[:ASS.N_RF].mean()
        ax.plot(t, r['g'].T, color='#0072B2', lw=0.3, alpha=0.3)
        ax.plot(t, r['g'].mean(axis=0), color='black', lw=1.0)
        ax.set_title(config_label(cfg), fontsize=6)
        ax.set_xlabel('Time after mu settled (s)')
        ax.text(0.97, 0.97, f'Active {active.sum()}/{active.size}\nMean g {r["g"][:, -1].mean():.3g}\n'
                f'cRF rate at c = 1: {r1 / r0:.2f}', transform=ax.transAxes, ha='right', va='top', fontsize=5.5)
        line = (f"{r['cfg']:28s} F = {r['fano']:.4g}: active {active.sum()}/{active.size} at {t[-1]:g} s, "
                f"mean g {r['g'][:, -1].mean():.4g}, max {r['g'][:, -1].max():.4g}, "
                f"cRF rate at c=1 (cRF gains only) {r1 / r0:.3f} of unadapted")
        if active.any():
            line += (f"; active <(j-mu)^2>/theta (last 2 s) median {np.median(ratio[active]):.3f} "
                     f"[{np.quantile(ratio[active], 0.05):.3f}, {np.quantile(ratio[active], 0.95):.3f}]")
        if (~active).any():
            line += f"; pinned with <(j-mu)^2> <= theta: {np.mean(ratio[~active] <= 1):.2f}"
        print(line)
    axes[0].set_ylabel('Gain (cRF adaptor)')
    print('figure:', *save(fig, out_dir, 'fig_steady_state_check')[1:])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--plot', action='store_true', help='replot from saved results')
    ap.add_argument('--smoke', action='store_true', help='2 configs, cRF adaptor, 2 s; saved under smoke/')
    ap.add_argument('--steady', action='store_true', help='steady-state check from settled mu (~1 min)')
    a = ap.parse_args()
    if a.steady:
        steady_state_check(OUT_DIR)
    elif a.smoke:
        out = os.path.join(OUT_DIR, 'smoke')
        if not a.plot:
            run([CONFIGS[0], CONFIGS[2]], ['adapt CRF only'], 2000.0, [400.0, 2000.0], 1000.0, out)
        FIG_SNAPSHOTS_MS[:] = [400.0, 2000.0]
        analyze_and_plot(out)
    else:
        if not a.plot:
            run(CONFIGS, ADAPT_CONDS, TOTAL_MS, SNAPSHOT_MS, LATE_MS, OUT_DIR)
        analyze_and_plot(OUT_DIR)
