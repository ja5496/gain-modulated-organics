# Methods notes

Notes for the Methods section, one section per analysis. Claims about prior work are marked
[CITATION NEEDED].

## Settling time of the normalization circuit

Script: `analysis/normalization_settling.py`. Figures: `figures/fig_norm_timecourse.py`,
`figures/fig_norm_discrepancy.py`, `figures/fig_norm_tau_sweep.py`. Outputs:
`results/normalization_settling/` (`normalization_settling.npz`, `params.json` with git commit,
seed and date).

### Equations

The normalization subsystem of the cRF + surround model (`V1Dynamics_Surround`) was isolated by
holding all interneuron gains at zero ($\boldsymbol{g} = 0$, $\tau_g \to \infty$), which removes the
gain-feedback term of Eq. dy. The remaining dynamics are single-layer ORGaNICs:

$$
\tau_y\frac{d\boldsymbol{y}}{dt} = -\boldsymbol{y} + \beta\,\boldsymbol{z} + \left(\frac{1}{1+\boldsymbol{a}^+}\right)\boldsymbol{W}_{yy}\sqrt{\boldsymbol{y}^+}
$$
$$
\tau_u \frac{d\boldsymbol{u}}{dt} = -\boldsymbol{u} + \left(\frac{\sigma}{2}\right)^2 + \boldsymbol{N}\left(\boldsymbol{y}^+ \odot (\boldsymbol{u}^+)^{2}\right)
$$
$$
\tau_a \frac{d\boldsymbol{a}}{dt} = -\boldsymbol{a} + \boldsymbol{u}^+ + \boldsymbol{a}\odot \boldsymbol{u}^+
$$

with $\boldsymbol{y}^+ = \lfloor\boldsymbol{y}\rfloor^2$, $\boldsymbol{u}^+ = \lfloor\boldsymbol{u}\rfloor^{1/2}$,
$\boldsymbol{a}^+ = \lfloor\boldsymbol{a}\rfloor$, $\boldsymbol{W}_{yy} = \boldsymbol{I}$ and
$\boldsymbol{N}$ the all-ones matrix over all $N_\text{tot} = 78$ neurons (one cRF and five surround
sets of 13). For nonnegative drive the fixed point is exact:

$$
u^* = \frac{\sigma^2 + \sum_j z_j^2}{4}, \qquad a^* = \frac{\sqrt{u^*}}{1-\sqrt{u^*}}, \qquad
\boldsymbol{y}^{*2} = \frac{\boldsymbol{z}^2}{\sigma^2 + \boldsymbol{N}\boldsymbol{z}^2}
$$

(Eq. y_steady with $\boldsymbol{z}' = \boldsymbol{z}$).

### Stimulus and protocol

A full-field oriented grating (orientation $\pi/2$, contrast 1, Gaussian orientation profile of
width 0.75 rad over each set's 13 preferred orientations, the same in all six sets, divided by the
fixed input bound so that $\sum_j z_j^2 = 0.999$) was switched on at $t = 0$. The network started
from the blank-stimulus steady state ($\boldsymbol{y} = 0$, $u = \sigma^2/4$,
$a = \sqrt{u}/(1-\sqrt{u})$), held for 5 ms before onset.

Settling time of population $x \in \{y, u, a\}$: the first time after which
$\max_i |x_i(t) - x_i^*| / \max_i |x_i^*| \le 0.01$ for the rest of the window, provided the band
is held for at least 20 ms before the window ends (otherwise "not settled"). For the firing
rates (Fig. 2) the discrepancy is
$\|\lfloor\boldsymbol{y}(t)\rfloor^2 - \boldsymbol{y}^{*2}\|_2 / \|\boldsymbol{y}^{*2}\|_2$.

### Parameters

| Symbol | Value | Note |
|---|---|---|
| $\beta$ | 0.5 | |
| $\sigma$ | 0.15 | |
| $\tau_y$ | 0.4 ms | fixed throughout |
| $\tau_u$ | 30 ms (original); 5.3 ms (tuned); sweep 0.47–60 ms | half-octave grid, 15 values |
| $\tau_a$ | 0.2 ms (original and tuned); sweep 0.05–3.2 ms | half-octave grid, 13 values |
| $\tau_g$ | $\infty$ | adaptation off |
| $N_\text{RF}$, $N_\text{sets}$ | 13, 6 | frame `N13_mercedes_K182_Frame.csv` (unused, $g=0$) |

The time constants in `V1Dynamics_Surround` ($\tau_y = 0.4$, $\tau_u = 30$, $\tau_a = 0.2$ ms) differ
from those in `docs/equations.md` (0.2, 15, 0.1 ms); this analysis uses the code values.

### Integration

Fixed-step classical RK4 (`V1Dynamics_Surround.run_simulation`), stimulus held constant within
each step, $\Delta t = \min(0.1, \min(\tau_y, \tau_u, \tau_a)/4)$ ms (0.05 ms for the original and
tuned parameters; 0.0125 ms at the stiffest grid corner). Windows: 300 ms after onset for the two
time courses, 60 ms for each sweep point.

### Verification

- Fixed-point residual of the right-hand side at the analytic fixed point: $1.1\times10^{-15}$.
- Linear stability: finite-difference Jacobian of the reduced $(\boldsymbol{y}, \boldsymbol{u}, \boldsymbol{a})$
  system at the fixed point. For the original and tuned parameters all eigenvalues have negative
  real part. Four sweep points ($\tau_u = 0.47$ ms, $\tau_a \ge 1.13$ ms) are unstable.
- Settling mode: the full Jacobian's slowest eigenvalue, exactly $-1/\tau_u$, belongs to the
  $u_i - u_j$ difference modes, which a spatially uniform onset does not excite. The settling time
  is set instead by the slowest eigenvalue on the invariant subspace with uniform $u$ and $a$:
  $-0.0347\ \text{ms}^{-1}$ (original; $\ln 100 / 0.0347 = 133$ ms vs. 129.6 ms observed) and
  $-0.266\ \text{ms}^{-1}$ (tuned; 17.3 ms vs. 20.5 ms). In 46 of the 64 feasible sweep points this
  mode is a complex pair (damped ringing); at the tuned point it is real.
- Perturbation: ±5 % random perturbations of $y$, $u$, $a$ at the fixed point decay to a relative
  error of $3\times10^{-6}$ within $10\max(\tau)$.
- Time-step convergence: settling times change by < 0.04 ms (below one step) when $\Delta t$ is
  divided by 4 (original, tuned and stiffest grid corner). An independent check against an
  implicit Radau integrator (rtol $10^{-10}$) agreed to within one $\Delta t$.
- Independent re-implementation (78 neurons, per-neuron $u$ and $a$, no $v$/$\mu$ in the state)
  matched the model run to $3\times10^{-17}$, and the feasible set was unchanged when re-scored
  with a 400 ms window.
- Gains stayed exactly zero in every run (asserted).
- Gain-adaptation and target-feasibility checks: not applicable (adaptation off).

### Results

- Original time constants: settling times 110.7 ms (y), 129.0 ms (u), 129.6 ms (a); firing rates
  within 1 % of the normalized state after 130.5 ms.
- 64 of 195 grid points settle within 30 ms with a stable fixed point. The robust region is
  $\tau_a \le 0.2$ ms with $\tau_u \le 7.5$ ms, narrowing for slower $a$ ($\tau_a = 0.28$:
  $\tau_u \in [0.94, 7.5]$; 0.4: $[1.33, 10.6]$; 0.57: $[1.88, 10.6]$ ms); no point with
  $\tau_a \ge 0.8$ ms qualifies.
- Tuned parameters ($\tau_u = 5.3$ ms, $\tau_a = 0.2$ ms): 18.6 ms (y), 20.0 ms (u), 20.5 ms (a);
  rates within 1 % after 21.3 ms. At contrasts 0.125, 0.25 and 0.5 the slowest population settles
  in 26.2, 27.8 and 22.4 ms.
- Settling is not monotonic in $(\tau_u, \tau_a)$: isolated points (for example $\tau_u = 30$,
  $\tau_a = 2.26$ ms, 31 ms; $\tau_u = 7.5$, $\tau_a = 0.2$ ms, 11.5 ms vs. about 20 ms for its
  neighbours) settle quickly because the onset excites the slowest symmetric mode with a small
  amplitude or at a favourable phase. These pockets are specific to the stimulus, so the tuned
  point was required to have all eight grid neighbours feasible.

## Model revision: gain feedback through v, variance statistic on c (V1Dynamics_Surround)

Code: `simulation.py` (`V1Dynamics_Surround._derivatives`), mirrored in
`analysis/response_tools.py` (`frozen_derivatives`). Tests: `tests/test_simulation_surround.py`.

### Equations implemented

$$
\begin{aligned}
\tau_y \frac{d\boldsymbol{y}}{dt} &= -\boldsymbol{y} + \beta\,\boldsymbol{z} + \left(\frac{1}{1+\boldsymbol{a}^+}\right)\boldsymbol{W}_{yy}\sqrt{\boldsymbol{y}^+} - \boldsymbol{u}^+ \odot \boldsymbol{W}_{yv}\boldsymbol{v}\\
\tau_u \frac{d\boldsymbol{u}}{dt} &= -\boldsymbol{u} + \left(\frac{\sigma}{2}\right)^2 + \boldsymbol{N}\left(\boldsymbol{y}^+ \odot (\boldsymbol{u}^+)^2\right)\\
\tau_a \frac{d\boldsymbol{a}}{dt} &= -\boldsymbol{a} + \boldsymbol{u}^+ + \boldsymbol{a}\odot\boldsymbol{u}^+\\
\tau_v \frac{d\boldsymbol{v}}{dt} &= -\boldsymbol{v} + \boldsymbol{g}\odot\boldsymbol{c}, \qquad \boldsymbol{c} = \boldsymbol{W}_{yv}^\top\sqrt{\boldsymbol{y}^+}\\
\tau_g \frac{d\boldsymbol{g}}{dt} &= (\boldsymbol{c}-\boldsymbol{\mu})^2 - \boldsymbol{\theta}_t\\
\tau_\mu \frac{d\boldsymbol{\mu}}{dt} &= -\boldsymbol{\mu} + \boldsymbol{c}
\end{aligned}
$$

$\boldsymbol{v}$, $\boldsymbol{g}$, $\boldsymbol{\mu}$, $\boldsymbol{c} \in \mathbb{R}^K$ are local to each receptive field
(one cRF copy and one copy shared by the identical surround sets); $\boldsymbol{\mu}$ is now
$K$-dimensional. Gains are clamped, $\boldsymbol{g} \leftarrow \max(\boldsymbol{g}, 0)$, after every step
(`gains_nonneg=True`, as in all analysis scripts).

Previous form (commit d63ab08): $\tau_v \dot{\boldsymbol{v}} = -\boldsymbol{v} + \boldsymbol{W}_{yv}^\top\boldsymbol{y}$,
feedback $\boldsymbol{u}^+ \odot \boldsymbol{W}_{yv}(\boldsymbol{g}\odot\boldsymbol{v})$,
$\tau_g \dot{\boldsymbol{g}} = (\boldsymbol{v} - \boldsymbol{W}_{yv}^\top\boldsymbol{\mu})^2 - \boldsymbol{\theta}_t$,
$\tau_\mu\dot{\boldsymbol{\mu}} = -\boldsymbol{\mu} + \boldsymbol{y}$ ($\boldsymbol{\mu}\in\mathbb{R}^{N}$).
Before d63ab08 the feedback was gated by $\boldsymbol{a}^+/(1+\boldsymbol{a}^+)$ instead of $\boldsymbol{u}^+$; the
two agree at the fixed point because Eq. da gives $a/(1+a) = \sqrt{u}$ there.

### Parameters

$\beta = 0.5$, $\sigma = 0.15$; $\tau_y = 0.4$, $\tau_u = 5$, $\tau_a = 0.2$, $\tau_v = 30$, $\tau_g = 500$,
$\tau_\mu = 2000$ ms (code values; `docs/equations.md` lists different ones). $N_\text{RF} = 13$,
$N_\text{sets} = 6$, frame `N13_mercedes_K182_Frame.csv` ($K = 182$). $\boldsymbol{\theta}_t =
\operatorname{diag}(\boldsymbol{W}_{yv}^\top \boldsymbol{C}\boldsymbol{W}_{yv})$ with $\boldsymbol{C}$ = 0.15 × the uniform
low-contrast target covariance (mean $9.5\times10^{-5}$, range $9.7\times10^{-7}$–$3.9\times10^{-4}$).

### Integration

Fixed-step RK4, $\Delta t = 0.1$ ms (`run_simulation`), stimulus held constant within a step, gain
clamp after each step.

### Comparison with the previous form

With gains frozen and $\boldsymbol{y} \ge 0$, the new $\boldsymbol{v}$ equals $\boldsymbol{g}\odot$ the old one at
all times (same linear filter, constant $\boldsymbol{g}$), so the principal-neuron trajectories are
identical. Simulated from the blank steady state with 9 gain sets (zero; gains adapted by either
form to a grating or an ensemble; 3× those) and 4 stimuli, 400 ms: $\max_t |\boldsymbol{y}_\text{new} -
\boldsymbol{y}_\text{old}| / \max|\boldsymbol{y}^*| \le 3\times10^{-15}$ in the 31 cases with $\boldsymbol{z}' \ge 0$.
In the 5 cases with negative $\boldsymbol{z}'$ (min $-0.012$; gains adapted at 90° probed at 45°) the
analytic fixed point does not apply, both forms converge ($|\dot{\boldsymbol{y}}| \sim 10^{-16}$) and
their fixed points differ by up to $2\times10^{-3}$, because the old form fed raw (negative)
$\boldsymbol{y}$ of the surround into $\boldsymbol{v}$.

Settling (all neurons within 1 % of $\boldsymbol{y}^*$, held $\ge 20$ ms): 18–27 ms with $\boldsymbol{g} = 0$;
36–81 ms with adapted gains, identical in both forms and limited by $\tau_v$ (worst case over 6
cases: 81, 41, 33, 23, 19 ms for $\tau_v$ = 30, 15, 10, 5, 2 ms).

Adaptation from a zero state (script settings): sustained grating (4.2 s), adapted gains
correlate $r = 1.000$ between forms (new/old median ratio 1.06). Uniform ensemble, 30 ms per
stimulus (8.4 s): the old statistic $(\boldsymbol{v} - \boldsymbol{W}_{yv}^\top\boldsymbol{\mu})^2$ averaged $13\,\theta_t$
(median) in the second half while $(\boldsymbol{c} - \boldsymbol{\mu})^2$ averaged $41\,\theta_t$: the
$\tau_v = 30$ ms filter removed about two thirds of the variance. Under the new form gains are
larger (median ratio 2.3, $r = 0.88$). In neither form had the gains converged by 8.4 s (mean gain
still rising 6–8 % over the last 0.84 s).

### Verification

- Right-hand side equals an independent per-neuron implementation of the six equations at random
  states (rtol $10^{-12}$); analytic fixed point with frozen nonzero gains is a zero of the
  right-hand side ($<10^{-12}$); under constant input from $\boldsymbol{\mu} = \boldsymbol{c}^*$, gains decrease at
  rate $\theta_t/\tau_g$ and stay at 0 (`tests/test_simulation_surround.py`).
- $\boldsymbol{g} \ge 0$ at every step of all adaptation runs.
- Independent verification (model-verifier, separate implementation): right-hand side matches a
  full model with every surround set explicit to $\le 1.7\times10^{-15}$ (N_SETS 1, 2, 6; random
  $\boldsymbol{W}_{yy}$ and $\boldsymbol{N}$ too). Frozen-gain fixed point is an exact root (residual
  $1.4\times10^{-16}$); fast-subsystem Jacobian (1326-dim) has all Re $\lambda < 0$, slowest
  $-0.032\ \text{ms}^{-1}$ (set by $\tau_v$); 20 % perturbations decay to $3\times10^{-8}$ in 300 ms.
- Gain adaptation, N = 2, K = 3 (shortened $\tau_g = 40$ ms, $\tau_\mu = 1$ s, 60 s run, feasible
  target): $\langle(c-\mu)^2\rangle/\theta_t - 1 = +1.6, -0.3, -8.5\,\%$ (SE about 7.5 %); response
  covariance within 6.2 % (relative Frobenius) of the target, sampling SE about 8 %.
- Gain adaptation, N_RF = 13, K = 182: not converged within the runs tried (36 s, shortened
  $\tau_g$); the target is feasible in the quasi-static limit (180/182 directions within 5.5 %).
  Not yet verified for the production model.
- Caveat: in a saturated-normalization N = 2 test, all gains collapsed to 0 even though the target
  was achievable, because raising a gain raised the variance there; the gain rule can fail to find
  feasible targets in that regime.

## Power law under first-order equalization (analytic)

Script: `analysis/power_law_equalization.py`. Figure: `figures/fig_power_law_equalization.py`.
Derivation and full results: `docs/power_law_equalization.md`. Outputs:
`results/power_law_equalization/` (`power_law_equalization.npz`, `params.json` with git commit,
seeds and date).

### Equations

Adaptation rule (first-order equalization): the frame is the identity, $\boldsymbol{W}_{yv} =
\boldsymbol{I}$ ($K = N$), and Eq. dg is replaced by

$$
\tau_g\frac{dg_n}{dt} = \lfloor y_n\rfloor^a - \theta, \qquad g_n \leftarrow \max(g_n, 0),
$$

with $a = 1$ (the rate $\sqrt{y^+}$) or $a = 2$ (the rate $y^+$). With gains frozen, Eqs. z_prime and
y_steady with an all-ones normalization pool over $M$ identically driven receptive fields give

$$
y_n(s) = \frac{h_n z_n(s)}{\sqrt{\sigma^2 + M\sum_m h_m^2 z_m(s)^2}}, \qquad h_n = \frac{1}{1+g_n}.
$$

The adapted gains are the equilibrium of the averaged gain dynamics (KKT conditions of the clamp):
$\mathbb{E}_p[\lfloor y_n\rfloor^a] = \theta$ if $g_n > 0$, and $\le \theta$ if $g_n = 0$. Exact
consequences, with $\tilde p_n = \mathbb{E}_p[(y_n(s)/y_n(\phi_n))^a]$:

$$
\lfloor y_n(\phi_n)\rfloor^a = \theta/\tilde p_n \quad (g_n > 0), \qquad
R(s_i) = \min\!\big(\theta/p_i,\ (z/\sqrt{\sigma^2+Mz^2})^a\big) \ \text{(labeled lines)}.
$$

Weak-bias exponent of orientation harmonic $m$ of $\log p$, for response magnitude
$R_b = \|\lfloor y\rfloor^b\|_2$:

$$
\beta_m = -\frac{b}{a}\,\frac{k_m^{(a)}\big(w_m^{(2b)} - \rho\,w_m^{(2)}\big)}{1 - \rho\,k_m^{(a)} w_m^{(2)}},
\qquad \rho = \left(\frac{\theta}{\theta_\text{sat}}\right)^{2/a},
$$

where $k_m^{(\gamma)}, w_m^{(\gamma)}$ are normalized harmonics of the drive profile raised to $\gamma$,
and $\theta_\text{sat} = \langle z^a\rangle/(M\sum_m z_m^2)^{a/2}$.

### Parameters

| Symbol | Value | Meaning |
|---|---|---|
| $N$ | 13 | principal neurons per receptive field |
| $\sigma$ | 0.15 | semi-saturation constant |
| $w$ | 0.75 rad (swept 0.02–1.0) | s.d. of the Gaussian drive profile |
| contrast | 0.8 | adaptation and probe contrast |
| $M$ | 0, 1, 6 | stimulus-carrying RFs in the pool (control, small, large stimulus) |
| $a$, $b$ | 1, 2 | equalized rate $\lfloor y\rfloor^a$; measured magnitude $\|\lfloor y\rfloor^b\|_2$ |
| $\theta$ | $(0.02$–$0.98)\,m_0$ | target rate; $m_0$ = unadapted mean rate in the uniform environment |
| environments | von Mises (folded mod $\pi$): A 30°, $\kappa=6$; B 90°, $\kappa=3$; C 150°, $\kappa=1.5$ | as `analysis/power_law.py` |
| probes | 13 neuron preferences | as `analysis/power_law.py` |
| fit | no intercept, pooled pairs A/B, A/C, B/C; $\lvert\log_{10}p_X/p_Y\rvert \le 1$ and full range | as `analysis/power_law.py` |

### Numerical method and tolerances

- **Expectations over $p$:** a uniform grid of 520 orientations (40 per neuron spacing). Doubling
  the grid changes $\beta$ by $10^{-6}$.
- **Equalized gains:** fixed-point iteration $h \leftarrow \min(1, h(\theta/\mathbb{E}_p[r])^{1/a})$
  to $|\Delta\log h| < 10^{-13}$, whose fixed points are exactly the KKT conditions. Cross-checked
  against the averaged gain ODE (forward Euler + clamp).
- **Weak-bias exponent:** finite differences at $\varepsilon = 10^{-3}$, compared with the exact
  discrete first-order operator and the closed form above.
- **Verification simulations:**
  - Quasi-static stochastic adaptation: one stimulus per 30 ms, fast variables at their fixed point,
    forward Euler for $g$ followed by the clamp, $\tau_g$ = 0.5 s and 2 s, 150000 presentations
    (burn-in 100000), seed 20261124.
  - Full circuit: `V1Dynamics_Surround` with $\boldsymbol{W}_{yv} = \boldsymbol{I}$ and the
    first-order rule (`supplementary/alternative_rules.GainRuleDynamics`), fixed-step RK4, dt = 0.1 ms,
    3 s per environment from the analytic gains, seed 20261125.

### Verification

- **Exact results:** labeled-line formula to $10^{-13}$; KKT residuals (equivalently the
  $\theta/\tilde p$ identity, which restates them) $\le 2\times10^{-13}$.
- **Weak-bias theory:** matches numerics to $6\times10^{-8}$ (matrix form; $2\times10^{-11}$ around a
  non-uniform reference) and $2.5\times10^{-4}$ (closed form).
- **Gain dynamics:** the averaged gain ODE converges to the solver's gains from $g = 0$ and from
  random initial gains (error $2\times10^{-9}$). Jacobian eigenvalues on the free gains are negative.
- **Stochastic adaptation:** mean gains within 0.5% of the equilibrium ($\tau_g$ = 0.5 s and 2 s);
  gain s.d. 0.7–1.7%; $g \ge 0$ at every step.
- **Equilibrium uniqueness:** the solver iteration is a contraction, so the KKT point is unique
  (independent review by the `model-verifier` subagent).
- **Convergence time:** the slowest averaged-gain mode relaxes in $175\,\tau_g$ ($M = 1$, $a = 1$,
  $\theta = 0.3\,m_0$). The equalized state is the converged limit, not what a 4.2-s adaptation
  reaches.
- **Full circuit:** time-averaged rates within +0.9% to +1.9% of $\theta$. The excess is a transient
  of the 30-ms presentations; correcting for it changes $\beta$ by 0.001.
- **Not applicable:** the covariance-specific checks.

### Results (for the Results text)

- Equalization makes every unpinned neuron's preferred response exactly $\theta/\tilde p$ (a
  restatement of the equalization condition), i.e. a power law with exponent $-1$ in the
  tuning-weighted probability.
- In $p$ itself:
  - Labeled lines: an exact power law with $\beta = -1$, clipped where the gain clamp pins.
  - Model tuning ($w = 0.75$ rad), $|\log_{10}p_X/p_Y| \le 1$:
    - $\beta = -0.162$ ($R^2 = 0.941$) for $a = b = 1$.
    - $\beta = -0.329$ ($R^2 = 0.928$) for $a = b = 2$.
    - Both at $\theta = 0.3\,m_0$ and $M = 1$.
  - $|\beta|$ decreases as $\theta \to m_0$ via normalization saturation.
- Breakdown over the full range comes from tuning smoothing, normalization saturation, and the gain
  clamp. The clamp is the sharpest of the three and occurs earlier without stimulus-dependent
  normalization.
- The manuscript's experimentally reported range is $\beta \in [-0.4, -0.15]$ [CITATION NEEDED].

## Normalization and the power law: normative rule before and after normalization

Script: `analysis/power_law_normalization.py`. Figures: `figures/fig_power_law_normalization.py`,
`figures/fig_power_law_targets.py`. Derivation, numbers and draft manuscript text:
`docs/power_law_normalization.md`. Outputs: `results/power_law_normalization/`
(`power_law_normalization.npz`, `params.json` with git commit, seed and date).

### Equations

**Lemma.** Eq. y_steady with the all-ones normalization pool, $\boldsymbol z' \ge 0$:

$$
\|\boldsymbol y_\text{cRF}\| = \frac{A}{\sqrt{\sigma^2 + B + MA^2}}, \qquad A = \|\boldsymbol z'_\text{cRF}\|,
$$

where:
- $M$ is the number of sets with adapted drive of magnitude $A$.
- $B$ is the sum of $\|\boldsymbol z'\|^2$ over the other sets.

The three cases:
- $M = 1$, $B = 0$: small stimulus.
- $M = 6$, $B = 0$: large stimulus, all sets adapted.
- $M = 1$, $B = 5A_0^2$: adapt small, probe large, as in `analysis/power_law.py`.

**Normative rule.** $A = C p^\beta$, with $C = A_0 p_\text{min}^{|\beta|}$. Then

$$
\log_{10}\frac{R_X}{R_Y} = \beta x - \tfrac12\log_{10}\frac{1 + (p_c/p_X)^{2|\beta|}}{1 + (p_c/p_Y)^{2|\beta|}},
\qquad \beta_\text{eff} = \frac{\beta}{1 + (p_c/p)^{2|\beta|}},
\qquad p_c = \Big(\frac{C\sqrt M}{\sqrt{\sigma^2+B}}\Big)^{1/|\beta|}.
$$

**Circuit bound.** For $g \ge 0$, $\|(\boldsymbol I + \boldsymbol W_{yv}\boldsymbol D(\boldsymbol g)\boldsymbol W_{yv}^\top)^{-1}\boldsymbol z\| \le \|\boldsymbol z\|$,
hence $R \le R_0$.

**Variance targets.**
- Labeled lines: $\theta_i = p_i(1-p_i)R_i^2$.
- Broad tuning, self-consistent: $\theta_i = \mathrm{Var}_p[\boldsymbol w_i^\top\lfloor \boldsymbol y(s;\boldsymbol g^*)\rfloor]$
  at the best valid circuit state $\boldsymbol g^*$.

### Parameters

| Symbol | Value | Meaning |
|---|---|---|
| $\sigma$ | 0.15 | semi-saturation constant |
| $A_0$ | 0.327 | unadapted drive magnitude at contrast 0.8 |
| $\beta$ | −0.15, −0.31, −0.4 (fits also −0.5) | normative exponent |
| cases | $M=1$; $M=6$; $M=1$ with $B=5A_0^2$ | normalization pool composition |
| contrast | 0.1–1.0 | breakdown scale |
| frame | `N13_mercedes_K182` | $K = 182$ |
| environments, probes, fit | as `analysis/power_law.py` | von Mises A/B/C; 13 probes; no-intercept pooled fit |

### Numerical method

- **Part A:** closed forms, checked against the model's offline fixed point.
- **Part B fits:** least squares in $\ln A$ on 104 orientations.
  - Circuit gains: L-BFGS-B with $g \ge 0$ and $z' \ge 0$ enforced by a penalty, continued over
    $\lambda = 10, 10^3, 10^5, 10^7$; best of 4 starts. Min $z' \ge -7\times10^{-6}$.
  - Reference classes, symmetric $T$ and $T = (\boldsymbol I + \boldsymbol L\boldsymbol L^\top)^{-1}$:
    $z'$ unconstrained; 3 starts; seed 20261126.
- BLAS is limited to 2 threads. Runtime about 4.5 min.

### Verification

| Check | Result |
|---|---|
| Lemma vs the offline fixed point (all three cases) | $4\times10^{-16}$ |
| Closed-form ratio | $2\times10^{-16}$ |
| Local exponent | $7\times10^{-6}$ (finite-difference error) |
| Circuit bound (200 random $g \ge 0$) | max $\|Tz\|/\|z\|$ = 0.98 |
| Labeled-line targets | $2\times10^{-16}$ |

**Independent review** (`model-verifier`):
- Re-derived every formula and proved the bound.
- Reproduced the saved outputs.
- Checked the gradients ($2\times10^{-9}$).
- Its interpretation findings (protocol case, validity of the circuit fits, definition of the
  targets) were incorporated.

**Not done:** no dynamics were simulated, so convergence of the circuit to the fitted states is
untested.

### Results (for the Results text)

- **Exact normative power law, $\beta = -0.31$, after normalization:**

  | case | $\lvert x\rvert\le1$ | full range |
  |---|---|---|
  | small stimuli | $\beta = -0.21$ ($R^2 = 0.99$) | $-0.17$ ($R^2 = 0.96$) |
  | large, all-adapted stimuli | $-0.09$ ($0.97$) | $-0.06$ ($0.90$) |
  | adapt small / probe large (the Fig. 4 protocol) | $-0.304$ ($1.000$) | $-0.297$ ($1.000$) |

  In the Fig. 4 protocol the unadapted surround dominates the pool, so the power law is unchanged.
- **Bent range** at the rare end: $\log_{10}(\sqrt M A_0/\sqrt{\sigma^2+B})/|\beta|$ decades.
- **Circuit implementation:**
  - With broad tuning, suppression-only adaptation cannot reproduce the normative profile in the
    narrow environment. The best valid circuit state has rms error 0.146 in $\ln A$.
  - The self-consistent targets differ from the current uniform targets (ratios 0.00–0.38 for the
    active gains in environment A).
- **Prior work:** the experimentally reported exponent range is $[-0.4, -0.15]$ [CITATION NEEDED].

## Poisson noise in the adaptation current (V1Dynamics_Surround, default in the figure scripts)

Code: `simulation.py` (`V1Dynamics_Surround.set_noise`, `_sample_noise`, `noisy_output`; the noise
branches of `_derivatives` and `run_simulation`), `analysis/response_tools.py` (`DEFAULT_NOISE`,
`configure_noise`, `noise_reference_signal`, `noise_theta_offset`, `noisy_c_history`). Used by
`adapt_single_stimulus.py`, `Kohn_distinct_plots.py`, `adapt_ensembles.py` and `power_law.py`
(`NOISE = DEFAULT_NOISE`; `None` gives the noise-free model). Tests: `tests/test_simulation_surround.py`.

Motivation: without noise, a constant adaptor drives $(\boldsymbol{c}-\boldsymbol{\mu})^2 \to 0$ once
$\boldsymbol{\mu}$ (τ_μ = 2 s) catches up, and every gain then decays to 0 at rate $\theta_t/\tau_g$, so
adaptation to a single stimulus is transient. Poisson noise in the current that the adaptation
interneurons receive leaves a rate-dependent variance along each frame direction, so gains settle
at nonzero values.

### Equations implemented

Eqs. dy, du, da as in the previous section, with the noise-free $\boldsymbol{y}$. In Eqs. dv, dg and dmu,
$\boldsymbol{c}$ is replaced by

$$
\hat{\boldsymbol{c}} = \boldsymbol{W}_{yv}^\top\left\lfloor \lfloor\boldsymbol{y}\rfloor + \boldsymbol{\eta}\right\rfloor ,
\qquad
\eta_i = F\,n_i - \lfloor y_i(t_b)\rfloor,\quad n_i \sim \operatorname{Poisson}\!\left(\lfloor y_i(t_b)\rfloor / F\right),
$$

drawn independently for every principal neuron (all $N_\text{RF} N_\text{sets}$) at the start $t_b$ of
each bin of width $\Delta$ and held for the bin (including all RK4 substeps), so
$\mathbb{E}[\eta_i] = 0$ and $\operatorname{Var}[\eta_i] = F\lfloor y_i(t_b)\rfloor$. The noise level is
set by $\rho$, the noise s.d./mean of the most strongly driven cRF neuron:
$F = \rho^2 s_\text{ref}$, with $s_\text{ref} = \lfloor y\rfloor$ of that neuron at the unadapted fixed
point for a cRF-only grating at 90°, contrast 1.

Target: $\boldsymbol{\theta}_t = \operatorname{diag}(\boldsymbol{W}_{yv}^\top\boldsymbol{\Sigma}_\text{target}\boldsymbol{W}_{yv}) +
\lambda\,\boldsymbol{\delta}$, where $\delta_k$ is the noise variance of $\hat c_k$ under the reference
ensemble: 13 single-RF gratings at contrast 0.8, evenly spaced in orientation, each held 500 ms with
$\boldsymbol{g} = 0$; the variance over the last 400 ms of each presentation (constant stimulus, so all
noise), averaged over orientations. $\lambda = 1$ would make the target the reference-ensemble
covariance with the noise included.

### Parameters

| Parameter | Value |
|---|---|
| Noise kind / location | Poisson counts on $\lfloor y\rfloor$, in $\boldsymbol{c}$ only (`kind='sqrt_rate'`, `loc='c'`) |
| $\rho$ | 0.5 |
| $s_\text{ref}$ | 0.3561 |
| $F$ | 0.0890 |
| Bin $\Delta$ | 1 ms (10 steps) |
| $\lambda$ (`theta_offset_scale`) | 0.625 |
| $\boldsymbol{\delta}$ | mean 0.01717 (range 0.01599–0.01817) |
| Seeds | noise 0 (adaptation runs), 1 (calibration of $\boldsymbol{\delta}$); `np.random` 0 for the stimulus ensembles |
| Other parameters | unchanged: code time constants $\tau_y = 0.4$, $\tau_u = 5$, $\tau_a = 0.2$, $\tau_v = 10$, $\tau_g = 500$, $\tau_\mu = 2000$ ms; $\sigma = 0.15$, $\beta = 0.5$ |

Each script keeps its own target covariance file (`mid_c` for `adapt_single_stimulus.py` and
`power_law.py`, `low_c` for `Kohn_distinct_plots.py` and `adapt_ensembles.py`), so the noise term
dominates the targets: mean $\theta_t$ = 0.0151 (mid_c, noise-free 0.00435) and 0.0114 (low_c,
noise-free 0.00063).

### Integration

Fixed-step RK4, $\Delta t = 0.1$ ms; within a step $\boldsymbol{\eta}$ and the stimulus are constant, so
each step is deterministic RK4; gain clamp after each step. Probe responses are noise-free
closed-form fixed points with the gains frozen.

### Choice of noise model (exploration, November 2026)

Tested with the single-adaptor protocol (`adapt_single_stimulus.py`, 4.2 s) and target sweeps
$\lambda \in [0, 1]$:
- Noise on everything the principal cells transmit (`loc='output'`), or as a membrane current in
  Eq. dy (`loc='membrane'`), both at $\rho = 0.5$: the noise inflates the normalization pool (median
  $u$ 0.07 → about 0.45, mean $\lfloor y\rfloor$ about halved) and $u^+ \ge 1$ occurs during the
  start-up transient from a zero state (Eq. da then has no fixed point; at $\rho = 1$ runs diverge).
  With membrane noise the cRF-adaptor tuning shift turned attractive (+1.29° at $\lambda = 0$)
  instead of repulsive, and surround adaptation vanished for $\lambda \ge 0.5$.
- Noise in $\boldsymbol{c}$ only: no effect on $u$ (max 0.39, as without noise); repulsion for the cRF
  adaptor (−1.0° to −4.0°) and attraction for the surround adaptor (+1.3° to +5.1°) at every
  $\lambda$; facilitation after surround adaptation falls from 2.6 to 1.25 between $\lambda = 0$ and 1.
- $\tau_g$ = 750 and 1000 ms were also tried at $\lambda$ = 0.5 and 0.625; 500 ms (the code value) was
  kept.

Results at the chosen parameters (all figure scripts, `results/manuscript_figs_c_noise/`):
single adaptor, 4.2 s: active gains (> $10^{-3}$, of 182) 118 (cRF adaptor), 62 (surround), 39
(cRF + surround); cRF rate at contrast 1 relative to unadapted 0.18, 1.80, 0.99; flank tuning
shifts −3.97° (cRF adaptor), +4.15° (surround adaptor). Power law: β = −0.145, $R^2$ = 0.853 over
all points; β = −0.166, $R^2$ = 0.766 over $|\log_{10}$ P ratio$| \le 1$. Single runs (one noise
seed); no uncertainty estimates across seeds yet.

### Verification

- Unit tests (`tests/test_simulation_surround.py`, 9 pass): the right-hand side with a held
  $\boldsymbol{\eta}$ matches an independent per-neuron implementation for noise on the output, as a
  membrane current and in $\boldsymbol{c}$ only (rtol $10^{-12}$); $\boldsymbol{\eta}$ has mean 0 and variance
  $F s$ (5σ bounds, 20 000 draws); a run split into whole-bin chunks reproduces one run exactly;
  $\boldsymbol{g} \ge 0$ at every step under noise.
- With the noise off, all outputs are bit-identical to the pre-noise code (surround delay 0 and 4 ms).
- Independent verification (model-verifier, own implementation) of `loc='c'` and `configure_noise`:
  right-hand side relative error $\le 3.1\times10^{-15}$; $\dot{\boldsymbol{y}}, \dot{\boldsymbol{u}}, \dot{\boldsymbol{a}}$
  and the delayed surround signal bit-identical to the noise-free model; the sampled $\boldsymbol{\eta}$
  reproduced exactly from an independent generator, $\operatorname{Var}[\eta]/(F\lfloor y\rfloor) = 1.02$;
  $\boldsymbol{\delta}$ against its closed form $\sum_i W_{ik}^2 F\lfloor y^*_i\rfloor$ (averaged over orientation):
  ratio 0.9986 ± 0.022 (s.d. over $k$); $\boldsymbol{\theta}_t$ scaling, reseeding and call order
  ($n_\text{lag} = 0$) as specified; under a constant cRF adaptor (8 s) $\min \boldsymbol{g} = 0$ exactly and
  $\max u = 0.070$ ($u^+ \le 0.265$); halving $\Delta t$ changes $\boldsymbol{g}$ by $\le 1.5\times10^{-7}$ at 1 s.
- The four figure scripts with `NOISE = DEFAULT_NOISE` reproduce the explored runs pixel for pixel
  (10/10 figures).
- Gain steady state (cRF adaptor, 8 s): positive gains have $\langle(\hat c-\mu)^2\rangle/\theta_t$ =
  0.84–0.92 (median, 4–8 s) and mean $g$ still falls by about 0.0005/s at 8 s ($\mu/\langle c\rangle$ =
  0.97), so the gains are held up by the noise but not yet converged. Surround gains drift toward 0
  under a cRF-only adaptor.
- Not run: $\boldsymbol{z}'$ validity, Jacobian stability with noise, covariance matching under
  stochastic input, target feasibility, and variability across noise seeds.
- Caveat: the noise term dominates $\boldsymbol{\theta}_t$ (71 % of the mean with `mid_c`, 94 % with
  `low_c`; up to 390× the noise-free value along single directions). $\boldsymbol{\delta}$ is computed at
  contrast 0.8; how the `low_c` and `mid_c` target files were generated is not documented.

## Power-law breakdown section: Figures 1 and 2 (`analysis/power_law.py`)

Script: `analysis/power_law.py` (simulation, analysis, saving). Figures:
`figures/fig_power_law_circuit.py` (Figure 1), `figures/fig_power_law_breakdown.py` (Figure 2); the
script draws both at the end, and `--plot` redraws them from the saved results. Outputs:
`results/power_law/` (`power_law.npz`, `params.json` with git commit, seeds and date).

### Environments

Six von Mises orientation environments, folded mod $\pi$, peaks every 30°:

| env | peak | $\kappa$ |
|---|---|---|
| A | 30° | 6 |
| B | 90° | 3 |
| C | 150° | 1.5 |
| D | 0° | 8 |
| E | 60° | 1 |
| F | 120° | 4.5 |

A–C are the original Fig. 4 environments and remain the set used by the analytic companion scripts
(`ENVIRONMENTS_ABC`). Power-law test:
- all 15 pairs × 13 probes at the neuron preferences (195 points, $\log_{10}$ ratios from −2.7 to 2.8)
- no-intercept fits over all points and over $|\log_{10} p_X/p_Y| \le 1$ (142 points). Figure 1 shows
  only the fit over all points; both are saved in `params.json`.

### Figure 1 (power law produced by adaptation)

**(b) Covariance homeostasis.**
- Circuit: `V1Dynamics_Surround` with the default noise ("Poisson noise in the adaptation current")
  and targets.
- Adaptation: each environment separately from rest, for 4.2 s, with small gratings at contrast 1
  held 30 ms each.
- Probing: gains frozen, then large gratings at contrast 0.8 via the closed-form fixed point.
- Measure: cRF magnitude $\|\lfloor y\rfloor^2\|$.
- Seeds: stimulus 0, noise 0.
- Reproducibility check: restricted to the A–C pairs, the run reproduces the noise section's values
  ($\beta = -0.145$, $R^2 = 0.853$ over all points; $-0.166$, $0.766$ within one decade).

**(c) Firing-rate homeostasis.**
- Rule: $\tau_g\,dg_n/dt = \lfloor y_n\rfloor^2 - \theta$, $W_{yv} = I$, $\theta = 0.3\,m_0$.
- State: converged, from the averaged gain dynamics (`power_law_equalization.solve_equalization`).
- Single receptive field, contrast 0.8 for adaptation and probes, noise-free.
- This differs from (b) in protocol and convergence state.

### Figure 2 (exact power law in the firing rates, after normalization)

Closed form, no simulation (`closed_form_breakdown` in `analysis/power_law.py`, saved to
`results/power_law/breakdown.npz`). Every panel and metric uses firing rates $\lfloor y\rfloor^2$
(since December 2026; before that, the membrane-potential magnitude $\|y\|$).

- **Drive (membrane potential):** adaptation scales the cRF drive $z_\text{cRF}$ (shape fixed) to
  magnitude $A = Cp^{B/2}$, with $B = -0.25$, so that the rates follow $p^B$ before normalization.
  $C = A_0\,p_\text{min}^{|B|/2}$ makes the rarest probe unadapted ($C = 0.140$ at $c = 0.8$).
- **Normalization:** the large test stimulus covers 6 receptive-field sets, and the adaptor covers
  $k$ of them. "% adapted" is the fraction $k/6$ of the principal neurons in the normalization pool
  that were exposed to the adaptor.
- **Steady-state rates** (Eq. y_steady with $W_{yy} = I$, all-ones $N$, $z' \ge 0$):

$$
z'_\text{cRF} = \frac{A}{A_0}\,z_\text{cRF},\qquad
\boldsymbol{y}_\text{cRF} = \frac{z'_\text{cRF}}{\sqrt{\sigma^2 + (6-k)A_0^2 + kA^2}},\qquad
R = \big\|\lfloor \boldsymbol{y}_\text{cRF}\rfloor^2\big\| = \frac{\|z_\text{cRF}^2\|}{A_0^2}\,\frac{A^2}{\sigma^2 + (6-k)A_0^2 + kA^2},
$$

with $A_0 = \|z_\text{cRF}\|$ the unadapted drive magnitude ($A_0 = 0.408\,c$; 0.327 at $c = 0.8$)
and $\sigma = 0.15$. The prefactor cancels in every ratio, so $R \propto \|y\|^2$ and all log ratios
are twice the membrane-potential ones at exponent $B/2$. The local exponent is
$\beta_\text{eff}(p) = B/[1 + (p_c/p)^{|B|}]$ with $p_c = (C\sqrt{k}/\sigma_\text{eff})^{2/|B|}$,
$\sigma_\text{eff}^2 = \sigma^2 + (6-k)A_0^2$. The derivation of the membrane-potential form is in
`docs/power_law_normalization.md`.
- **Fits:** no-intercept fits of $\log_{10}R_X/R_Y$ against $\log_{10}p_X/p_Y$ (195 points);
  $B_\text{after}/B_\text{before}$ is the fitted exponent divided by $B$.

- **Row 1:** 20, 40, 60, 80 and 100% adapted ($k$ = 1.2 to 6), at $c = 0.8$.
- **Row 2:** 100% adapted, at $c$ = 5, 10, 20, 40 and 80%, with adaptation and test at the same contrast.
- **Variants** (`fig_power_law_breakdown_variants.py`): the row-1 adaptor sizes with a large test or a
  test the same size as the adaptor (pool $\sigma^2 + kA^2$, 100% adapted), at $c$ = 80% and 5%.

(Until December 2026 the share was defined as $kA_0^2/(\sigma^2 + 6A_0^2)$, the adapted part of the
normalization denominator including $\sigma^2$. That gave labels of 20–95% for $k$ = 1.24–5.90.)

### Results

| | $\beta$ (all) | $R^2$ (all) | $\beta$ ($\lvert x\rvert\le1$) | $R^2$ ($\lvert x\rvert\le1$) |
|---|---|---|---|---|
| covariance homeostasis | −0.147 | 0.833 | −0.171 | 0.593 |
| firing-rate homeostasis | −0.227 | 0.903 | −0.302 | 0.877 |

Figure 2, row 1 ($c = 0.8$, $B = -0.25$ in the rates), firing rates; in parentheses the previous
membrane-potential version ($B = -0.25$ imposed on $\|y\|$):

| % adapted ($k/6$) | 20% | 40% | 60% | 80% | 100% |
|---|---|---|---|---|---|
| $B_\text{after}/B_\text{before}$ | 0.913 (0.957) | 0.803 (0.899) | 0.655 (0.813) | 0.443 (0.661) | 0.091 (0.228) |
| $R^2$ | 1.000 (1.000) | 0.998 (0.997) | 0.993 (0.992) | 0.984 (0.978) | 0.961 (0.909) |

Figure 2, row 2 (100% adapted):

| contrast | 5% | 10% | 20% | 40% | 80% |
|---|---|---|---|---|---|
| $B_\text{after}/B_\text{before}$ | 0.957 (0.979) | 0.851 (0.925) | 0.598 (0.776) | 0.280 (0.506) | 0.091 (0.228) |
| $R^2$ | 1.000 (1.000) | 0.999 (0.999) | 0.991 (0.989) | 0.975 (0.958) | 0.961 (0.909) |

In rates, less of the power law survives normalization, but the fit is tighter. With the drive
exponent halved, $C$ is larger, so more of the probe range is in the saturating part of the
normalization; and the bend $(p_c/p)^{|B|}$ is gentler than the membrane-potential form's
$(p_c'/p)^{2|B|}$.

Figure 2 variants (firing rates), $B_\text{after}/B_\text{before}$ / $R^2$ for adaptor sizes of
1.2, 2.4, 3.6, 4.8 and 6 RFs:

| test | contrast | 1.2 | 2.4 | 3.6 | 4.8 | 6 |
|---|---|---|---|---|---|---|
| large | 80% | 0.913 / 1.000 | 0.803 / 0.998 | 0.655 / 0.993 | 0.443 / 0.984 | 0.091 / 0.961 |
| large | 5% | 0.992 / 1.000 | 0.983 / 1.000 | 0.975 / 1.000 | 0.966 / 1.000 | 0.957 / 1.000 |
| same size | 80% | 0.326 / 0.977 | 0.198 / 0.969 | 0.142 / 0.965 | 0.111 / 0.963 | 0.091 / 0.961 |
| same size | 5% | 0.991 / 1.000 | 0.982 / 1.000 | 0.974 / 1.000 | 0.966 / 1.000 | 0.957 / 1.000 |

Verification of the firing-rate closed form (`tests/test_power_law_rates.py`, 27 tests, all pass):
- The closed-form cRF rates equal the model's offline fixed point (`response_tools.get_response_offline`,
  gains zero, drive of the $k$ adapted sets scaled) to $10^{-12}$ for $k = 1, \dots, 6$, large and
  same-size tests, $c$ = 0.05 and 0.8, at $A/A_0$ = 1, 0.5 and 0.1.
- Validity: the normalization pool is all ones and the drive is strictly positive at every contrast
  used, so $z' \ge 0$ and nothing is rectified.
- $\|\lfloor y\rfloor^2\| = (\|z^2\|/\|z\|^2)\,\|y\|^2$ to $10^{-12}$, i.e. the rate log ratios are twice
  the membrane-potential ones.
- Before normalization the rates follow $p^B$ exactly (asserted in the code), and the summary column
  equals the refit exponent over $B$.
- Not applicable (no gains, no integration): stability, gain clamp, gain adaptation and target
  feasibility checks.

- Single run (one noise seed and one stimulus seed); no uncertainty across seeds yet.
- Runtime 97 s.
- Gains $\ge 0$ was asserted for every environment.

## Ensemble adaptation: tuning curves across adaptor sizes, seeds and frames (`analysis/adapt_ensembles.py`)

**Protocol.**
- **Model and runs.** cRF + 5 surround sets (`V1Dynamics_Surround`, $N_{RF}=13$, $K=182$ per RF), adapted from zero for 8.4 s.
- **Stimuli.** A uniform or biased ensemble of 13 orientations, 30 ms each, contrast 0.8. The biased ensemble shows the adaptor in about 36% of presentations.
- **Surround delay and noise.** 40 ms surround delay; the default Poisson noise in $c$.
- **Adaptor sizes.**
  - *cRF-only*: gratings in the cRF only. The surround sees a flat baseline, and its $g, v, \mu$ are zeroed.
  - *cRF and surround*: full-field gratings.

**Seeds and frames.** There are 10 seeds, $s = 0, \dots, 9$. Seed $s$ sets three things:
- **Frame.** A new greedy Mercedes frame $W_{yv}$ (`frame.Frame(dim=13, frame_type='mercedes', K=182)` after `np.random.seed(s)`), the same construction as `N13_mercedes_K182_Frame.csv`. $\theta_t = \mathrm{diag}(W^\top C_{target} W)$ and the noise offset are recalibrated for each frame.
- **Stimulus sequence.** `np.random` is reseeded with $s$ for every run, so the cRF-only and full-field runs see the same orientation sequence.
- **Noise generator.** Also seeded with $s$.

Results are reported as mean ± SEM (ddof = 1) across seeds. The other figures in the script (gain time course, equalization, histograms) use the CSV frame and a single seed.

**Readouts.** These differ between the columns.
- *cRF-only, steady state*: the closed-form fixed point with the final gains frozen, $y = z'/\sqrt{\sigma^2 + N z'^2}$ with $z' = (I + W D(g) W^\top)^{-1} z$, giving the rate $\lfloor y \rfloor^2$. It is probed at 0.5° steps with cRF-only gratings.
- *cRF and surround, during adaptation*: $\lfloor y \rfloor^2$ at the last timestep of each presentation in the second half of the run, averaged by orientation (13 orientations).

**Normalization and shifts.** Each seed's biased-adapted curves are divided by the same seed's per-neuron uniform-adapted peak, for the same adaptor size and readout. Preferred orientations come from a least-squares Gaussian fit on the orientation circle. $\Delta\theta$ is the biased preference minus the uniform preference, wrapped to ±90°.

**Results** (commit 950c3ca, 2026-12-09; mean ± SEM, n = 10 seeds/frames):

| Column | Adaptor-preferring neuron at adaptor (norm.) | Flank peaks, \|pref\| > 20° (norm.) | Repulsion index, 5° < \|pref\| < 50° | Mean \|Δθ\| | Median SEM of Δθ |
|---|---|---|---|---|---|
| cRF-only, steady state | 0.914 ± 0.013 | 1.106 ± 0.005 | +1.37 ± 0.08° | 1.14 ± 0.05° | 0.16° |
| cRF and surround, during adaptation | 0.887 ± 0.014 | 1.079 ± 0.009 | +1.01 ± 0.09° | 1.03 ± 0.07° | 0.27° |

- **Repulsion index.** The mean of sign(pref) · Δθ; positive means shifts away from the adaptor.
- **Δθ pattern.** Positive at preferences of about +15–30° and −60–−75°, negative at about −15–−30° and +60–+75°. So neurons near the adaptor are repelled, and neurons far from it shift toward the adaptor.
- **Smoothness of the Δθ curve**, measured as the RMS second difference of the mean curve:

  | Column | One fixed CSV frame | New frame per seed |
  |---|---|---|
  | cRF-only, steady state | 2.01° | 1.09° |
  | cRF and surround, during adaptation | 1.63° | 0.92° |

- **Error bars grew** (median SEM 0.09° → 0.16° and 0.20° → 0.27°).
- **Consistency across frames.** The mean pairwise correlation of the per-seed shift patterns is 0.86 for cRF-only and 0.53 for cRF and surround.
- **Active gains (> 1e-3), mean ± SD across seeds:**
  - cRF-only: 173.1 ± 2.9 (uniform) and 172.1 ± 3.1 (biased), of 182.
  - Full field: 224.7 ± 11.4 and 219.8 ± 14.6, of 364.

**Verification.**
- *Already verified on the single-frame version*:
  - `tuning_summary` was reimplemented independently and agreed.
  - The offline readout at $g = 0$ matches the closed form to 1e-15.
  - Probe routing matches each ensemble.
  - Seeding is reproducible.
  - $g \ge 0$ holds throughout.
- **$z' < 0$ (validity of the closed form).** With the drawn frames, some offline probes have a slightly negative $z'$ for a few cRF neurons:
  - in 4–7 of 10 seeds per condition;
  - on average 6–44 of 4680 cRF entries per run, and at most 130;
  - with minimum $z' = -0.0075$.

  The CSV frame had none. At the worst such probes in each run, a frozen-gain RK4 settle differs from the closed form by at most 1.1% of the neuron's peak rate. Elsewhere the two agree to 1e-14, and RK4 is converged to 1e-6 (1500 vs 6000 steps). This affects only the steady-state column.
- `tests/test_adapt_ensembles.py` checks that the unstimulated region's $g, v, \mu$ are zeroed.

Skipped: covariance matching $(c-\mu)^2 \approx \theta_t$ and Jacobian stability (no dynamics changed).

## Alternative noise model: Pal et al. (2026) intrinsic circuit noise (`ORGANICS_NOISE=pal`)

Code: `simulation.py` (`V1Dynamics_Surround.set_pal_noise`, `_advance_pal_noise`, `j_of_state`, the
`'pal'` branches of `_derivatives`, `_surround_msg`, `run_simulation`), `analysis/response_tools.py`
(`PAL_NOISE`, `configure_pal_noise`, `reseed_noise`, `selected_noise`). Tests: `tests/test_pal_noise.py`.
Outputs: `results/pal_noise/` (figures, `.npz` + `.json` per script), `results/adapt_ensembles_pal/`,
`results/power_law_pal/`. Commit 12c3952 (runs; 1db8a54 changes only docs/docstring and adds tests).

Purpose: test whether the manuscript's simulation figures (Figs. 1–4) depend on the ad hoc Poisson noise
in the adaptation current $\boldsymbol{j}$ (Eq. noise), by replacing it with the noise model of Pal et al.
(eLife 2026, Appendix 1, Eqs. 72–73) [CITATION NEEDED], transcribed from their paper and code.

### Equations implemented

Synaptic noise on every membrane potential $X \in \{\boldsymbol{y},\boldsymbol{u},\boldsymbol{a},\boldsymbol{v}\}$
(Eq. noise_syn), and rate-proportional noise on every firing rate read downstream (Eq. noise_rate):

$$
\tau_X\frac{d\boldsymbol{X}}{dt} = (\cdots) + \boldsymbol{f}_X,\qquad
d\boldsymbol{f}_X = -\frac{\boldsymbol{f}_X}{\tau_f}dt + \frac{\sigma_f}{\sqrt{\tau_f}}d\boldsymbol{W},
\qquad
\widehat{\boldsymbol{x}^+} = \lfloor \boldsymbol{x}^+ + \boldsymbol{r}_x\rfloor,\quad
d\boldsymbol{r}_x = -\frac{\boldsymbol{r}_x}{\tau_r}dt + \sigma_r\sqrt{\frac{\boldsymbol{x}^+}{\tau_r}}\,d\boldsymbol{W},
$$

so $\operatorname{Var} f = \sigma_f^2/2$ and $\operatorname{Var} r_x = \sigma_r^2 x^+/2$; $\boldsymbol{j} = \boldsymbol{W}_{yv}^\top\sqrt{\widehat{\boldsymbol{y}^+}}$.
No other change to Eqs. dy–dmu. Target as for the Poisson model:
$\theta_{t,k} = \boldsymbol{w}_k^\top\boldsymbol{\Sigma}_\text{target}\boldsymbol{w}_k + \lambda\delta_k$, with $\delta_k$ re-measured for this
noise (variance over time of $j_k$, cRF, $g = 0$, 13 single-RF gratings at $c = 0.8$, 100 ms settle + 400 ms
measure each, noise seed 1). Mapping choices and the omitted Gaussian-rectified factor: `docs/equations.md`,
note 9.

### Parameters

| Parameter | Value | Source |
|---|---|---|
| $\sigma_f$, $\tau_f$ | 0.01, 1 ms | Pal et al., Appendix 1–table 3; `configs/config.yaml` |
| $\sigma_r$, $\tau_r$ | 0.001, 1 ms | `noise_firing_rate`, `tau_x` in their code |
| $\lambda$ (`theta_offset_scale`) | 0.625 | unchanged from the Poisson model |
| $\boldsymbol{\delta}$ (CSV frame) | mean $4.79\times10^{-4}$ (range 4.41–5.37 $\times10^{-4}$) | measured; Poisson model: 0.0172 |
| Seeds | noise 0 (runs), 1 (calibration of $\boldsymbol\delta$); per-seed $s$ in Fig. 3 | |
| Everything else | as in the Poisson runs (same scripts, targets, protocols, $\Delta t$) | |

$\lambda\boldsymbol\delta$ is 7% of mean $\theta_t$ with the `mid_c` target (Figs. 1, 4) and 32% with `low_c`
(Figs. 2, 3); for the Poisson model it was 71% and 94%.

### Integration

Fixed-step RK4, $\Delta t = 0.1$ ms; $\boldsymbol f$, $\boldsymbol r$ and the stimulus are held within each step,
and $\boldsymbol f$, $\boldsymbol r$ are advanced between steps with the exact OU update ($\boldsymbol r$'s amplitude at the
end-of-step rate). Gain clamp after each step. Probes are noise-free closed-form fixed points with
gains frozen, as before.

### Verification (model-verifier, `tests/test_pal_noise.py`, 17 tests pass)

- Right-hand side matches an independent per-neuron implementation to $10^{-11}$ (surround delay 0 and
  0.5 ms, uniform and random block-structured $\boldsymbol N$, clipped noisy rates); $\sigma_f = \sigma_r = 0$
  is bit-identical to the noise-free model; the noise-free and Poisson paths are bit-identical to the
  code before this change.
- OU statistics: $\operatorname{Var} f/(\sigma_f^2/2) = 0.998 \pm 0.002$, autocorrelation within 0.001 of
  $e^{-s/\tau_f}$; $\operatorname{Var} r/(\sigma_r^2 x^+/2) = 0.998 \pm 0.002$.
- Linearized (Lyapunov) covariance of the fast subsystem ($\boldsymbol y,\boldsymbol u,\boldsymbol a,\boldsymbol v$, $g = 0$ frozen,
  augmented with $\boldsymbol f$ as in Pal et al.) vs. simulation: $\operatorname{Var} y$ sim/theory
  $1.005 \pm 0.006$ ($\Delta t = 0.1$ ms, 20 s), $0.997 \pm 0.009$ ($\Delta t = 0.05$ ms); $u$ 1.000, $a$ 1.002.
  The Jacobian is stable (slowest mode 10 ms, fastest 0.23 ms). Bias from holding $\boldsymbol f$ per step:
  +0.13% at 0.1 ms, $O(\Delta t^2)$.
- $g \ge 0$ at every step; chunked runs and reseeding reproduce runs bit-for-bit; the $\boldsymbol\theta_t$ offset
  matches an independent recomputation to $4\times10^{-16}$.
- Not verified: the rate noise against linear theory (multiplicative); the representative-copy
  approximation for the surround's $u, a, v$ under noise.

### Gain adaptation under this noise (check 4 of CLAUDE.md, partial)

Single cRF adaptor (90°, $c = 1$, `low_c` target, 10 s, CSV frame): mean $g$ 0.042 (1 s), 0.057 (5 s), 0.061
(10 s); 161/182 gains positive; $\langle(j-\mu)^2\rangle/\theta_t$ over 5–10 s, median over positive gains, 1.69
(not 1): the gains have not converged and are still rising. With `mid_c`, 2 s: ratio 2.14.
Fig. 2 protocol (`low_c`, 40 s): cRF adaptor, mean $g_\text{cRF}$ 0.027, 0.056, 0.082 at 0.4, 4, 40 s,
still rising; the surround, which saw only the flat baseline, also adapts (mean $g$ 0.016, 104/182
positive at 40 s), whereas under Poisson noise its gains drift to 0. Full-field adaptor: gains rise to
4 s (mean 0.021) then fall (0.0065, 44/182 positive at 40 s).
Interpretation (flagged, not tested): additive membrane noise is not rate-proportional, so its variance
in $\boldsymbol j$ is nearly stimulus-independent, and adaptation lowers $u^+$, which amplifies membrane noise
in $\boldsymbol y$ (effective gain $\sim 1/u^+$); the feedback through $\boldsymbol v$ ($\tau_v = 10$ ms) is too slow to suppress
noise with a 1-ms correlation time. So the noise can hold gains above 0 wherever it exceeds $\theta_t$,
whatever the stimulus.

### Results (single noise seed except Fig. 3)

| | Poisson (manuscript) | Pal et al. noise |
|---|---|---|
| Fig. 1: cRF rate at $c = 1$ rel. unadapted, cRF / surround / both adapted | 0.18 / 1.80 / 0.99 | 0.23 / 1.82 / 0.98 |
| Fig. 1: flank shift, surround / cRF adaptor | +4.15° / −3.97° | +3.88° / −3.25° |
| Fig. 1: active gains (cRF / surround / both) | 118 / 62 / 39 | 107 / 77 / 65 |
| Fig. 2: flank shift, cRF adaptor, 0.4 / 4 / 40 s | repulsion growing with duration | +3.41 / +4.85 / +3.34° (repulsion) |
| Fig. 2: flank shift, full-field adaptor, 0.4 / 4 / 40 s | suppression, then attraction | −1.16 / −2.70 / −1.50° (attraction) |
| Fig. 3: adaptor-preferring neuron at adaptor, small / large (n = 10) | 0.914 ± 0.013 / 0.887 ± 0.014 | 0.944 ± 0.010 / 0.910 ± 0.020 |
| Fig. 3: largest repulsion, small adaptor | up to 2.5° (manuscript text) | 1.84 ± 0.07° (pref −28°), 1.78 ± 0.15° (+28°) |
| Fig. 3: active gains, small / large | 173 / 225 (uniform) | 182 / 364 (all) |
| Fig. 4b: power law, all points | B = −0.145, $R^2$ = 0.853 | B = −0.137, $R^2$ = 0.803 |
| Fig. 4b: $\lvert\log_{10}$ ratio$\rvert \le 1$ | B = −0.166, $R^2$ = 0.766 | B = −0.148, $R^2$ = 0.493 |

Fig. 4c (firing-rate homeostasis) is noise-free and unchanged (B = −0.227, $R^2$ = 0.903).
Fig. 2 differs from the manuscript text in two places: under the cRF adaptor the repulsion peaks at
4 s and falls at 40 s (suppression keeps deepening), and under the full-field adaptor attraction is
already present at 0.4 s rather than only suppression. Negative $z'$ entries (Fig. 3 offline
probes): mean 8–37, max 114 of 4680 per run, min $z' = -0.0047$ (Poisson: 6–44, 130, −0.0075).

## Symmetric cRF $\leftrightarrow$ surround conduction delay (December 2026)

Code: `simulation.py` (`V1Dynamics_Surround(symmetric_delay=True)`, `set_surround_delay`, `_cRF_msg`,
`_delay_msgs`, the delayed branches of `_derivatives` and `run_simulation`), `simulation_variants.py`
(same option), `analysis/response_tools.py` (`SURROUND_DELAY`, `start_surround_delay`,
`settled_surround_msg`). Tests: `tests/test_surround_delay.py`; delayed cases in `tests/test_pal_noise.py`
and `tests/test_simulation_variants.py`. Commits ce01c98 (model, tests), 418ece4 (scripts, equations.md).

### Equations implemented

Eq. du with the two cross terms of the normalization pool delayed by $\Delta$ (Eq. du_delay in
`docs/equations.md`). With $\boldsymbol{q} = \boldsymbol{y}^+\odot(\boldsymbol{u}^+)^2$, cRF set $C$, surround sets $S$:

$$
\tau_u \frac{du_i}{dt} = -u_i + \left(\frac{\sigma}{2}\right)^2 + \sum_{m \in C} N_{im}\, q_m(t) + \sum_{m \in S} N_{im}\, q_m(t-\Delta),\quad i\in C;
\qquad
\tau_u \frac{du_i}{dt} = -u_i + \left(\frac{\sigma}{2}\right)^2 + \sum_{m \in S} N_{im}\, q_m(t) + \sum_{m \in C} N_{im}\, q_m(t-\Delta),\quad i\in S.
$$

Previously only the first cross term was delayed (one-way; `symmetric_delay=False` reproduces it bit for
bit). Pooling within the cRF and among the surround sets is instantaneous. The delay leaves the fixed point
(Eq. y_steady) unchanged.

### Parameters

| Parameter | Value |
|---|---|
| $\Delta$ (`response_tools.SURROUND_DELAY`) | 40 ms, in every adaptation simulation (Figs. 1–4 and supplementary) |
| $n_\text{lag} = \Delta/dt$ | 400 steps at $dt = 0.1$ ms |
| Baseline before $t = \Delta$ | both cross messages of the blank-screen steady state ($g = 0$, 500 ms settle, no delay), although the adaptation runs themselves start from $y = u = a = 0$ (inconsistent for the first 40 ms; inherited from Figs. 2–3); 0 in the probe phase of `fixed_point_analysis.py` and the `power_law_equalization.py` circuit check |

### Numerical method

Fixed-step RK4, $dt = 0.1$ ms. The delayed messages are sampled once per step from the state after step
$t-n_\text{lag}$ and held across the four RK4 stages (first order in $dt$ for the delayed terms; same scheme as
the earlier one-way delay). Runs split into chunks continue the delay line
(`run_simulation(surround_msg_baseline='continue')`), bit-identical to one long run. The noise
calibrations (`noise_theta_offset`) and the baseline settle run without the delay, before it is set.

### Verification

- Delay 0, and the one-way delay: all outputs bit-identical to the code before this change (noise-free,
  Poisson and Pal et al. noise).
- Right-hand side vs two independent per-neuron references (symmetric and one-way, random states of both
  signs, non-uniform $\boldsymbol{N}$): agreement to $10^{-11}$ (`test_pal_noise.py`) and $10^{-12}$
  (`test_simulation_variants.py`, all 64 equation-option combinations).
- Whole delayed runs (gains adapting, clamp active) vs the independent batched implementation in
  `simulation_variants.py`: agreement to $10^{-11}$; the comparison fails (error $4\times10^{-2}$) if the
  two use different delay modes, so it resolves the symmetric/one-way difference.
- Causality: after a cRF-only onset from the blank steady state, the surround's $u$ is unchanged to
  $10^{-10}$ for exactly $n_\text{lag}$ steps (one-way: moves at step 0); mirror case for a surround-only onset.
- Fixed point with gains frozen: delayed and undelayed runs agree to $5\times10^{-15}$ after 600 ms.
- Test suite: 3 failures, all pre-existing and unrelated (listed in CLAUDE.md).
- Independent model-verifier (`tests/test_surround_delay_verifier.py`, 18 tests, own per-neuron RHS and own
  RK4 loop with full $\boldsymbol{q}$ history buffers): RHS to $4\times10^{-16}$ ($N_\text{sets}$ 3 and 6,
  non-uniform $\boldsymbol{N}$); whole runs with adapting, clamped gains to $9\times10^{-15}$ at
  $\Delta$ = 1, 2.5, 4 ms (both modes); $g \ge 0$ at every step; shifting $n_\text{lag}$ by $\pm 1$ in the
  reference is detected. The effective lag of the per-step sampling is $(n_\text{lag} - \tfrac12)\,dt$ =
  39.95 ms. No $dt$-convergence test of the delayed terms was run.
- Stability at $\Delta$ = 40 ms (full model, gains frozen at 0 and 0.02, full-field and cRF-only
  gratings, ±10% perturbation of $y, u, a$): perturbations decay to roundoff within 0.5–1 s. No
  sustained oscillation, but the decay is about 4 times slower than without the delay (envelope rate
  0.043–0.056/ms, time constant about 20 ms, vs 0.2/ms = $1/\tau_u$), with echoes about $\Delta$ apart,
  each 10–50 times smaller than the last (full field, $g = 0$: $4.5\times10^{-2}$ at 42 ms,
  $3.3\times10^{-3}$ at 83 ms, $1.8\times10^{-4}$ at 123 ms). With 30-ms presentations the pool therefore
  does not settle between stimulus changes.
- Gain adaptation (3 s uniform ensemble, $\tau_g$ = 100 ms, $\tau_\mu$ = 400 ms, informative only):
  median $\langle(c-\mu)^2\rangle/\theta_t$ over positive gains 0.85 (cRF) and 0.88 (surround) with the
  delay vs 0.86 without. The shortfall is fully accounted for by gains still decreasing at the end of the
  run, $\tau_g\,\Delta g/T$, so the run is not converged rather than wrong. Gains are larger with the delay
  (mean 0.014 vs 0.011).


### Results: Figs. 1 and 2 with the symmetric 40 ms delay (default Poisson noise)

Commit 3d46ead, noise seed 0, one run each (no uncertainty across seeds). Outputs:
`results/delay_sym/fig{1,2}/` (figures, `.npz` + `.json`). Baselines rerun with the pre-change code
(7f0dadb): Fig. 1 without a delay, as before; Fig. 2 with the one-way 40 ms delay. The Fig. 1 baseline
reproduces the manuscript's flank shifts (+4.15° / −3.97°).

| Fig. 1 quantity | Symmetric 40 ms | Before (no delay) |
|---|---|---|
| Flank shift, surround adaptor / cRF adaptor | +4.17° / −4.12° | +4.15° / −3.97° |
| cRF rate at $c = 1$ relative to unadapted: cRF / surround / both adapted | 0.182 / 1.775 / 0.962 | 0.179 / 1.801 / 0.992 |
| Active cRF gains (> $10^{-3}$): cRF / surround / both adapted | 114 / 60 / 42 of 182 | 118 / 62 / 39 |

| Fig. 2 flank shift at 0.4 / 4 / 40 s | Symmetric 40 ms | Before (one-way 40 ms) |
|---|---|---|
| cRF-only adaptor | +3.44 / +5.13 / +4.24° | +3.36 / +4.94 / +4.51° |
| Full-field adaptor | −1.42 / −3.55 / −4.02° | −1.08 / −3.11 / −3.84° |

The symmetric delay changes these quantities by at most 0.45° and 0.03 in relative rate; every
qualitative result is unchanged (repulsion after small adaptors, attraction after full-field ones,
surround facilitation). In both versions the cRF-only shift is non-monotonic in duration (largest at 4 s).
