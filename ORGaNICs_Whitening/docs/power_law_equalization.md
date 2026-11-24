# Power law of adaptation under first-order equalization

Script: `analysis/power_law_equalization.py`. Figure: `figures/fig_power_law_equalization.py`.
Outputs: `results/power_law_equalization/` (`power_law_equalization.npz`; `params.json` with
parameters, git commit, seeds, date and the verification summary).

## Question

The manuscript (Section 2.4, Fig. 4) reports that, under covariance homeostasis, adapted response
magnitudes follow the power law of Eq. 1,

$$
\frac{R_X(s)}{R_Y(s)} = \left[\frac{p_X(s)}{p_Y(s)}\right]^{\beta},
$$

with $\beta = -0.31$ ($R^2 = 0.91$) for $|\log_{10} p_X/p_Y| \le 1$, and a breakdown ($R^2 = 0.77$) over
$[-2, 1]$ that it attributes to normalization bounding the responses. The experimentally reported range
is $\beta \in [-0.4, -0.15]$ [CITATION NEEDED].

Here we ask the same question for the simplest adaptation rule the circuit supports. In that rule,
adaptation equalizes every neuron's time-averaged firing rate at a common target $\theta$. The
question is whether the responses then obey a power law in the stimulus probability, and with what
exponent.

## Short answer

1. **Exactly, but in the wrong variable.** At the equalized state, every unpinned neuron's response
   at its preferred orientation is $r_n(\phi_n) = \theta/\tilde p_n$. Here $\tilde p_n$ is the stimulus
   probability weighted by the neuron's normalized tuning curve. This is the equalization condition
   rewritten, not an independent prediction ($\tilde p$ depends on the adapted gains). Its use is to
   reduce the question to how tuning smooths $p$: the response is a power law with exponent $-1$ in
   $\tilde p$, not $p$.
2. **In $p$ itself the power law is exact only for labeled lines** (non-overlapping tuning). There
   $\beta = -1$ exactly up to the point where the gain clamp $g \ge 0$ pins the neuron. Beyond that
   point the ratio is flat.
3. **With overlapping tuning and weak bias** it is a power law to first order whenever $\log p_X/p_Y$
   is a single orientation harmonic. The exponent has a closed form,
   $\beta_1 = -(b/a)\,k_1^{(a)}(w_1^{(2b)} - \rho\,w_1^{(2)})/(1 - \rho\,k_1^{(a)} w_1^{(2)})$:
   - Tuning overlap sets $|\beta| < 1$.
   - Normalization compresses $|\beta|$ further, through the saturation $\rho = (\theta/\theta_\text{sat})^{2/a}$.
4. **For the manuscript's environments and tuning ($w = 0.75$ rad)**, equalization gives a good
   approximate power law ($R^2 \approx 0.93$–$0.95$ within $|x| \le 1$). The exponent depends on the
   rate definition:
   - Equalizing $\lfloor y\rfloor$: $\beta$ goes from $-0.175$ (strong adaptation) toward $0$ (weak adaptation).
   - Equalizing $\lfloor y\rfloor^2$: $\beta$ goes from $-0.39$ toward $-0.14$.
5. **Breakdown at extreme ratios has three sources here**, and normalization is only one of them:
   - The gain clamp pins rare-stimulus neurons. This is the sharpest effect, and it occurs
     *earlier* without normalization.
   - Normalization saturation compresses large ratios.
   - Tuning smoothing filters out the higher harmonics of $\log p$.

## Setup

**Model.** Eqs. dy–dmu of `docs/equations.md` with the frame replaced by the identity: $W_{yv} = I$,
so $K = N = 13$ and each interneuron reads and feeds back onto one principal neuron (the "first-order
equalization" alternative of Discussion 4.1). With gains frozen, Eqs. z_prime and y_steady give, for
an all-ones normalization pool,

$$
y_n(s) = \frac{h_n z_n(s)}{D(s)}, \qquad D(s) = \sqrt{\sigma^2 + M\sum_m h_m^2 z_m(s)^2}, \qquad
h_n = \frac{1}{1+g_n} \in (0, 1].
$$

$M$ is the number of receptive fields that carry the stimulus and adapt identically:
- $M = 1$: a small stimulus confined to the cRF.
- $M = 6$: a large stimulus covering the cRF and surround.
- $M = 0$: control with the stimulus-dependent part of normalization removed ($D = \sigma$).

The drive $z_n(s)$ is exactly `StimulusGenerator.oriented_drive`: a Gaussian profile of width $w = 0.75$
rad at contrast 0.8, scaled by `max_drive`. $\sigma = 0.15$. Since $z > 0$ and $h > 0$, $z' > 0$ and
$y > 0$ everywhere, so the fixed-point formula is valid (no rectified components).

**Adaptation rule.** With firing rate $r_n = \lfloor y_n\rfloor^a$:

$$
\tau_g \frac{dg_n}{dt} = r_n - \theta, \qquad g_n \leftarrow \max(g_n, 0).
$$

- $a = 1$ is the `first_order` rule of `supplementary/alternative_rules.py`, which uses
  $c = W_{yv}^\top\sqrt{y^+} = \lfloor y\rfloor$.
- $a = 2$ equalizes $y^+ = \lfloor y\rfloor^2$.

The manuscript calls both "firing rates" (Methods 3.2), so both are reported.

**Equalized state.** Gains are slow compared with stimulus presentations ($\tau_g \gg$ 30 ms), so the
adapted state is the equilibrium of the averaged dynamics. That equilibrium is the KKT point of the clamp:

$$
\mathbb{E}_p[r_n] = \theta \ \ (g_n > 0), \qquad \mathbb{E}_p[r_n] \le \theta \ \ (g_n = 0).
$$

**Measurement.** As in `analysis/power_law.py`:
- Gains are frozen at the adapted state, and the circuit is probed at the 13 neuron preferences
  (same contrast as during adaptation).
- The response magnitude is $R_b(s) = \|\lfloor y(s)\rfloor^b\|_2$. We use $b = a$ unless stated.
- The no-intercept log–log fit is pooled over the pairs A/B, A/C and B/C of the manuscript's
  environments (von Mises, folded mod $\pi$):
  - A: peak 30°, $\kappa = 6$
  - B: peak 90°, $\kappa = 3$
  - C: peak 150°, $\kappa = 1.5$

  The fit is done within $|x| \le 1$ and over the full range, where $x = \log_{10} p_X/p_Y$; the
  points span $[-1.88, 0.96]$.

The target is reported as $\theta/m_0$. $m_0$ is the unadapted mean rate in the uniform environment
(per $M$, $a$), and $\theta < m_0$ is required for any adaptation to occur.

## Exact results

### 1. Equalized responses and the tuning-weighted probability

For an unpinned neuron, $\mathbb{E}_p[(h_n z_n/D)^a] = \theta$ gives
$h_n^a = \theta/\mathbb{E}_p[(z_n/D)^a]$. Hence

$$
r_n(s) = \theta\,\frac{\big(z_n(s)/D(s)\big)^a}{\mathbb{E}_p\big[(z_n/D)^a\big]}, \qquad
r_n(\phi_n) = \frac{\theta}{\tilde p_n}, \qquad
\tilde p_n = \mathbb{E}_p\!\left[\left(\frac{y_n(s)}{y_n(\phi_n)}\right)^a\right].
$$

This is exact given Eq. y_steady, but it is the KKT condition rewritten: $\tilde p_n =
\mathbb{E}_p[r_n]/r_n(\phi_n)$. The content is interpretive. $D$, and hence the kernel shape, depends
on all the adapted gains, so $\tilde p$ is not known before solving for the gains. For broad
$p$ and weakly varying $D$ it reduces to $p$ convolved with the normalized tuning curve $f^a$.
$\tilde p_n$ is the probability mass that neuron $n$ "sees" through its normalized tuning curve.
It follows that the preferred-neuron response ratio is exactly $r_X/r_Y = (\tilde p_X/\tilde p_Y)^{-1}$.
Equalization is a power law with exponent $-1$ in the smoothed probability, for every target,
contrast and normalization strength (Fig. b: all points on slope $-1$).

Whether a power law holds in the raw probability $p$ is therefore a question about how
$\log \tilde p_X/\tilde p_Y$ relates to $\log p_X/p_Y$.

### 2. Labeled lines: $\beta = -1$, clipped by the gain clamp

If stimulus $s_i$ drives only neuron $i$ ($z_n(s_i) = z\,\delta_{ni}$), then $\tilde p_i = p_i$ and
$R(s_i) = r_i(s_i)$:

$$
R(s_i) = \min\!\left(\frac{\theta}{p_i},\ r_\text{max}\right), \qquad
r_\text{max} = \left(\frac{z}{\sqrt{\sigma^2 + M z^2}}\right)^a, \qquad
\log\frac{R_X}{R_Y} = -\log\frac{\max(p_X, p^*)}{\max(p_Y, p^*)}, \quad p^* = \frac{\theta}{r_\text{max}}.
$$

This is an exact power law with $\beta = -1$, independent of $\sigma$, $M$, contrast and $a$, for
$p > p^*$. Below $p^*$, the gain is pinned at $g = 0$ and the response saturates at the unadapted,
normalization-bounded rate (Fig. c; numerically exact to $10^{-13}$). Normalization only sets the
level $r_\text{max}$ of the cap. The cap exists because adaptation can only suppress ($g \ge 0$).

### 3. Overlapping tuning, weak bias: closed-form exponent

**Perturbation.** Perturb around the uniform environment, $p = \bar p\,e^{\varepsilon q}$, with
$h_n = \bar h\,e^{\varepsilon\eta_n}$. Linearize the equalization condition and $\log R_b$.
Assume a continuum of neurons (translation invariance) and $\rho$ uniform in $s$. Each orientation
harmonic $m$ of $\log p$ (frequency $2m$) then maps to $\log R_b$ with gain

$$
\beta_m = -\frac{b}{a}\,\frac{k_m^{(a)}\big(w_m^{(2b)} - \rho\,w_m^{(2)}\big)}{1 - \rho\,k_m^{(a)} w_m^{(2)}},
\qquad \rho = \frac{M A}{\sigma^2 + M A} = \left(\frac{\theta}{\theta_\text{sat}}\right)^{2/a}.
$$

**Notation.**
- $k_m^{(a)}$, $w_m^{(2)}$ and $w_m^{(2b)}$ are the normalized $m$-th harmonics
  $\int f^{\gamma}\cos 2mx / \int f^\gamma$ of the drive profile $f$ raised to $\gamma = a$, $2$ and
  $2b$:
  - $k^{(a)}$ is the equalization kernel.
  - $w^{(2)}$ comes from $D$.
  - $w^{(2b)}$ comes from the $\ell_2$ magnitude.
- $A = \sum_m \bar h^2 z_m^2$.
- $\theta_\text{sat} = \langle z^a\rangle/(MS)^{a/2}$, with $S = \sum_m z_m^2$, is the mean rate
  of a fully saturated pool. The closed form for $\rho$ follows from the zeroth-order equalization
  condition.

**Derivation sketch.** The first-order equalization condition is
$a\eta = -K^{(a)} q + aK^{(a)}\mathrm{diag}(\rho) W\eta$, and the response is
$\delta\log R_b = b\,(W^{(2b)} - \rho W)\eta$, where $K$ and $W$ are the kernel operators above.
In Fourier space these give the expression for $\beta_m$.

**Limits.**
- Labeled line ($k = w = 1$): $\beta_m = -1$ for any $\rho$.
- No stimulus-dependent normalization ($\rho = 0$, $a = b$): $\beta_m = -k_m^{(a)} w_m^{(2a)}$, the
  tuning-overlap factor.
- Saturated pool ($\rho \to 1$, $a = b$): $\beta_m \to 0$.

Normalization therefore compresses the exponent of the population magnitude by
$(1-\rho)/(1-\rho\lambda)$, with $\lambda = k^{(a)} w^{(2)}$. How strongly it compresses is set by the
target rate relative to the saturated rate.

**Model values.** For the model's profile ($w = 0.75$ rad, wrapped and truncated Gaussian):

| kernel | $m = 1$ | $m = 2$ | $m = 3$ |
|---|---|---|---|
| $f$ | 0.366 | −0.005 | 0.009 |
| $f^2$ | 0.574 | 0.104 | 0.008 |
| $f^4$ | 0.755 | 0.325 | 0.080 |

So:
- $a = b = 1$: $\beta_1 = -0.210\,(1-\rho)/(1 - 0.210\rho)$.
- $a = b = 2$: $\beta_1 = -0.574\,(0.755 - 0.574\rho)/(1 - 0.330\rho)$, which is $-0.433$ at $\rho = 0$.

Because $k_2^{(1)} \approx 0$, equalized $\lfloor y\rfloor$ responses ignore the second and higher
harmonics of $\log p$.

**Consequences.**
- When $\log p_X/p_Y$ is a single first harmonic (a weakly biased von Mises environment in
  $2\theta$), the response is a power law in $p$ to first order.
- Any higher-harmonic content of $\log p_X/p_Y$ scatters the points off a single line. Narrow
  environments, such as A with $\kappa = 6$, have such content.

The closed form agrees with exact numerics to $2.5\times10^{-4}$, and the discrete-neuron matrix form
agrees to $6\times10^{-8}$, for $M \in \{0,1,6\}$, $(a,b) \in \{(1,1),(2,2),(1,2)\}$ and
$\theta/m_0 \in \{0.1, 0.5, 0.9\}$.

## Manuscript environments (strong bias): exact equalized state

The table gives no-intercept fits pooled over the three pairs ($\theta/m_0 = 0.3$ unless stated).
"Pinned" counts gains at 0 across the 3 environments × 13 neurons.

| Case | $\beta$ ($\lvert x\rvert\le 1$) | $R^2$ | $\beta$ (full) | $R^2$ (full) | pinned |
|---|---|---|---|---|---|
| $M=1$, $a=b=1$ | −0.162 | 0.941 | −0.128 | 0.921 | 0/39 |
| $M=6$, $a=b=1$ | −0.160 | 0.941 | −0.125 | 0.920 | 0/39 |
| $M=0$, $a=b=1$ | −0.175 | 0.940 | −0.141 | 0.929 | 0/39 |
| $M=1$, $a=b=2$ | −0.329 | 0.928 | −0.258 | 0.912 | 0/39 |
| $M=6$, $a=b=2$ | −0.319 | 0.928 | −0.248 | 0.909 | 0/39 |
| $M=1$, $a=1$, $b=2$ (`power_law.py`'s measure) | −0.441 | 0.945 | −0.335 | 0.911 | 0/39 |
| $M=1$, $a=b=1$, $\theta/m_0 = 0.8$ | −0.085 | 0.949 | −0.059 | 0.872 | 0/39 |
| $M=1$, $a=b=1$, $\theta/m_0 = 0.9$ | −0.065 | 0.873 | −0.036 | 0.710 | 4/39 |

**Exponent vs adaptation strength** (Fig. d). For $a = b = 1$, $|\beta|$ is largest for strong
adaptation (0.175 as $\theta \to 0$) and decreases monotonically as $\theta \to m_0$ for $M \ge 1$.
For $M = 0$ it is constant at 0.175 until gains pin, as predicted by $\rho = 0$. The weak-bias theory
captures the trend but overestimates $|\beta|$ by about 20% (−0.198 vs −0.162 at $\theta/m_0 = 0.3$),
because the environments are strongly biased.

**Exponent vs tuning width** (Fig. f; $M = 1$, $\theta/m_0 = 0.3$, $a = 1$ / $a = 2$):

| $w$ (rad) | $\beta$, $a=1$ | $\beta$, $a=2$ |
|---|---|---|
| 0.15 | −0.85 | −0.87 |
| 0.4 | −0.54 | −0.68 |
| 0.6 | −0.28 | −0.47 |
| 0.75 | −0.16 | −0.33 |
| 1.0 | −0.07 | −0.18 |

For $w \lesssim 0.15$, $|\beta|$ falls back to about 0.78 because 8–9 of 39 gains pin (labeled-line
clipping).

**Breakdown at extreme ratios** (Fig. e). With $a = b = 1$, there are three distinct mechanisms:

1. *Tuning smoothing* (always present). Even at strong adaptation and $M = 0$, $R^2$ is 0.94 within
   $|x| \le 1$ and 0.93 over the full range. The equalized response follows $\tilde p$, whose log
   ratio is a low-pass-filtered version of $\log p$ (point 3 above).
2. *Normalization saturation* (no pinned gains). With $M = 1$, the full-range $R^2$ drops from 0.929
   ($\theta \to 0$) to 0.872 ($\theta/m_0 = 0.8$), while $R^2$ within $|x| \le 1$ stays at 0.95.
   With $M = 0$ the full-range $R^2$ stays at 0.929 until gains pin. This is the normalization-induced
   breakdown the manuscript describes: larger $\rho$ compresses large ratios more than small ones.
3. *Gain clamp* (pinned gains). Once rare-stimulus neurons cannot reach $\theta$, their gains pin at 0
   and the ratio flattens; $R^2$ collapses (full range 0.71 at $\theta/m_0 = 0.9$, $M = 1$). Pinning
   starts at:
   - $\theta/m_0 = 0.50$ without stimulus-dependent normalization ($M = 0$)
   - $0.82$ for $M = 1$
   - $0.98$ for $M = 6$

   **So normalization delays the clamp-induced breakdown rather than causing it.**

**Small vs large stimuli.** At equal $\theta/m_0$ the two are nearly identical until pinning. But a
neuron's target $\theta$ is fixed, and large stimuli lower the unadapted rate ($m_0 = 0.099$ vs 0.224).
The same $\theta$ therefore sits closer to saturation for large stimuli, making $\beta$ shallower and
the full-range breakdown stronger:

| $\theta$ | $\beta$ ($\lvert x\rvert\le 1$), $M=1$ | $\beta$ ($\lvert x\rvert\le 1$), $M=6$ | $R^2$ full, $M=1$ | $R^2$ full, $M=6$ |
|---|---|---|---|---|
| 0.05 | −0.168 | −0.132 | 0.925 | 0.904 |
| 0.08 | −0.157 | −0.068 | 0.918 | 0.853 |

This is consistent in direction with the manuscript's second prediction (Discussion 4.3).

## Points to flag

- **The rate definition changes $\beta$ by about 2×.** Equalizing and measuring $\lfloor y\rfloor$
  gives $|\beta| \le 0.175$ (at the edge of the reported range). Using $\lfloor y\rfloor^2$ gives
  $|\beta| \approx 0.3$–$0.39$ (inside it).
  - The manuscript text calls both $\sqrt{y^+}$ and $y^+$ firing rates.
  - `power_law.py` measures $\|\lfloor y\rfloor^2\|$ (`get_response_offline` returns $y^+$), while
    the covariance rule and the first-order rule act on $\lfloor y\rfloor$.
  - Under equalization, that mixed choice ($a = 1$, $b = 2$) gives $\beta = -0.44$, and exactly
    $b/a = 2$ times the consistent exponent in the labeled-line limit.
  - The manuscript's $\beta = -0.31$ (covariance rule) was obtained with the mixed measure, and may
    shift if the measure is changed. This was not tested here.
- **Contrast.** `power_law.py` adapts at contrast 1.0 and probes at 0.8. Here both are 0.8. Not tested.
- **Convergence time.** The slowest mode of the averaged gain dynamics at the equalized state
  (environment A, $\theta/m_0 = 0.3$) has relaxation time:
  - $175\,\tau_g$ for $M = 1$, $a = 1$: 87 s at $\tau_g = 0.5$ s, 350 s at 2 s.
  - $152\,\tau_g$ for $M = 1$, $a = 2$.
  - $892\,\tau_g$ and $1775\,\tau_g$ for $M = 6$, $a = 1$ and $2$.
  - $31\,\tau_g$ for $M = 0$ ($a = 1$), so normalization slows convergence.

  The slowness follows from $\partial r_n/\partial g_n = -r_n h_n$ with small adapted rates and
  $h_n$ (adapted gains here are 2.8–10.6). It grows further for smaller $\theta$. The manuscript's
  4.2 s adaptation protocol would therefore be far from the equalized state under this rule. This
  analysis describes the converged state, which a 4.2-s experiment-like simulation would not reach.
- **Surround baseline.** "Small stimulus" ($M = 1$) here is a single RF. In `power_law.py`'s
  'adapt CRF only' routing, the 5 surround sets also receive a constant baseline (0.15/`max_drive`),
  which adds 0.044 to $D^2$ (about $2\sigma^2$). Folding it into $\sigma$
  ($\sigma_\text{eff} = 0.259$, surround gains at 0) moves $\beta$ ($|x|\le1$) from −0.162 to −0.166,
  with $R^2$ unchanged.
- **Presentation transients.** The full circuit's fixed point equals Eq. y_steady exactly (frozen
  gains, constant stimulus: $10^{-10}$). But after a stimulus switch, residual $v$-feedback from the
  previous stimulus distorts responses for about 30–50 ms, so 30-ms presentations do not fully settle.
  - The 30-ms-averaged rate exceeds the fixed-point rate by +0.9% to +2.0% of $\theta$ (mean over
    neurons, environments A–C).
  - Re-solving with these per-neuron offsets moves $\beta$ ($|x|\le1$) from −0.162 to −0.163.

## Verification

All checks are run by `analysis/power_law_equalization.py`; the numbers are in `params.json`.

| Check | Result |
|---|---|
| Labeled-line formula $R = \min(\theta/p, r_\text{max})$, all $M$, $a$ | max rel. err $1.1\times10^{-13}$ |
| Identity $r_n(\phi_n) = \theta/\tilde p_n$ (a restatement of the KKT condition, so this re-confirms the KKT residual) | max rel. err $1.8\times10^{-13}$ |
| KKT residuals of the equalized state | $\le 1.8\times10^{-13}$ |
| Weak-bias theory: matrix form vs finite-difference numerics; closed form vs matrix | $6\times10^{-8}$; $2.5\times10^{-4}$ |
| Matrix form around a non-uniform reference (environment B) vs finite differences; invariance to $q \to q+1$ | $2\times10^{-11}$; $8\times10^{-17}$ |
| $\rho = (\theta/\theta_\text{sat})^{2/a}$ | max rel. err $10^{-7}$ |
| Stimulus-grid convergence (40 vs 80 points per neuron spacing) | $\beta$ changes by $10^{-6}$ |
| Averaged gain ODE (forward Euler + clamp) from $g = 0$ and random $g_0$ vs solver | max err $1.8\times10^{-9}$ |
| Stability: eigenvalues of $\partial\langle r\rangle/\partial g$ on the free gains | all real parts $< 0$ (max $-5.6\times10^{-4}$) |
| Quasi-static stochastic adaptation from $g = 0$, 150000 presentations of 30 ms (burn-in 100000), seed 20261124, $g \ge 0$ asserted at every step | $\langle g\rangle$ vs $g^*$ within 0.5% for $\tau_g$ = 0.5 s and 2 s; s.d. of $g$ 0.7–1.7% of $g^*$ |
| Full RK4 circuit (`GainRuleDynamics`, $W_{yv} = I$, first-order rule, dt = 0.1 ms, $\tau_g$ = 0.5 s), 3 s per environment from $g^*$, seed 20261125, $g \ge 0$ asserted | mean rate within +0.9% to +1.9% of $\theta$; gain drift < 0.11% |
| Target feasibility | pinned gains reported for every configuration (table and Fig. e) |

**Independent review** (`model-verifier` subagent, its own derivations and code):
- **Formulas:** re-derived the fixed point, the labeled-line result and the weak-bias formula.
- **Equilibrium:** proved that the solver's iteration is a contraction (Jacobian
  $K\,\mathrm{diag}(\rho)W$ with row sums $\le \max\rho < 1$), so the KKT point is unique and the
  iteration converges from any start. It matched the iteration to $10^{-11}$ with an independent root
  solver.
- **Power-law fits:** reproduced the saved fits to 5 decimals on a different grid.
- **Fast subsystem:** confirmed that the fixed point equals a Radau integration of the fast subsystem
  ($7\times10^{-16}$).
- **RK4 step:** confirmed that the RK4 circuit at dt = 0.1 ms matches Radau on the same stimulus
  sequence ($9\times10^{-6}$).
- **Bug found:** a latent bug in the matrix form of the weak-bias theory (missing $-\mathbb{E}_w[q]$
  term; pinned gains treated as free). It did not affect any reported number and is now fixed and
  guarded by the non-uniform-reference check.

The repository's covariance-specific checks (matching $(c-\mu)^2$ to $\theta_t$, the $N = 2$, $K = 3$
covariance test) do not apply to this rule. Its analogue, time-averaged rate = $\theta$ for every
unpinned gain, is the KKT and circuit check above.

## Reproduce

```bash
cd ORGaNICs_Whitening
python analysis/power_law_equalization.py          # ~1 min (about 25 s is the RK4 check)
python figures/fig_power_law_equalization.py
```
