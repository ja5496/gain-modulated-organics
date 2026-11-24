# How normalization bends a power law of adaptation

Script: `analysis/power_law_normalization.py`. Figures: `figures/fig_power_law_normalization.py`
(Part A), `figures/fig_power_law_targets.py` (Part B). Outputs: `results/power_law_normalization/`.
Companion analysis of the first-order (rate-equalization) rule: `docs/power_law_equalization.md`.

## Questions

1. Can the breakdown of the power law at extreme probability ratios be shown explicitly and
   analytically once normalization is included?
2. If a normative rule imposes the power law exactly and the responses are then normalized, what
   does the power law look like before and after?
3. Can the gain-modulated circuit implement such a rule, and what marginal-variance targets
   $\boldsymbol{\theta_t}$ would it need?

## Answers in brief

**1. Yes, exactly, and the breakdown depends on what fills the normalization pool.**

With the model's all-ones pool, the magnitude of the cRF population response after normalization is
a fixed function of the adapted drive magnitude $A = \|z'_\text{cRF}\|$, whatever the adaptation:

$$
R = \frac{A}{\sqrt{\sigma^2 + B + MA^2}}.
$$

- $M$ counts the receptive fields carrying an identically adapted drive.
- $B$ is everything else in the pool. For example, an unadapted surround driven by a large probe
  contributes $B = 5A_0^2$.

A power law $A = Cp^\beta$ therefore becomes a closed-form curve. Its local exponent is
$\beta/[1 + (p_c/p)^{2|\beta|}]$, with $p_c = (C\sqrt M/\sigma_\text{eff})^{1/|\beta|}$ and
$\sigma_\text{eff}^2 = \sigma^2 + B$. The power law survives for common stimuli and flattens for rare
ones.

**Important for Fig. 4.** In the manuscript's protocol (`power_law.py`: adapt with small
stimuli, probe with large ones), the unadapted surround dominates the pool:
$B = 5A_0^2 \approx 24\sigma^2$. This makes normalization nearly a constant divisor for the cRF, and
an exact power law passes through almost unchanged.

**2. Before vs after.** Manuscript environments, $\beta = -0.31$, rarest probe unadapted. Before
normalization the power law is exact ($R^2 = 1$). After:

| case | $\beta$ ($\lvert x\rvert\le1$) | $R^2$ ($\lvert x\rvert\le1$) | $\beta$ (full) | $R^2$ (full) |
|---|---|---|---|---|
| small stimulus, adapted and probed in the cRF ($M=1$) | −0.21 | 0.994 | −0.17 | 0.964 |
| large stimulus, all sets adapted ($M=6$) | −0.09 | 0.968 | −0.06 | 0.897 |
| **manuscript protocol: adapt small, probe large** | −0.304 | 1.000 | −0.297 | 1.000 |

When adapted responses dominate the pool, the bent region spans
$\log_{10}(\sqrt M A_0/\sigma_\text{eff})/|\beta|$ decades at the rare end. It grows with contrast and
with the size of the *adapted* region.

**3. Only partly.**
- **Labeled lines.** The circuit can hold the normative state exactly. The required variance
  targets are $\theta_i = p_i(1-p_i)R_i^2$. They depend on the environment:
  - $\propto p_i^{1+2\beta}$ for common stimuli
  - $\to p_i/M$ for rare ones

  A fixed, homeostatic target instead implements $\beta = -1/2$ (variance) or $-1$ (mean) *after*
  normalization.
- **The model's broad tuning.** Adaptation can only suppress ($g \ge 0 \Rightarrow T \preceq I$). It
  then cannot sharpen the suppression profile beyond the tuning width:
  - In the narrow environment A, the best valid circuit state misses the normative magnitudes by
    0.146 (rms, $\ln A$).
  - The best suppression-only map, ignoring $z' \ge 0$, misses by 0.111.
  - An unconstrained linear map reaches 0.009, but only by amplifying near-null drive directions
    about 16-fold.
- **Targets.** The targets that make the best reachable state an equilibrium differ strongly from
  both your current uniform targets and the "idealized" normative ones.

## Part A — normative power law, then normalization

### Lemma

**Statement.** Assume Eq. y_steady with $W_{yy} = I$, $\beta_\text{input} = 1/2$, and $N$ all ones
over all sets. Let $z'$ be the adapted drive, with $z' \ge 0$ so that nothing is rectified. Then

$$
\|y_\text{cRF}\| = \frac{A}{\sqrt{\sigma^2 + B + MA^2}},
$$

where:
- $A = \|z'_\text{cRF}\|$
- $M$ sets (cRF included) have drive of magnitude $A$. They need equal magnitude, not identical drive.
- $B$ is the sum of $\|z'_k\|^2$ over all other sets.

**Interpretation.** Normalization acts on the population magnitude as a Naka–Rushton function with
exponent 2 and ceiling $1/\sqrt M$, independently of the response's shape across neurons.

**Checks.**
- Matches the model's offline fixed point to $4\times10^{-16}$ for $M = 1$, $M = 6$ and the
  manuscript protocol.
- That offline fixed point equals a direct integration of the fast subsystem for $z' \ge 0$ (first
  review: $7\times10^{-16}$).
- **If $z'$ has negative components, the lemma fails.** The true rectified response can differ
  substantially (40–54% for the unconstrained circuit fits below).

**Measuring $\|\lfloor y\rfloor^2\|$.** That is what `power_law.py` measures. For a rule that scales
each stimulus's drive, $\|y^2\| = R^2\|z^2\|/\|z\|^2$, so the exponent and the correction both double.
**A fitted $\beta = -0.31$ on $\|\lfloor y\rfloor^2\|$ corresponds to $\beta = -0.155$ on
$\|y\|$.** Compare like with like.

### Normative rule and its normalized form

**The rule.** The pre-normalization magnitude is set to $A(s) = C\,p(s)^\beta$, with $\beta < 0$, by
scaling each stimulus's drive. Adaptation only suppresses, so $A \le A_0 = \|z\|$. We take $C$ so that
the rarest probe is exactly unadapted: $C = A_0 p_\text{min}^{|\beta|}$. Model values:
$A_0 = 0.327$ at contrast 0.8, $\sigma = 0.15$.

**Exact consequences.** With $x = \log_{10} p_X/p_Y$:

$$
\log_{10}\frac{R_X}{R_Y} = \beta x - \frac12\log_{10}\frac{1 + (p_c/p_X)^{2|\beta|}}{1 + (p_c/p_Y)^{2|\beta|}},
\qquad
\beta_\text{eff}(p) = \frac{\beta}{1 + (p_c/p)^{2|\beta|}},
\qquad p_c = \Big(\frac{C\sqrt M}{\sigma_\text{eff}}\Big)^{1/|\beta|}.
$$

This assumes $B$ is the same for every probe. That holds here, since $A_0$ is constant over
orientation.

What the formulas show:

1. **Local exponent.** $\beta_\text{eff}/\beta$ is a universal sigmoid in $\log(p/p_c)$ (Fig. A b):
   - 1 for $p \gg p_c$
   - 1/2 at $p_c$
   - 0 for $p \ll p_c$
2. **The ratio is not a function of $x$ alone.** The correction depends on $p_X$ and $p_Y$
   separately, so pairs at the same $x$ fall at different heights. This produces both curvature and
   scatter, and $R^2$ falls as the fit range widens (Fig. A e).
3. **Bounded log ratio.** $R < 1/\sqrt M$, so $\log_{10}(R_X/R_Y) < -\frac12\log_{10}(MR_Y^2)$, while $x$
   is unbounded.
4. **Size of the bent region.** It is $\log_{10}(p_c/p_\text{min}) = \log_{10}(\sqrt M A_0/\sigma_\text{eff})/|\beta|$
   decades. Holding $p_\text{min}$ fixed, so that the rarest probe is unadapted at every contrast
   (a convention), gives at $\beta = -0.31$:

   | contrast | 0.1 | 0.2 | 0.4 | 0.8 | 1.0 |
   |---|---|---|---|---|---|
   | $M = 1$ | −1.82 | −0.85 | +0.12 | +1.09 | +1.40 |
   | $M = 6$ | −0.57 | +0.40 | +1.37 | +2.35 | +2.66 |
   | adapt small / probe large | −2.04 | −1.49 | −1.24 | −1.16 | −1.15 |

   Negative values mean no bending within the probe range, which spans 2.25 decades.
   - When the adapted responses fill the pool, the bent region grows by $1/|\beta|$ decades per
     decade of contrast and by $0.39/|\beta|$ decades from $M = 1$ to $M = 6$.
   - When an unadapted surround fills the pool, the bent region never appears. Then
     $\sqrt M A_0/\sigma_\text{eff} < 1/\sqrt5$ at any contrast.

**Fits to the manuscript's environments.** Pooled pairs A/B, A/C and B/C; 13 probes; no-intercept
fits as in `power_law.py`. Before normalization every fit is exact.

| $\beta$ | case | $\log_{10}(p_c/p_\text{min})$ | after: $\beta$, $R^2$ ($\lvert x\rvert\le1$) | after: $\beta$, $R^2$ (all 39 points) |
|---|---|---|---|---|
| −0.15 | $M=1$ | +2.25 | −0.060, 0.995 | −0.050, 0.979 |
| −0.15 | $M=6$ | +4.85 | −0.015, 0.988 | −0.012, 0.961 |
| −0.15 | adapt small / probe large | −2.39 | −0.141, 1.000 | −0.138, 1.000 |
| −0.31 | $M=1$ | +1.09 | −0.213, 0.994 | −0.170, 0.964 |
| −0.31 | $M=6$ | +2.35 | −0.087, 0.968 | −0.060, 0.897 |
| −0.31 | adapt small / probe large | −1.16 | −0.304, 1.000 | −0.297, 1.000 |
| −0.40 | $M=1$ | +0.84 | −0.323, 0.996 | −0.260, 0.967 |
| −0.40 | $M=6$ | +1.82 | −0.173, 0.968 | −0.117, 0.884 |
| −0.40 | adapt small / probe large | −0.90 | −0.396, 1.000 | −0.388, 1.000 |

### Consequence for the manuscript's breakdown claim

In the Fig. 4 protocol, the large probe drives five unadapted surround sets. Their contribution to
the pool ($5A_0^2 = 0.53$) dwarfs both $\sigma^2$ (0.0225) and any cRF contribution ($A^2 \le 0.107$).
**Normalization of the cRF then cannot bend a power law imposed on the cRF drive.** The
"normalization bounds responses" mechanism, in this exact form, therefore does not explain the
R² drop from 0.91 to 0.77 that the manuscript reports for that protocol.

Mechanisms that remain candidates:
- **Tuning smoothing**, which limits $R^2$ to about 0.94 under first-order equalization
  (`docs/power_law_equalization.md`).
- **The gain clamp** (pinned gains; see below).
- **Response saturation of the surround-normalized cRF in the covariance rule.** This was not
  analysed here.

The decisive test is cheap to set up but requires a simulation:
1. Re-run `power_law.py` with a normalization-off control.
2. Count pinned gains.
3. Adapt and probe with the same stimulus size.

None of these has been run.

### The same bound holds exactly in the circuit

**Bound on the drive.** For $g \ge 0$, $T = (I + W D(g) W^\top)^{-1}$ has eigenvalues in $(0,1]$, so
$\|Tz\| \le \|z\|$. With 200 random nonnegative gain vectors on the $K = 182$ frame the largest ratio
was $\max\|Tz\|/\|z\| = 0.98$.

**Bound on the response.** $R(A)$ is increasing, so $R(s) \le R_0(s) < 1/\sqrt M$, and

$$
\log_{10}\frac{R_X(s)}{R_Y(s)} \le \log_{10}\frac{R_0(s)}{R_Y(s)}.
$$

**A power law with exponent $\beta$ can span at most $\log_{10}(R_0/R_Y)/|\beta|$ decades of
probability ratio.** This holds for any adaptation rule with $g \ge 0$, but is proven only for
states with $z' \ge 0$.

**How normalization enters.** Normalization sets the level of the ceiling $R_0$. Whether the ceiling
is approached gradually (feedforward picture) or hit abruptly (gain pinning, below) depends on the
adaptation rule.

### "Adapt, then normalize" vs the circuit

In the circuit, gains respond to the *normalized* responses ($c = W_{yv}^\top\lfloor y\rfloor$), so
adaptation partly compensates for saturation.

**Labeled-line example.** With labeled lines and a fixed variance target, the gain settles at
$p(1-p)R^2 = \theta$, so

$$
R = \min\!\big(\sqrt{\theta/(p(1-p))},\ R_0\big).
$$

This is an exact $\beta = -1/2$ power law after normalization, with a kink where the gain pins at 0.
Mean homeostasis gives $\beta = -1$ in the same way.

**The two pictures predict different shapes of breakdown:**
- a smooth roll-off at $p_c$, when adaptation is blind to normalization
- a kink at pinning, when adaptation monitors normalized responses

## Part B — can the circuit implement the normative rule?

### Labeled lines (exact)

**Realizability.** $T = \mathrm{diag}(h)$ with $h_i = Cp_i^\beta/A_0 \le 1$ is reachable and realizes
the rule exactly.

**Equilibrium condition.** It is an equilibrium of Eq. dg iff

$$
\theta_i = p_i(1-p_i)R_i^2 \;\approx\; \tfrac{C^2}{\sigma^2}p_i^{1+2\beta}(1-p_i)\ (p_i \gg p_c),
\qquad \to \tfrac{p_i(1-p_i)}{M}\ (p_i \ll p_c),
$$

checked to $2\times10^{-16}$ (Fig. B a). This also requires:
- the frame contains the axis directions
- the remaining directions stay pinned ($\mathrm{Var}_j \le \theta_j$)
- $\tau_\mu$ is much longer than a presentation. With 30-ms presentations and $\tau_\mu$ = 2 s, the
  running mean biases the variance estimate by about −0.7%.
- responses settle within each presentation

**Targets depend on the environment** unless $\beta = -1/2$ and the responses are unsaturated.

### Broad tuning ($w = 0.75$ rad, $N = 13$, $K = 182$ Mercedes frame)

**Setup.** A fixed linear adaptation gives $A(s)^2 = z(s)^\top T^2 z(s)$. We fit $A(s) = Cp(s)^\beta$
on 104 orientations, measuring the error as rms in $\ln A$:
- **Any symmetric $T$** and **suppression-only $0 \prec T \preceq I$**, with $z'$ unconstrained.
  These are formula-level reference classes.
- **The circuit $T(g)$**, $g \ge 0$, with $z' \ge 0$ enforced by penalty continuation, best of 4
  starts. The fitted state is then a valid fixed point.

| $\beta$ | env. ($A$ range) | any symmetric $T$ | $0\prec T\preceq I$ | circuit (valid) | active gains | max $g$ |
|---|---|---|---|---|---|---|
| −0.15 | A (2.2×) | 0.0023 | 0.034 | 0.040 | 15 | 124 |
| −0.31 | A (5.2×) | 0.0091 | 0.111 | 0.146 | 19 | 409 |
| −0.31 | B (2.0×) | 0.0009 | 0.0026 | 0.012 | 31 | 48 |
| −0.31 | C (1.3×) | <0.0001 | <0.0001 | <0.0001 | 177 | 0.6 |
| −0.50 | A (14×) | 0.026 | 0.259 | 0.339 | 30 | 423 |
| −0.50 | B (3.2×) | 0.0033 | 0.0089 | 0.041 | 44 | 89 |

(Min $z'$ of the valid fits is $\ge -7\times10^{-6}$.)

**What the fits show.**
- **Broad environments (B, C):** the circuit tracks the normative profile closely.
- **Narrow environment (A):** the circuit under-delivers at the rarest orientations ($A/A_0$ peaks
  at about 0.69 instead of 1.0 at 120°; Fig. B c).
- **The unconstrained map is not physical.** Its near-perfect fit works only by amplifying the
  near-null directions of the drive: the drive matrix has singular values 0.29, 0.11, 0.11, and
  then $\le 0.0025$.
- **The obstruction is suppression-only adaptation under broad tuning.**
- **Optimality.** The valid-circuit errors are what the optimizer achieved, i.e. upper bounds on the
  best valid state. An independent fit to the exact rectified fixed point found 0.137–0.141 for
  env A.

### Targets

**(a) Idealized.**

$$
\theta_i = \mathrm{Var}_p[w_i^\top R(s)n(s)] = \mathbb{E}_p[R^2(w_i^\top n)^2] - \mathbb{E}_p[R\,w_i^\top n]^2,
\qquad n = z/\|z\|.
$$

This is the uniform-environment construction reweighted by $p(s)R(s)^2$. It assumes per-stimulus
scaling, which no fixed $T$ produces under broad tuning, **so these are not targets the circuit
can reach**.

**(b) Self-consistent (the answer to "what targets would the circuit need").** These are the marginal
variances of the best valid circuit state $g^*$. They make $g^*$ an equilibrium of Eq. dg for its
active gains. For pinned gains, any target at or above that variance works.

Relative to your current targets (Fig. B d):

| env | ratio range, active gains | log-correlation with the idealized targets |
|---|---|---|
| A | 0.00–0.38 | 0.14 |
| B | 0.00–0.59 | 0.32 |
| C | 0.04–3.1 | 0.85 |

In the narrow environments, realizable targets are thus far from the idealized ones.

**Current targets.** Your current targets ($\mathrm{diag}(W^\top\Sigma W)$ from
`uniform_target_covariance_mid_c.csv`) equal $0.322\times$ the unadapted uniform-environment response
variances along every frame direction (log-correlation 1.000, spread 2.3%). They therefore already
ask for about 3× suppression in a uniform environment.

**Caveats.**
- Whether the circuit's own gain dynamics, given these targets, converge to $g^*$ from $g = 0$ has
  not been tested. An earlier ad hoc prototype with the idealized targets did not converge.
- The fits for env A use large gains (up to about 400), so the dynamics would be stiff.

## Draft text for the manuscript

Use this only after deciding how it fits the Fig. 4 protocol (see "Consequence for the manuscript's
breakdown claim"). As written, it supports a breakdown when *adapted* responses dominate the
normalization pool. It does not support one for adaptation with small stimuli tested with large ones.

> *Why normalization limits the power law.* With a uniform normalization pool, the steady state
> (Eqs. 10–11) makes the magnitude of the population response a fixed function of the magnitude of
> the adapted drive, $\|\boldsymbol y\| = A/\sqrt{\sigma^2 + B + MA^2}$, where $A = \|\boldsymbol z'\|$, $M$ is the
> number of identically adapted receptive fields the stimulus covers and $B$ collects the remaining
> pool. This holds for any adaptation of the drive. Suppose adaptation imposed the power law exactly
> on the drive, $A = C\,p^\beta$. After normalization the local exponent becomes
> $\beta/[1 + (p_c/p)^{2|\beta|}]$, with $p_c = (C\sqrt M/\sqrt{\sigma^2 + B})^{1/|\beta|}$. The power
> law survives for common stimuli but flattens for stimuli rarer than $p_c$, whose weakly adapted
> responses approach the normalization ceiling. Because the correction depends on the two
> probabilities separately rather than on their ratio, it both bends and scatters the log–log
> relation. For the environments of Fig. 4 and adaptation confined to the classical receptive field,
> an exact power law with $\beta = -0.31$ becomes $\beta = -0.21$ ($R^2 = 0.99$) within one decade and
> $\beta = -0.17$ ($R^2 = 0.96$) over two decades. When adaptation and test cover the surround as well,
> it becomes $\beta = -0.09$ ($R^2 = 0.97$) and $\beta = -0.06$ ($R^2 = 0.90$). Because gains are
> nonnegative, adaptation can only suppress, so every adapted response is bounded by the normalized
> unadapted response. A power law with exponent $\beta$ can therefore span at most
> $\log_{10}(R_0/R_\text{min})/|\beta|$ decades of probability ratio, whatever the adaptation rule. The
> bent range, $\log_{10}(\sqrt M A_0/\sqrt{\sigma^2+B})/|\beta|$ decades at the rare end, predicts a
> breakdown that grows with contrast (by $1/|\beta|$ decades per decade) and with the size of the
> adapted region. It vanishes when the unadapted response lies below semi-saturation, or when an
> unadapted surround dominates the normalization pool. Experimentally reported exponents lie in
> $[-0.4, -0.15]$ over $|\log_{10}p_X/p_Y| \le 1$ [CITATION NEEDED].

## Verification

| Check | Result |
|---|---|
| Lemma vs `get_response_offline` ($M = 1$, $6$, protocol with unadapted surround) | $4\times10^{-16}$ |
| Closed-form ratio vs direct | $2\times10^{-16}$ |
| Local exponent vs numerical derivative | $7\times10^{-6}$ (finite-difference error) |
| Circuit bound, 200 random $g \ge 0$ | max ratio 0.98 |
| Labeled-line targets | $2\times10^{-16}$ |
| Idealized target formula | $5\times10^{-13}$ |

**Independent review** (`model-verifier` subagent, its own derivations and code):
- **Formulas:** re-derived the lemma, the closed form, $p_c$ and the bound (with a proof).
- **Numbers:** reproduced all saved numbers ($\le 10^{-6}$).
- **Gradients:** checked the analytic gradients ($2\times10^{-9}$).
- **Problems found, now fixed:**
  - the protocol mismatch
  - circuit fits that violated $z' \ge 0$, so they were not valid states
  - "required targets" that the circuit could not reach

**Not done.** No dynamics were simulated here:
- Stability and convergence of the circuit to the fitted states are untested.
- The manuscript's own simulation has not been re-examined (pinned gains, normalization-off control).
