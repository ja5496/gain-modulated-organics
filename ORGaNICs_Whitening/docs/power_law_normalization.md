# How normalization bends a power law of adaptation

Script: `analysis/power_law_normalization.py`. Figures: `figures/fig_power_law_normalization.py`
(Part A), `figures/fig_power_law_targets.py` (Part B). Outputs: `results/power_law_normalization/`.
Companion analysis of the first-order (rate-equalization) rule: `docs/power_law_equalization.md`.

## Questions

1. Can the breakdown of the power law at extreme probability ratios be shown explicitly and
   analytically once normalization is included?
2. If a normative rule imposes the power law exactly and the responses are then normalized, what
   does the power law look like before and after?
3. Can the gain-modulated circuit implement such a rule, and if so, what marginal-variance targets
   $\boldsymbol{\theta_t}$ would it need?

## Answers in brief

1. **Yes, exactly.** With the model's all-ones normalization pool, the population magnitude after
   normalization is a fixed saturating function of the magnitude before it, whatever adaptation did:
   $R = A/\sqrt{\sigma^2 + M A^2}$. A power law $A = C p^\beta$ therefore becomes a closed-form curve:
   - Its local exponent is $\beta/[1 + (p_c/p)^{2|\beta|}]$. This equals $\beta$ for common stimuli
     and falls to 0 for rare ones.
   - The crossover is at $p_c = (C\sqrt{M}/\sigma)^{1/|\beta|}$.
   - Because the correction depends on $p_X$ and $p_Y$ separately, not only on their ratio, it both
     bends the curve and scatters the pairs. $R^2$ therefore falls as the fit range widens.
2. **Before vs after (manuscript environments, $\beta = -0.31$, rarest probe unadapted).** Before
   normalization the power law is exact ($R^2 = 1$). After normalization:

   | | $\beta$ ($\lvert x\rvert\le 1$) | $R^2$ ($\lvert x\rvert\le 1$) | $\beta$ (full range) | $R^2$ (full range) |
   |---|---|---|---|---|
   | small stimulus ($M = 1$) | −0.21 | 0.994 | −0.17 | 0.964 |
   | large stimulus ($M = 6$) | −0.09 | 0.968 | −0.06 | 0.897 |

   The bent region spans $\log_{10}(\sqrt{M}A_0/\sigma)/|\beta|$ decades at the rare end. It therefore
   grows with contrast and stimulus size, and vanishes at low contrast, where $\sqrt{M}A_0 < \sigma$.
3. **Only partly.**
   - For non-overlapping tuning (labeled lines) the circuit can hold the normative state exactly.
     The required variance targets are $\theta_i = p_i(1-p_i)R_i^2$, which depend on the environment:
     - $\propto p_i^{1+2\beta}$ for common stimuli
     - $\to p_i/M$ for rare ones

     Targets are flat (truly homeostatic) only for $\beta = -1/2$ without saturation.
   - With the model's broad tuning, no suppression-only linear transform ($0 \prec T \preceq I$,
     which is what $g \ge 0$ implies) can produce the normative stimulus-by-stimulus suppression in a
     narrow environment. For environment A the best achievable error is 11–12% (rms in $\ln A$). An
     unconstrained linear map reaches 0.9%, but only with eigenvalues of ±15. The circuit's frame
     adds little beyond the suppression-only limit.
   - The implied targets differ from your current uniform targets by environment-dependent factors
     of about 0.002 to 2.5.

## Part A — normative power law, then normalization

### Lemma (exact for the model)

**Statement.** Let $z'(s)$ be the adapted drive to the cRF for probe $s$, by any mechanism. Let
$M$ identically driven RFs share the all-ones normalization pool, and let the other RFs receive no
drive. Then Eq. y_steady gives $y = z'/\sqrt{\sigma^2 + M\|z'\|^2}$, so

$$
R(s) \equiv \|y_\text{cRF}(s)\| = \frac{A(s)}{\sqrt{\sigma^2 + M A(s)^2}}, \qquad A(s) = \|z'(s)\|.
$$

**Interpretation.** Normalization acts on the population magnitude as a Naka–Rushton function with
exponent 2 and ceiling $1/\sqrt{M}$, independently of the response's shape across neurons.

**Assumptions.**
- $z' \ge 0$, so no component is rectified.
- The quantity measured is $\|y\|$.

If the magnitude is measured as $\|\lfloor y\rfloor^2\|$, as in `power_law.py`, then for a
rule that scales each stimulus's drive, $\|y^2\| = R^2\,\|z^2\|/\|z\|^2$. Both the exponent and the
correction below simply double.

**Check.** The lemma matches the model's own offline fixed point (`get_response_offline`) to
$3\times10^{-16}$.

### Normative rule and its normalized form

**The rule.** A normative rule fixes the pre-normalization magnitude to a power law,
$A(s) = C\,p(s)^\beta$ with $\beta < 0$, by scaling each stimulus's drive. Adaptation only
suppresses, so $A \le A_0 = \|z\|$. We fix $C$ so that the rarest probe is exactly unadapted:
$C = A_0\,p_\text{min}^{|\beta|}$. Model values: $A_0 = 0.327$ at contrast 0.8 and $\sigma = 0.15$.

**Exact consequences.** Define $x = \log_{10} p_X/p_Y$ and $p_c = (C\sqrt{M}/\sigma)^{1/|\beta|}$. Then

$$
\log_{10}\frac{R_X}{R_Y} = \beta x - \frac12\log_{10}\frac{1 + (p_c/p_X)^{2|\beta|}}{1 + (p_c/p_Y)^{2|\beta|}},
\qquad
\beta_\text{eff}(p) = \frac{d\log R}{d\log p} = \beta\,(1 - MR^2) = \frac{\beta}{1 + (p_c/p)^{2|\beta|}}.
$$

What the formulas show:

1. **Local exponent.** $\beta_\text{eff}$ is a universal sigmoid in $\log(p/p_c)$ (Fig. A b):
   - $\beta$ for $p \gg p_c$
   - $\beta/2$ at $p_c$
   - $\to 0$ for $p \ll p_c$

   Normalization flattens the power law for rare stimuli, which have weak adaptation and large
   responses, and leaves it intact for common ones.
2. **The ratio is not a function of $x$ alone.** The correction term depends on $p_X$ and $p_Y$
   individually. Pairs at the same $x$ but different absolute probabilities fall at different
   heights. This produces both curvature and scatter, which no single power law can fit.
3. **Bounded log ratio.** $R < 1/\sqrt{M}$ for every stimulus, so
   $\log_{10}(R_X/R_Y) < -\tfrac12\log_{10}(M R_Y^2)$, while $x$ is unbounded.
4. **Size of the bent region.** With the suppression-only scale,
   $\log_{10}(p_c/p_\text{min}) = \log_{10}(\sqrt{M}A_0/\sigma)/|\beta|$. The bent region therefore:
   - grows with stimulus size ($M$): about $0.39/|\beta|$ more decades for $M = 6$
   - grows with contrast ($A_0 \propto c$): $1/|\beta|$ more decades per decade of contrast
   - is absent when the unadapted response is below semi-saturation ($\sqrt{M}A_0 < \sigma$)

   These are testable predictions (Fig. A f). For $\beta = -0.31$ the bent span, in decades above
   the rarest probe (the probes span 2.25 decades), is:

   | contrast | 0.1 | 0.2 | 0.4 | 0.8 | 1.0 |
   |---|---|---|---|---|---|
   | small stimulus ($M = 1$) | none (−1.82) | none (−0.85) | 0.12 | 1.09 | 1.40 |
   | large stimulus ($M = 6$) | none (−0.57) | 0.40 | 1.37 | 2.35 | 2.66 |

**Fits to the manuscript's environments.** These are pooled, no-intercept fits over the pairs
A/B, A/C and B/C with probes at the 13 neuron preferences, as in `power_law.py`. Before normalization
every fit is exact ($R^2 = 1$).

| $\beta$ | $M$ | $p_c$ | after: $\beta$, $R^2$ ($\lvert x\rvert\le1$) | after: $\beta$, $R^2$ (all, $\lvert x\rvert\le 2$) |
|---|---|---|---|---|
| −0.15 | 1 | 0.95 | −0.060, 0.995 | −0.050, 0.979 |
| −0.15 | 6 | 372 | −0.015, 0.988 | −0.012, 0.961 |
| −0.31 | 1 | 0.065 | −0.213, 0.994 | −0.170, 0.964 |
| −0.31 | 6 | 1.17 | −0.087, 0.968 | −0.060, 0.897 |
| −0.40 | 1 | 0.037 | −0.323, 0.996 | −0.260, 0.967 |
| −0.40 | 6 | 0.35 | −0.173, 0.968 | −0.117, 0.884 |

Two effects of normalization are visible here. It reduces the apparent exponent even within
$|x| \le 1$, and it lowers $R^2$ further as the range widens. Both effects are much stronger for
large stimuli. The decrease of $R^2$ with range is step-like (Fig. A e) because only 39 points exist.

### The same bound holds exactly in the circuit

With $g \ge 0$, $W D(g) W^\top \succeq 0$, so $T = (I + W D(g) W^\top)^{-1}$ has all eigenvalues in
$(0, 1]$. Hence $\|T z\| \le \|z\|$ and $A(s) \le A_0(s)$. Because $A \mapsto A/\sqrt{\sigma^2 + MA^2}$
is increasing, $R(s) \le R_0(s) = A_0/\sqrt{\sigma^2 + MA_0^2} < 1/\sqrt{M}$. With 200 random
nonnegative gain vectors on the K = 182 frame, the largest ratio found was
$\max\|Tz\|/\|z\| = 0.98$.

So for any gains the circuit can reach:

$$
\log_{10}\frac{R_X(s)}{R_Y(s)} \le \log_{10}\frac{R_0(s)}{R_Y(s)}.
$$

**A power law with exponent $\beta$ can therefore extend at most
$\log_{10}(R_0/R_Y)/|\beta|$ decades of probability ratio** before it must fail. This statement does
not depend on the adaptation rule. It needs only suppressive adaptation ($g \ge 0$) and the
normalization-bounded unadapted response.

### Where the circuit differs from "adapt, then normalize"

In the circuit the gains respond to statistics of the *normalized* responses
($c = W_{yv}^\top\lfloor y\rfloor$), not of the drive. Adaptation therefore partly compensates for
saturation instead of being blind to it.

**Labeled-line case** (each stimulus drives one neuron, variance homeostasis with a fixed target
$\theta$). The gain settles where $p(1-p)R^2 = \theta$, giving

$$
R = \min\!\big(\sqrt{\theta/(p(1-p))},\ R_0\big).
$$

This is an exact $\beta = -\tfrac12$ power law *after* normalization, up to the point where the gain
pins at $g = 0$, after which it is flat. The same argument for mean homeostasis gives $\beta = -1$
(`docs/power_law_equalization.md`).

**The two kinds of breakdown therefore differ in shape:**
- a smooth roll-off at $p_c$ (adaptation upstream of, and blind to, normalization)
- a kink where the gain pins (adaptation that monitors normalized responses)

In both cases the ceiling is the normalization-bounded unadapted response. Which form the
manuscript's simulation shows could be checked by counting pinned gains in the `power_law.py` run,
and by a control with the stimulus-dependent part of normalization removed. Neither has been run.

## Part B — can the circuit implement the normative rule?

### Labeled lines (exact)

Take a diagonal $T = \mathrm{diag}(h)$ with $h_i = C p_i^\beta/A_0 \le 1$. This is reachable, and it
realizes the rule exactly. It is an equilibrium of the circuit's variance rule
(Eq. dg, with $\mu$ tracking the mean) iff

$$
\theta_i = p_i(1-p_i)\,R_i^2, \qquad R_i = \frac{Cp_i^\beta}{\sqrt{\sigma^2 + MC^2p_i^{2\beta}}}
\;\Rightarrow\;
\theta_i \approx \frac{C^2}{\sigma^2}\,p_i^{1+2\beta}(1-p_i)\ (p_i \gg p_c), \qquad
\theta_i \to \frac{p_i(1-p_i)}{M}\ (p_i \ll p_c).
$$

This was checked against direct variances to $2\times10^{-16}$ (Fig. B a).

**The targets depend on the stimulus probabilities.** A circuit with fixed, environment-independent
targets therefore implements a different rule. Without saturation it implements $\beta = -1/2$, as
above. For any other exponent, the normative rule needs targets that move with the environment.

### Broad tuning (the model's tuning, $w = 0.75$ rad, $N = 13$)

**What a linear map can do.** A fixed linear adaptation gives
$A(s)^2 = z(s)^\top T^2 z(s)$. We fit $A(s) = Cp(s)^\beta$ on 104 orientations with three classes of
$T$. The constraint $z' \ge 0$ is not imposed, so these errors are lower bounds.

| $\beta$ | env. ($A$ range) | any symmetric $T$ | $0 \prec T \preceq I$ | circuit, $g \ge 0$ | gains $> 0$ | min $z'$ (circuit fit) |
|---|---|---|---|---|---|---|
| −0.31 | A (5.2×) | 0.009 (eig −16.5…15.2) | 0.111 | 0.118 | 13 | −0.068 |
| −0.31 | B (2.0×) | 0.0009 | 0.0026 | 0.0045 | 78 | −0.059 |
| −0.31 | C (1.3×) | <0.0001 | <0.0001 | 0.0001 | 178 | −0.003 |
| −0.50 | A (14×) | 0.026 | 0.259 | 0.268 | 13 | −0.065 |
| −0.15 | A (2.2×) | 0.002 | 0.034 | 0.039 | 13 | −0.051 |

(Error is rms in $\ln A$.)

**What limits the fit.** The obstruction is *suppression-only adaptation combined with broad
tuning*, not the frame:
- The circuit is within about 6% of the best possible suppression-only map.
- Reaching the normative profile in the narrow environment A requires amplifying some
  population directions (eigenvalues ≫ 1), which $g \ge 0$ forbids.

In practice the circuit cannot sharpen the suppression profile beyond the tuning width. It
under-delivers the response at the rarest orientations (Fig. B c: $A/A_0$ reaches 0.75 instead of
1.0 at 120° in A).

**Validity of the fitted states.** All best circuit fits have some $z' < 0$, so Eq. y_steady is not
exact there. They are best fits of the magnitude, not valid circuit states.

### Targets the circuit would need

**Definition.** The targets that would hold the normative responses $y(s) = R(s)\,n(s)$, with
$n = z/\|z\|$, at a variance-rule equilibrium are

$$
\theta_i = \mathrm{Var}_p[w_i^\top y(s)] = \mathbb{E}_p\!\big[R^2 (w_i^\top n)^2\big] - \mathbb{E}_p\!\big[R\, w_i^\top n\big]^2 .
$$

This is the uniform-environment construction with each stimulus reweighted by $p(s)R(s)^2$. Without
saturation that weight is $\propto p^{1+2\beta}$, and with saturation it is $\propto p$.

**Comparison with the current targets.**
- Your current targets, $\mathrm{diag}(W^\top\Sigma_\text{uniform}W)$ from
  `uniform_target_covariance_mid_c.csv`, are exactly proportional to the unadapted
  uniform-environment targets (log-correlation 1.000).
- Relative to those, the normative targets differ by environment-dependent factors (Fig. B d):

  | environment | median ratio | range of ratios |
  |---|---|---|
  | A | 0.21 | 0.002–2.3 |
  | B | 0.27 | 0.01–2.5 |
  | C | 0.31 | 0.07–1.05 |

  The deepest reductions are for frame vectors aligned with the frequent orientations.

**Caveat.** These targets are defined from the exact normative responses, which the circuit cannot
realize in environment A.

## Open points (not established)

- **Whether the circuit reaches the normative responses on its own.** A prototype integrated the
  averaged covariance gain dynamics from $g = 0$ with the normative targets. It did not converge to
  the normative magnitudes:
  - env A stalled at about 34% rms error
  - env B drifted
  - env C matched its targets to 0.1% but with responses 15–17% from the fit

  So targets alone may not determine the state (pinned gains, overcomplete frame). This was a
  quick, ad hoc integration and is not reported as a result.
- **Protocol differences from `power_law.py`.** That script:
  - adapts at contrast 1.0 and probes at 0.8
  - adapts with small stimuli and probes with large ones (here $M$ is the same for both)
  - routes a constant surround baseline (which acts like a larger $\sigma$)

  None of these change the lemma. All of them change $p_c$.

## Draft text for the manuscript

*Breakdown of the power law (Results or Supplementary Note).* To see why the power law must fail at
extreme probability ratios, note that with a uniform normalization pool the steady state
(Eqs. 10–11) fixes the magnitude of the population response as a function of the magnitude of the
adapted drive alone: $\|\boldsymbol y\| = A/\sqrt{\sigma^2 + MA^2}$, where $A = \|\boldsymbol z'\|$ and
$M$ is the number of receptive fields the stimulus covers. This holds for any adaptation of the
drive. Suppose adaptation imposed the power law exactly on the drive, $A = C\,p^\beta$. After
normalization the local exponent becomes $\beta/[1 + (p_c/p)^{2|\beta|}]$, with
$p_c = (C\sqrt{M}/\sigma)^{1/|\beta|}$. The power law therefore survives for common stimuli but
flattens for stimuli rarer than $p_c$, whose weakly adapted responses approach the normalization
ceiling $1/\sqrt{M}$. Because this correction depends on the two probabilities separately, not only
on their ratio, it both bends and scatters the log–log relation. For the environments of Fig. 4 an
exact power law with $\beta = -0.31$ becomes $\beta = -0.21$ ($R^2 = 0.99$) within one decade and
$\beta = -0.17$ ($R^2 = 0.96$) over two decades for small stimuli. For large stimuli it becomes
$\beta = -0.09$ ($R^2 = 0.97$) and $-0.06$ ($R^2 = 0.90$). More generally, gains are nonnegative,
so adaptation can only suppress; every adapted response is then bounded by the normalized unadapted
response, $R \le R_0 < 1/\sqrt{M}$. A power law with exponent $\beta$ can therefore span at most
$\log_{10}(R_0/R_\text{min})/|\beta|$ decades of probability ratio, whatever the adaptation rule.
The extent of the breakdown, $\log_{10}(\sqrt{M}A_0/\sigma)/|\beta|$ decades at the rare end, makes
two testable predictions. The breakdown should grow with stimulus size and with contrast, by
$1/|\beta|$ decades per decade of contrast, and it should disappear for stimuli whose unadapted
response lies below the semi-saturation point. The experimentally reported exponents lie in
$[-0.4, -0.15]$ over $|\log_{10}p_X/p_Y| \le 1$ [CITATION NEEDED].

Before using this text, decide which form of breakdown the manuscript's own simulation shows: the
smooth roll-off, or gain pinning (see "Where the circuit differs" above).

## Verification

| Check | Result |
|---|---|
| Lemma vs `get_response_offline` (M = 1, 6; random per-stimulus scalings) | $3\times10^{-16}$ |
| Closed-form log ratio vs direct evaluation | $2\times10^{-16}$ |
| Local-exponent formula vs numerical derivative | $7\times10^{-6}$ (finite-difference error) |
| Circuit bound $\|T(g)z\| \le \|z\|$, 200 random $g \ge 0$ | max ratio 0.98 |
| Labeled-line targets vs direct variance | $2\times10^{-16}$ |
| Target formula (second-moment form) vs direct variance | $5\times10^{-13}$ |
| Independent review (`model-verifier` subagent) | pending |
