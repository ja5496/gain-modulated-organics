# Model equations

This is the source of truth for the model equations. It is transcribed from the manuscript's Methods ("Full Equations" and "Steady State Derivation"). Equation labels (dy, du, da, dv, dg, dmu, y_steady, z_prime, ...) match the manuscript's `\label{eqn:...}` keys; use them in code comments, e.g. `# Eq. dy: recurrent drive`. Citation keys are kept as `[key]`. Eq. dy and its derivation now differ from the manuscript: the gain feedback is gated by $\boldsymbol{u}^+$ (transcription note 7).

Notation: boldface lowercase letters are vectors (one component per neuron), boldface capitals are synaptic weight matrices, and everything else is a constant. $\odot$ is the element-wise (Hadamard) product. Vector quotients such as $\frac{1}{1+\boldsymbol{a}^+}$ are element-wise. $\boldsymbol{D}(\boldsymbol{g})$ is the diagonal matrix with $\boldsymbol{g}$ on its diagonal.

## Variables

| Symbol | Size | Meaning |
|---|---|---|
| $\boldsymbol{y}$ | $N$ | Principal-neuron membrane potentials; $\boldsymbol{y}^+$ are their firing rates |
| $\boldsymbol{u}$ | $N$ | Normalization interneurons (from ORGaNICs) |
| $\boldsymbol{a}$ | $N$ | Normalization interneurons (from ORGaNICs) |
| $\boldsymbol{v}$ | $K$ | "Variance" interneurons (from Duong et al.): low-pass-filtered, gain-scaled projections $\boldsymbol{g}\odot\boldsymbol{c}$ of principal activity along the frame directions, not variance estimates themselves |
| $\boldsymbol{g}$ | $K$ | Interneuron gains |
| $\boldsymbol{\mu}$ | $K$ | Low-pass-filtered (time-averaged) interneuron input current |
| $\boldsymbol{c}$ | $K$ | Input current to $\boldsymbol{v}$: $\boldsymbol{c} = \boldsymbol{W}_{yv}^\top \sqrt{\boldsymbol{y}^+}$ |
| $\boldsymbol{z}$ | $N$ | Input drive to V1: weighted sums of LGN firing rates |
| $\boldsymbol{\theta_t}$ | $K$ | Homeostatic target marginal variances; all ones gives symmetric whitening |

## Parameters

| Symbol | Value / size | Meaning |
|---|---|---|
| $\beta$ | $1/2$ | Input gain (hypothesized more generally to model attention) |
| $\sigma$ | $0.15$ | Semi-saturation constant (adaptation modulates its effective value) |
| $\boldsymbol{W}_{yy}$ | $N\times N$ | Recurrent weights from principal cells to themselves |
| $\boldsymbol{N}$ | $N\times N$ | Normalization weights |
| $\boldsymbol{W}_{yv}$ | $N\times K$ | Weights from principal cells $\boldsymbol{y}$ to variance interneurons $\boldsymbol{v}$. Columns are fixed unit vectors forming an overcomplete frame for $N$ dimensions. |

Time constants:

| $\tau_y$ | $\tau_u$ | $\tau_a$ | $\tau_v$ | $\tau_g$ | $\tau_\mu$ |
|---|---|---|---|---|---|
| 0.2 ms | 15.0 ms | 0.1 ms | 15.0 ms | 2.0 s | 2.0 s |

These are the manuscript's values. `simulation.V1Dynamics_Surround` currently uses $\tau_y = 0.4$ ms, $\tau_u = 5$ ms, $\tau_a = 0.2$ ms, $\tau_v = 10$ ms, $\tau_g = 0.5$ s, $\tau_\mu = 2.0$ s.

## Rectification

The "$+$" superscript means rectify and then raise to an exponent; it estimates firing rates from membrane potentials:

$$
\boldsymbol{x}^+ = \lfloor \boldsymbol{x} \rfloor^{\alpha}, \qquad \alpha = 2,\ \tfrac{1}{2},\ 1 \quad \text{for} \quad \boldsymbol{x} = \boldsymbol{y},\ \boldsymbol{u},\ \boldsymbol{a}
$$

[heeger_oscillatory_2019, heeger_recurrent_2020, carandini_linearity_1997]

So $\sqrt{\boldsymbol{y}^+} = \lfloor \boldsymbol{y} \rfloor$, $(\boldsymbol{u}^+)^2 = \lfloor \boldsymbol{u} \rfloor$ and $\boldsymbol{a}^+ = \lfloor \boldsymbol{a} \rfloor$.

## Dynamics

The principal-cell response is the sum of three things:
- the input drive
- recurrent feedback weighted by the normalization pool
- feedback from the gain-modulated interneurons, also weighted by the normalization pool

**Eq. dy**
$$
\tau_y\frac{d\boldsymbol{y}}{dt} = -\boldsymbol{y} + \beta\,\boldsymbol{z} + \left(\frac{1}{1+\boldsymbol{a}^+}\right)\boldsymbol{W}_{yy}\sqrt{\boldsymbol{y}^+} - \boldsymbol{u}^+\odot\boldsymbol{W}_{yv}\boldsymbol{v}
$$

**Eq. du**
$$
\tau_u \frac{d\boldsymbol{u}}{dt} = -\boldsymbol{u} + \left(\frac{\sigma}{2}\right)^2 + \boldsymbol{N}\left(\boldsymbol{y}^+ \odot (\boldsymbol{u}^+)^{2}\right)
$$

**Eq. du_delay** (cRF $\leftrightarrow$ surround conduction delay; code addition, transcription note 10). Split the principal neurons into the cRF set $C$ and the surround sets $S$, and write $\boldsymbol{q} = \boldsymbol{y}^+ \odot (\boldsymbol{u}^+)^2$ for the pool drive. With delay $\Delta$, each pool reads its own region at time $t$ and the other region at $t - \Delta$:
$$
\tau_u \frac{du_i}{dt} = -u_i + \left(\frac{\sigma}{2}\right)^2 + \sum_{m \in C} N_{im}\, q_m(t) + \sum_{m \in S} N_{im}\, q_m(t-\Delta), \qquad i \in C
$$
$$
\tau_u \frac{du_i}{dt} = -u_i + \left(\frac{\sigma}{2}\right)^2 + \sum_{m \in S} N_{im}\, q_m(t) + \sum_{m \in C} N_{im}\, q_m(t-\Delta), \qquad i \in S
$$
Contributions among the surround sets are not delayed. $\Delta = 0$ is Eq. du. All adaptation simulations use $\Delta = 40$ ms (`response_tools.SURROUND_DELAY`). Before $t = \Delta$ the delayed terms are held at a baseline. The adaptation runs start from the zero state ($\boldsymbol{y} = \boldsymbol{u} = \boldsymbol{a} = 0$) but use the cross terms of the blank-screen steady state as the baseline (`response_tools.start_surround_delay`, the convention Figs. 2 and 3 already used), so for the first $\Delta$ the delayed terms describe a settled network while the circuit itself starts from rest. Runs with nothing else to settle (probe phase of `fixed_point_analysis.py`, the `power_law_equalization.py` circuit check) use 0, the value in the zero state.

**Eq. da**
$$
\tau_a \frac{d\boldsymbol{a}}{dt} = -\boldsymbol{a} + \boldsymbol{u}^+ + \boldsymbol{a}\odot \boldsymbol{u}^+
$$

**Eq. dv**
$$
\tau_v\frac{d\boldsymbol{v}}{dt} = -\boldsymbol{v} + \boldsymbol{g}\odot\boldsymbol{c}
$$

**Eq. dg**
$$
\tau_g\frac{d\boldsymbol{g}}{dt} = (\boldsymbol{c}-\boldsymbol{\mu})^2 - \boldsymbol{\theta_t}
$$

**Eq. dmu**
$$
\tau_\mu \frac{d\boldsymbol{\mu}}{dt} = -\boldsymbol{\mu} + \boldsymbol{c}
$$

where

$$
\boldsymbol{c} = \boldsymbol{W}_{yv}^\top \sqrt{\boldsymbol{y}^+}
$$

**Eq. noise** (code addition, not in the manuscript; transcription note 8). The adaptation interneurons receive Poisson spike-count noise from the principal cells. Time is split into bins of width $\Delta$. At the start $t_b$ of each bin, independently for every principal neuron $i$,

$$
n_i \sim \operatorname{Poisson}\!\left(\frac{\lfloor y_i(t_b)\rfloor}{F}\right), \qquad \eta_i = F\,n_i - \lfloor y_i(t_b)\rfloor ,
$$

so $\mathbb{E}[\eta_i] = 0$ and $\operatorname{Var}[\eta_i] = F\lfloor y_i(t_b)\rfloor$. $\boldsymbol{\eta}$ is held for the whole bin, and $\boldsymbol{c}$ in Eqs. dv, dg and dmu is replaced by

$$
\hat{\boldsymbol{c}} = \boldsymbol{W}_{yv}^\top \left\lfloor \sqrt{\boldsymbol{y}^+} + \boldsymbol{\eta} \right\rfloor .
$$

Eqs. dy, du and da (recurrent drive, normalization pool, leak) read the noise-free $\boldsymbol{y}$. The target is raised to include the noise: $\boldsymbol{\theta_t} = \operatorname{diag}(\boldsymbol{W}_{yv}^\top \boldsymbol{\Sigma}_{target} \boldsymbol{W}_{yv}) + \lambda\,\boldsymbol{\delta}$, where $\delta_k$ is the variance of $\hat c_k$ caused by the noise under the reference ensemble (single-RF gratings at contrast 0.8, uniform over orientation, $\boldsymbol{g} = 0$).

**Eqs. noise_syn and noise_rate** (alternative noise model, code addition, not in the manuscript; transcription note 9). The intrinsic circuit noise of Pal et al. (eLife 2026, Appendix 1 "Noise model", Eqs. 72–73; parameters from their Appendix 1–table 3 and the `configs/config.yaml` of their code). It replaces Eq. noise (it is not added to it) and is selected with `V1Dynamics_Surround.set_pal_noise` (`response_tools.PAL_NOISE`, or `ORGANICS_NOISE=pal` in the figure scripts).

*Synaptic noise (Eq. noise_syn).* Every membrane potential $X \in \{\boldsymbol{y}, \boldsymbol{u}, \boldsymbol{a}, \boldsymbol{v}\}$ receives its own exponentially low-pass-filtered white noise, added to the bracket of its equation:

$$
\tau_X\frac{d\boldsymbol{X}}{dt} = (\text{right-hand side of Eq. dX}) + \boldsymbol{f}_X, \qquad
d\boldsymbol{f}_X = -\frac{\boldsymbol{f}_X}{\tau_f}\,dt + \frac{\sigma_f}{\sqrt{\tau_f}}\,d\boldsymbol{W},
$$

so $\operatorname{Var}[f] = \sigma_f^2/2$ and $\langle f(t) f(t+s)\rangle = (\sigma_f^2/2)\,e^{-|s|/\tau_f}$. $\boldsymbol{g}$ and $\boldsymbol{\mu}$ are not membrane potentials and receive no noise.

*Firing-rate noise (Eq. noise_rate).* Every rate that is read downstream, $\boldsymbol{x}^+ = \lfloor\boldsymbol{x}\rfloor^\alpha$ for $\boldsymbol{x} = \boldsymbol{y}, \boldsymbol{u}, \boldsymbol{a}$ (in Eqs. dy, du, da and in $\boldsymbol{c}$), is replaced by $\widehat{\boldsymbol{x}^+} = \lfloor \boldsymbol{x}^+ + \boldsymbol{r}_x \rfloor$, with

$$
d\boldsymbol{r}_x = -\frac{\boldsymbol{r}_x}{\tau_r}\,dt + \sigma_r\sqrt{\frac{\boldsymbol{x}^+}{\tau_r}}\,d\boldsymbol{W}
\quad\Rightarrow\quad \operatorname{Var}[r_x] = \tfrac{1}{2}\sigma_r^2\,x^+ ,
$$

the rate-proportional variance of Pal et al. *without* their "Gaussian-rectified" factor $1 + 2/(e^{\Delta\tau/\tau_\text{eff}}-1)$. Their code uses $\Delta\tau = 3\tau$ (3 ms), so that factor is at least 1.1 in their model; mapped onto this circuit it is about 1.6 for $\boldsymbol{y}$, 1.0 for $\boldsymbol{a}$ and 5–150 for $\boldsymbol{u}$, depending on how $\Delta\tau$ and $\tau_\text{eff}$ are mapped (ambiguous: $\tau_u \ne \tau_y$ here). It is omitted. At $\sigma_r = 0.001$ the rate noise contributes under 1% of the noise offset $\boldsymbol{\delta}$, so the omission is negligible here (model-verifier, December 2026). So $\boldsymbol{c} = \boldsymbol{W}_{yv}^\top\sqrt{\widehat{\boldsymbol{y}^+}}$. Pal et al. integrate the rates themselves as low-pass variables ($\tau_r\,d\boldsymbol{x}^+/dt = -\boldsymbol{x}^+ + \lfloor\boldsymbol{x}\rfloor^\alpha + \text{noise}$); here the deterministic rates stay instantaneous, as in the rest of the model, and only the noise is filtered.

| $\sigma_f$ | $\tau_f$ | $\sigma_r$ | $\tau_r$ |
|---|---|---|---|
| 0.01 | 1 ms | 0.001 | 1 ms |

The target is raised as for Eq. noise, $\boldsymbol{\theta_t} = \operatorname{diag}(\boldsymbol{W}_{yv}^\top \boldsymbol{\Sigma}_{target} \boldsymbol{W}_{yv}) + \lambda\,\boldsymbol{\delta}$ with $\lambda = 0.625$, where $\boldsymbol{\delta}$ is now the variance of $\boldsymbol{c}$ caused by this noise under the reference ensemble.

### Interpretation

- **Normalization ($\boldsymbol{u}$, $\boldsymbol{a}$), from ORGaNICs [heeger_oscillatory_2019, heeger_recurrent_2020].** Eqs. du and da provide recurrent feedback that keeps the network almost always in a normalized state.
- **Recovering single-layer ORGaNICs.** Set the last term of Eq. dy to zero and ignore Eqs. dv and dg (equivalently, $\boldsymbol{g} = 0$). The fixed point of that reduced system closely approximates standard normalization with $n = 2$ [pal_hierarchical_2025].
- **Adaptation ($\boldsymbol{v}$, $\boldsymbol{g}$), from Duong et al. [duong_adaptive_2023-1, duong_adaptive_2023-2].** $\boldsymbol{v}$ tracks gain-scaled projections of principal activity, $\boldsymbol{g}\odot\boldsymbol{c}$, along the $K$ frame directions (the columns of $\boldsymbol{W}_{yv}$), and $\boldsymbol{W}_{yv}\boldsymbol{v}$ is subtracted from the principal cells (Eq. dy). Subtracting $\boldsymbol{\mu}$ from $\boldsymbol{c}$ and squaring estimates the marginal variance along each direction. Eq. dg then adjusts each gain by comparing that estimate with its homeostatic target $\boldsymbol{\theta_t}$.
- **Each interneuron does three things:**
  1. senses its average synaptic input $\boldsymbol{\mu}$
  2. computes the squared difference between that average and its momentary input
  3. adjusts its gain by comparing the result to the target $\boldsymbol{\theta_t}$
- **High variance gets subtracted.** If variance is high along a column of $\boldsymbol{W}_{yv}$, a scalar multiple of that column is subtracted from the activity.
- **What the gains converge to.** They reach steady state when the marginal variances equal $\boldsymbol{\theta_t}$. Each interneuron may have its own target, so the circuit can approximate any covariance transformation.
- **Gains as Lagrange multipliers.** The gains enforce the target marginal variances along the overcomplete frame. In doing so they constrain the $N(N+1)/2$ degrees of freedom of positive semi-definite $N\times N$ matrices, i.e. the space of all covariance matrices.
- **Fixed frame.** Duong et al. [duong_adaptive_2023-2] also give a slow plasticity rule for $\boldsymbol{W}_{yv}$ that relaxes the overcompleteness requirement. This work uses a fixed frame.

### Modifications to Duong et al. needed for joint normalization and adaptation

1. **Gating the gain feedback by $\boldsymbol{u}^+$ in Eq. dy.** At the fixed point the recurrent term leaves $\frac{\boldsymbol{a}^+}{1+\boldsymbol{a}^+}\boldsymbol{y} = \boldsymbol{u}^+\boldsymbol{y}$ (Eq. sqrt_u), so gating the gain feedback by the same factor scales it with the normalization and keeps the overall response magnitude normalized throughout adaptation; Eq. y_steady3 shows why. The manuscript gates with $\frac{\boldsymbol{a}^+}{1+\boldsymbol{a}^+}$, which equals $\boldsymbol{u}^+$ at the fixed point: same fixed point, different transients.
2. **Explicit mean-centering in Eq. dg.** Duong et al. assume mean-centered inputs [duong_adaptive_2023-1]. Here, mean-centering the inputs themselves would alter the response magnitude and interfere with normalization. So mean-centering happens only inside the gain update: the gains then follow second-order statistics, $(\boldsymbol{z}-\langle\boldsymbol{z}\rangle)^2$, rather than first-order ones, $\boldsymbol{z}^2$.

## Fixed point

The fixed point of the recurrent dynamics is both normalized and covariance-transformed.

**Eq. y_steady**
$$
\boldsymbol{y}^2 = \frac{\boldsymbol{z'}^2}{\sigma^2 + \boldsymbol{N}\boldsymbol{z'}^2}
$$

**Eq. z_prime**
$$
\boldsymbol{z'} = \left[\boldsymbol{I} + \boldsymbol{W}_{yv}\boldsymbol{D}(\boldsymbol{g})\boldsymbol{W}_{yv}^\top\right]^{-1}\boldsymbol{z}
$$

$\boldsymbol{z'}$ is the adapted input drive: a covariance transformation of the raw input, chosen so that the response covariance tends toward homeostasis. The fixed point is this adapted drive, normalized. It holds for any gain values during adaptation. Over time the marginal variances converge to their targets, and the response covariance across the input ensemble converges to the target covariance.

## Steady-state derivation

Assumptions:
- **Time-scale separation:** $\boldsymbol{g}$ is fixed relative to the fast dynamics.
- $\boldsymbol{W}_{yy} = \boldsymbol{I}$.
- **Membrane potentials are dominated by nonnegative values,** so $\sqrt{\boldsymbol{y}^+} \approx \boldsymbol{y}$, $\boldsymbol{a}^+ \approx \boldsymbol{a}$ and $\boldsymbol{u}^+ \approx |\boldsymbol{u}|^{1/2}$.
- **$\boldsymbol{u}$ and $\boldsymbol{a}$ are uniform** across neurons. This is exact when $\boldsymbol{N}$ is the all-ones matrix.
- $\beta = 1/2$.

From Eq. dv with $\boldsymbol{g}$ fixed:

$$
\boldsymbol{v}_{\text{steady}} = \boldsymbol{g}\odot\boldsymbol{W}_{yv}^\top\sqrt{\boldsymbol{y}^+}
$$

Substituting into Eqs. dy, du and da and setting the derivatives to zero:

**Eq. dy_0**
$$
0 = -\boldsymbol{y} + \beta\,\boldsymbol{z} + \left(\frac{1}{1+\boldsymbol{a}^+}\right)\boldsymbol{W}_{yy}\sqrt{\boldsymbol{y}^+} - \boldsymbol{u}^+\odot\boldsymbol{W}_{yv}\boldsymbol{D}(\boldsymbol{g})\boldsymbol{W}_{yv}^\top\sqrt{\boldsymbol{y}^+}
$$

**Eq. du_0**
$$
0 = -\boldsymbol{u} + \left(\frac{\sigma}{2}\right)^2 + \boldsymbol{N}\left(\boldsymbol{y}^+ \odot (\boldsymbol{u}^+)^{2}\right)
$$

**Eq. da_0**
$$
0 = -\boldsymbol{a} + \boldsymbol{u}^+ + \boldsymbol{a}\odot \boldsymbol{u}^+
$$

With $\boldsymbol{W}_{yy} = \boldsymbol{I}$, grouping the $\boldsymbol{y}$ terms in Eq. dy_0 gives:

**Eq. y_steady2**
$$
\left[\boldsymbol{I} - \left(\frac{1}{1+\boldsymbol{a}^+}\right)\boldsymbol{I} + \boldsymbol{u}^+\odot\boldsymbol{W}_{yv}\boldsymbol{D}(\boldsymbol{g})\boldsymbol{W}_{yv}^\top\right]\boldsymbol{y} = \beta\,\boldsymbol{z}
$$

Solving Eq. da_0 for $\boldsymbol{u}$ in terms of $\boldsymbol{a}$:

**Eq. sqrt_u**
$$
|\boldsymbol{u}|^{1/2} = \frac{\boldsymbol{a}}{1+\boldsymbol{a}}
$$

so, using $\boldsymbol{a}^+ \approx \boldsymbol{a}$, $\boldsymbol{I} - \left(\frac{1}{1+\boldsymbol{a}^+}\right)\boldsymbol{I} = \left(\frac{\boldsymbol{a}^+}{1+\boldsymbol{a}^+}\right) = \boldsymbol{u}^+$ and the bracket factors:

**Eq. y_steady3**
$$
\boldsymbol{u}^+\odot\left[\boldsymbol{I} + \boldsymbol{W}_{yv}\boldsymbol{D}(\boldsymbol{g})\boldsymbol{W}_{yv}^\top\right]\boldsymbol{y} = \beta\,\boldsymbol{z}
$$

This is why the gating is needed: it lets the covariance-transformation matrix $\left[\boldsymbol{I} + \boldsymbol{W}_{yv}\boldsymbol{D}(\boldsymbol{g})\boldsymbol{W}_{yv}^\top\right]$ factor out. With $\boldsymbol{u}$ uniform, multiply by its inverse:

**Eq. y_steady4**
$$
\boldsymbol{u}^+\,\boldsymbol{y} = \left[\boldsymbol{I} + \boldsymbol{W}_{yv}\boldsymbol{D}(\boldsymbol{g})\boldsymbol{W}_{yv}^\top\right]^{-1}\beta\,\boldsymbol{z}
$$

With $\boldsymbol{u}^+ = |\boldsymbol{u}|^{1/2}$:

**Eq. y_steady5**
$$
|\boldsymbol{u}|^{1/2}\,\boldsymbol{y} = \beta\,\boldsymbol{z'}, \qquad \boldsymbol{z'} = \left[\boldsymbol{I} + \boldsymbol{W}_{yv}\boldsymbol{D}(\boldsymbol{g})\boldsymbol{W}_{yv}^\top\right]^{-1}\boldsymbol{z}
$$

With $\beta = 1/2$, substituting into Eq. du_0:

**Eq. u_steady2**
$$
\frac{\sigma^2}{4} + \boldsymbol{N}\left(\frac{\boldsymbol{z'}^2}{4}\right) - \boldsymbol{z'}^2\,\frac{1}{4\boldsymbol{y}^2} = 0
$$

Solving gives the normalized, covariance-transformed steady state:

**Eq. final_y_steady**
$$
\boxed{\ \boldsymbol{y}^2 = \frac{\boldsymbol{z'}^2}{\sigma^2 + \boldsymbol{N}\boldsymbol{z'}^2}\ ; \quad \boldsymbol{z'} = \left[\boldsymbol{I} + \boldsymbol{W}_{yv}\boldsymbol{D}(\boldsymbol{g})\boldsymbol{W}_{yv}^\top\right]^{-1}\boldsymbol{z}\ }
$$

## Transcription notes

These are differences from the manuscript text, or things it leaves unstated.

1. **Eq. du_0 typo.** The manuscript writes $\boldsymbol{y_1^+}$ inside $\boldsymbol{N}(\cdot)$; it's transcribed here as $\boldsymbol{y}^+$ to match Eq. du, which is correct.
2. **The fixed point assumes $\beta = 1/2$.** The $\sigma^2$ in Eq. y_steady comes from the $(\sigma/2)^2$ constant in Eq. du combined with $\beta = 1/2$. If $\beta$ changes, Eq. y_steady no longer holds as written.
3. **Symbol $N$ is overloaded.** It is both the number of principal neurons and the normalization matrix $\boldsymbol{N}$. In fixed-point formulas, $\boldsymbol{N}\boldsymbol{z'}^2$ means the matrix applied to the element-wise square.
4. **Missing cross-references.** The manuscript refers to a standard normalization fixed point ("Equation norm_fixed", with $n = 2$) and a covariance-ellipse figure ("fig:cov_ellipse"). Neither is in the pasted section, so neither is reproduced here.
5. **Squares are element-wise.** $(\boldsymbol{c}-\boldsymbol{\mu})^2$, $\boldsymbol{y}^2$ and $\boldsymbol{z'}^2$ are all element-wise squares.
6. **Small edits.** Spelling in the prose was corrected ("inhereted", "superscipt"), and `\bm` was converted to `\boldsymbol` so the math renders in Markdown. No equations were changed apart from notes 1, 7 and 8.
7. **Eq. dy gating changed from the manuscript (code change, November 2026).** The manuscript gates the gain feedback with $\frac{\boldsymbol{a}^+}{1+\boldsymbol{a}^+}$; Eq. dy here (and `simulation.V1Dynamics_Surround`) gates it with $\boldsymbol{u}^+$. The derivation (Eqs. dy_0, y_steady2-5) was rewritten accordingly; the fixed point (Eq. final_y_steady) is unchanged. Eqs. dv, dg and dmu are as in the manuscript; the code previously differed from them (it low-pass filtered $\boldsymbol{W}_{yv}^\top\boldsymbol{y}$ without $\boldsymbol{g}$, put $\boldsymbol{g}$ on the feedback, drove $\boldsymbol{g}$ with the filtered $\boldsymbol{v}$ and tracked $\boldsymbol{\mu}$ in neuron space) and now implements them as written.
8. **Eq. noise is a code addition (November 2026), not in the manuscript.** Without noise, a constant adaptor drives $(\boldsymbol{c}-\boldsymbol{\mu})^2 \to 0$ once $\boldsymbol{\mu}$ catches up, so every gain eventually decays to 0. Poisson noise in the adaptation current keeps a rate-dependent variance along each frame direction, so the gains settle at nonzero values. Implemented as `V1Dynamics_Surround.set_noise(kind='sqrt_rate', loc='c')`, configured in the analysis scripts by `response_tools.configure_noise` with `DEFAULT_NOISE` ($F = \rho^2 s_\mathrm{ref}$, $\rho = 0.5$, $\Delta = 1$ ms, $\lambda = 0.625$). `set_noise` also supports noise on the transmitted output (`loc='output'`) or as a membrane current in Eq. dy (`loc='membrane'`); those variants were tested and are not used (`docs/methods_notes.md`).
9. **Eqs. noise_syn and noise_rate are a code addition (December 2026), not in the manuscript.** They transcribe the intrinsic noise model of Pal et al. (eLife 2026, Appendix 1, Eqs. 72–73) onto this circuit, as an alternative to Eq. noise. Choices made in the mapping, not stated by Pal et al. for this circuit: (i) $\boldsymbol{v}$ counts as a membrane potential (it is an interneuron), $\boldsymbol{g}$ and $\boldsymbol{\mu}$ do not; (ii) each of the $N_\text{RF}N_\text{sets}$ principal neurons gets independent noise, but $\boldsymbol{u}$, $\boldsymbol{a}$, $\boldsymbol{v}$ keep one representative surround copy, so their noise is shared across the surround sets; (iii) the rates are not low-pass filtered (only their noise is), so the deterministic model is unchanged; (iv) Pal et al.'s scale of $\sigma_r$ uses the steady-state rate (linearization); the simulation uses the instantaneous rate, and omits their Gaussian-rectified variance factor (see Eq. noise_rate); (v) Pal et al. couple $\boldsymbol{f}$ through one shared $\tau_x$ (all their time constants are 1 ms); here each variable uses its own $\tau_X$. $\boldsymbol{f}$ and $\boldsymbol{r}$ are held constant within each RK4 step and advanced between steps with the exact OU update. Pal et al. work in seconds, but $\operatorname{Var}[f] = \sigma_f^2/2$ and $\operatorname{Var}[r] = \sigma_r^2 x^+/2$ do not depend on the time unit.
10. **Eq. du_delay is a code addition, not in the manuscript (symmetric form December 2026).** Until December 2026 the delay was one-way: the cRF pool read the surround's contribution $\Delta$ late, while the surround pool read the cRF's at time $t$. Now both cross contributions are delayed (`V1Dynamics_Surround(symmetric_delay=True)`, the default; `symmetric_delay=False` restores the one-way form). Numerically, `run_simulation` samples the delayed messages once per RK4 step, from the state after step $t - n_\text{lag}$ ($n_\text{lag} = \Delta/dt$), and holds them across the four stages, so the delayed terms are first order in $dt$. The surround keeps one representative copy of $\boldsymbol{u}$ and $\boldsymbol{a}$ (set 1), so it reads $\sum_{m\in C} N_{im} q_m$ for the rows $i$ of set 1. The delay does not change the fixed point (Eq. y_steady), so the closed-form probes are unaffected; only the adaptation dynamics change.
