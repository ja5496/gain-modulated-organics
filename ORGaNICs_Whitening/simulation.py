import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import time
from tunings import V1Tunings
from stimuli import StimulusGenerator
from scipy.special import erf
from scipy.linalg import block_diag

'''
---- simulation.py ----

Stores RK4 Dynamics and simulation code for computational neural modeling of joint 
adaptation and normalization in V1. Dynamics are designed for orientation adaptation. 

V1Dynamics: Joint normalization + adaptation dynamics for a single RF. Adaptation and normalization are 
both local only to this RF.

V1Dyamics_Surround: Joint normalization + adaptation dynamics for a cRF and its surround. Surround is 
modeled  by many small RFs that are exposed to the same stimuli. Adaptation is local to each RF, whereas 
normalization is global across the cRF + Surround. 

'''

class Frame:

    '''  Loads W (overcomplete frame) from a pre-computed csv file. '''

    def __init__(self, csv_path: str):
        import os
        print(f"Loading frame from {csv_path}...")
        self.W = np.loadtxt(csv_path, delimiter=",")
        self.dim = self.W.shape[0]
        self.K = self.W.shape[1]
        print(f"Loaded frame (N={self.dim}, K={self.K})")

class V1Dynamics:
    def __init__(self, v1_model, frame, dt=0.1, adaptive=True):
        self.v1 = v1_model
        self.frame = frame
        self.dt = dt 
        self.adaptive = adaptive

        self.tau_y = 0.2    # time constant of primary neurons
        self.tau_a = 0.2    # time constant of inhibitory neurons in normalization pool
        self.tau_u = 12.0   # time constant of excitatory neurons in normalization pool
        self.tau_g = 500.0  # time constant of interneuron gains
        self.tau_v = 5.0    # time constant of variance interneurons
        self.tau_avg = 12.0 
        self.tau_avg_z = 400
        
        self.sigma = 0.1 

        self.beta = 0.5

    def gaussian_rectify(self, y, threshold=0.6, sigma=0.35, r_max=1.0):
        # Rectification function (crudely) estimates firing rates from membrane potential
        return 0.5 * (1 + erf((y - threshold) / (sigma * np.sqrt(2)))) * r_max

    def _derivatives(self, state, z_t):
        N, K = self.v1.N, self.frame.K
        
        y = state[0:N]
        u = state[N:2*N]
        a = state[2*N:3*N]
        g = np.maximum(state[3*N:3*N+K], 0)
        v_state = state[3*N+K:3*N+2*K]
        avg_z = state[3*N+2*K:4*N+2*K]
        avg_vsq = state[4*N+2*K:4*N+2*K+1]
        
        
        u_plus = self.gaussian_rectify(u)
        y_plus = self.gaussian_rectify(y)
        a_plus = self.gaussian_rectify(a)
        sqrt_y_plus = np.sqrt(y_plus) 
        
        # avg_z tracks normalized input; updated independently of whitening gain adaptation
        z_min, z_max = z_t.min(), z_t.max()
        scaled_z_t = (z_t - z_min) / (z_max - z_min + 1e-8)
        if self.input_adaptive:
            davg_z_dt = (-avg_z + scaled_z_t) / self.tau_avg_z
        else:
            davg_z_dt = np.zeros(N)

        if self.adaptive:
            davg_vsq_dt = (-avg_vsq + np.mean(v_state * v_state)) / self.tau_avg # dynamics to calculate mean(v^2)
            dg_dt = (v_state * v_state - avg_vsq) / self.tau_g # target set to the recent average of v^2 (avg_vsq)
            dv_dt = (-v_state + self.frame.W.T @ y) / self.tau_v # dynamics converge to whitening objective
            gain_feedback = self.frame.W @ (g * v_state)
        else:
            gain_feedback = 0.0
            dg_dt = np.zeros(K)
            dv_dt = np.zeros(K)
            davg_vsq_dt = np.zeros(1)

        recurrent_drive = (1.0 / (1.0 + a_plus)) * (self.v1.W_yy @ sqrt_y_plus)

        beta = self.beta

        input_drive = beta * z_t
        
        sigma_term = (self.sigma / 2) ** 2
        pool_term = self.v1.N_matrix @ (y_plus * (u_plus ** 2))
        
        # ORGaNICs equations taken from Asit's Heirarchical Model (with gain feedback)
        dy_dt = (-y + input_drive + recurrent_drive - gain_feedback) / self.tau_y
        du_dt = (-u + sigma_term + pool_term) / self.tau_u
        da_dt = (-a + u_plus + a * u_plus) / self.tau_a
        
        return np.concatenate([dy_dt, du_dt, da_dt, dg_dt, dv_dt, davg_z_dt, davg_vsq_dt])
        
    def run_simulation(self, stimulus_stream, initial_state=None):
        N, n_steps = stimulus_stream.shape
        K = self.frame.K

        if initial_state is not None:
            state = initial_state.copy()
        else:
            state = np.zeros(4*N + 2*K + 1)
            state[4*N + 2*K] = 1.0  # initialize avg_vsq to a non-zero baseline

        # Tracking histories for later analysis + figures
        y_hist = np.zeros((N, n_steps))
        gains_hist = np.zeros((K, n_steps))
        u_hist = np.zeros((N, n_steps))
        a_hist = np.zeros((N, n_steps))
        v_hist = np.zeros((K, n_steps))
        avg_z_hist = np.zeros((N, n_steps))
        avg_vsq_hist = np.zeros(n_steps)
        
        mode_str = "Adaptive" if self.adaptive else "Non-Adaptive"
        print(f"Running {mode_str} Simulation ({n_steps} steps)...") 
        t0 = time.time()
        
        for t in tqdm(range(n_steps)):
            z_t = stimulus_stream[:, t] 
            # RK4 Simulation
            k1 = self._derivatives(state, z_t)
            k2 = self._derivatives(state + 0.5 * self.dt * k1, z_t)
            k3 = self._derivatives(state + 0.5 * self.dt * k2, z_t)
            k4 = self._derivatives(state + self.dt * k3, z_t)
            
            state += (self.dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
            
            state[3*N:3*N+K] = np.maximum(state[3*N:3*N+K], 0)
            
            y_hist[:, t] = np.maximum(state[0:N], 0)
            u_hist[:, t] = state[N:2*N]
            a_hist[:, t] = state[2*N:3*N]
            gains_hist[:, t] = state[3*N:3*N+K]
            v_hist[:, t] = state[3*N+K:3*N+2*K]
            avg_z_hist[:, t] = state[3*N+2*K:4*N+2*K]
            avg_vsq_hist[t] = state[4*N+2*K]

        print(f"Simulation complete in {time.time() - t0:.2f}s.")
        self.last_state = state.copy()
        return y_hist, gains_hist, u_hist, a_hist, v_hist, avg_z_hist, avg_vsq_hist

class V1Dynamics_Surround:
    def __init__(self, v1_model, frame, dt=0.1, N_RF = 13, N_SETS = 7,
                 target_covariance_path="data/target_covs/uniform_target_covariance_high_c.csv",
                 gains_nonneg=False, surround_delay=0.0, N_matrix=None, symmetric_delay=True):
        self.v1 = v1_model     # Refers to tunings.py
        self.frame = frame     # Overcomplete frame (W)
        self.dt = dt           # Time step of simulation
        self.N_RF = N_RF       # Number of neurons in each small receptive field
        self.N_SETS = N_SETS   # Number of total RFs being modeled. 1 is the cRF and all else make up the surround
        N_TOT = N_RF * N_SETS  # Total number of neurons in cRF and Surround
        # If True, g_cRF/g_surround are clamped to >=0 after every RK4 step in run_simulation, for
        # the entire adaptation phase - dg/dt itself has no such floor (it's a plain difference of
        # squared terms, see _derivatives), so without this g can go negative and v = low-pass of
        # g * j flips sign. (Even with g >= 0 the feedback u+ * W @ v is not strictly suppressive:
        # frame columns have mixed signs, so j and hence v can be negative.)
        self.gains_nonneg = gains_nonneg

        # Make single-RF W_yy block-diagonal (N_TOT, N_TOT):
        assert v1_model.W_yy.shape == (N_RF, N_RF), (
            f"v1_model.W_yy must be the single-location ({N_RF}, {N_RF}) matrix - "
            f"construct V1Tunings with N=N_RF (got shape {v1_model.W_yy.shape})."
        )
        self.W_yy = block_diag(*[v1_model.W_yy] * N_SETS)
        # Normalization weights N (Eq. du), (N_TOT, N_TOT); default all ones (every neuron pools
        # every neuron). _derivatives pools through it row by row, and response_tools.py's
        # get_response_offline/frozen_derivatives read it directly. u/a/g/v/mu keep ONE shared
        # representative surround copy (surround set 1). For identical stimuli in every surround set
        # that copy is exact iff, for every surround set k, (i) k receives the same weights from the
        # cRF as set 1, and (ii) k's weights from all surround sets, summed over sets (an N_RF x N_RF
        # block), equal set 1's. Both are asserted here. Not checkable here: the surround sets must
        # also receive identical stimuli and start from identical states.
        if N_matrix is None:
            N_matrix = np.ones((N_TOT, N_TOT))
        N_matrix = np.asarray(N_matrix, dtype=float)
        assert N_matrix.shape == (N_TOT, N_TOT), (
            f"N_matrix must be ({N_TOT}, {N_TOT}) (got {N_matrix.shape})")

        def from_surround(k):   # set k's rows over the surround columns, summed over source sets
            return N_matrix[k*N_RF:(k+1)*N_RF, N_RF:].reshape(N_RF, N_SETS - 1, N_RF).sum(axis=1)
        for k in range(2, N_SETS):
            assert np.allclose(N_matrix[k*N_RF:(k+1)*N_RF, :N_RF], N_matrix[N_RF:2*N_RF, :N_RF]), (
                f"surround set {k} receives different cRF weights than set 1 - the shared "
                f"representative surround copy would be wrong")
            assert np.allclose(from_surround(k), from_surround(1)), (
                f"surround set {k} pools the surround differently from set 1 - the shared "
                f"representative surround copy would be wrong")
        self.N_matrix = N_matrix

        # Target covariance of one RF's responses to a uniform ensemble (see
        # frame.py:compute_uniform_target_covariance)
        self.uniform_target_covariance = 1.0*np.loadtxt(target_covariance_path, delimiter=",")
        assert self.uniform_target_covariance.shape == (N_RF, N_RF), (
            f"uniform_target_covariance at {target_covariance_path} has shape "
            f"{self.uniform_target_covariance.shape}, expected ({N_RF}, {N_RF})."
        )

        self.theta_t = np.full(self.frame.K, 1.0) # Initial overestimate of target variances (not the values that will be used)

        self.tau_y = 0.4       # time constant of primary neuron (fast)
        self.tau_a = 0.2       # time constant of inhibitory neurons in normalization pool (fast)
        self.tau_u = 5.0      # time constant of excitatory neurons in normalization pool (fast, slower than y, a)
        self.tau_g = 500.0   # time constant of excitatory neurons in normalization pool (very slow, full context window needed)
        self.tau_v = 10.0    # time constant of gain-modulated interneurons v (Eq. dv)
        self.tau_mu = 2000.0  # time constant of mean-response tracker (very slow, basically sets a prior)

        self.sigma = 0.15      # semi-saturation constant in the equations (adjusted to give simulation sigma ~ 0.15)
        self.beta = 0.5        # Constant input gain, beta = 1/2 for normalization fixed point derivation

        # cRF <-> surround communication delay (opt-in; surround_delay=0.0 reproduces the
        # pre-delay model exactly - see _derivatives' n_lag==0 branch). Sampled once per outer
        # RK4 step in run_simulation, not interpolated across substeps - matches how z_t is
        # already held constant across k1..k4. symmetric_delay=True (default): the cRF pool sees
        # the surround, and the surround pool sees the cRF, surround_delay late (Eq. du_delay);
        # False: the earlier one-way model, where only the surround -> cRF message is delayed.
        self.symmetric_delay = symmetric_delay
        self.set_surround_delay(surround_delay)

        # Noise on the principal cells, on their output or as a membrane current (opt-in, see
        # set_noise). Off by default: the model is then exactly the noise-free one.
        self.set_noise('none')

        # State-vector layout offsets - single source of truth (also used by unpack_state, so
        # callers never need to hand-derive these themselves). u/a are split into cRF/surround
        # pairs (see _derivatives), each N_RF-length like mu_cRF/mu_surround already are - "one
        # shared representative copy, broadcast/tiled across N_SETS-1 surround blocks" is the
        # same convention g_surround/v_surround/mu_surround already use.
        K = self.frame.K
        self._off_u_cRF = N_TOT
        self._off_u_surround = N_TOT + N_RF
        self._off_a_cRF = N_TOT + 2*N_RF
        self._off_a_surround = N_TOT + 3*N_RF
        self._off_g_cRF = N_TOT + 4*N_RF
        self._off_g_surround = self._off_g_cRF + K
        self._off_v_cRF = self._off_g_surround + K
        self._off_v_surround = self._off_v_cRF + K
        self._off_mu_cRF = self._off_v_surround + K
        self._off_mu_surround = self._off_mu_cRF + K
        self.state_size = self._off_mu_surround + K

    def set_surround_delay(self, surround_delay, symmetric=None):
        '''Set (or change) the cRF <-> surround communication delay, in ms (the time constants'
        units). 0.0 (default) reproduces the model's pre-delay behavior exactly. Callable after
        construction so a caller can compare multiple delays without reconstructing/recalibrating
        theta_t. symmetric: True delays both cross messages (surround -> cRF pool and cRF ->
        surround pool; Eq. du_delay), False only surround -> cRF (the earlier one-way model);
        None keeps the current setting (self.symmetric_delay).'''
        assert surround_delay >= 0, f"surround_delay must be >= 0 (got {surround_delay})"
        if symmetric is not None:
            self.symmetric_delay = bool(symmetric)
        self.surround_delay = surround_delay
        self.n_lag = int(round(surround_delay / self.dt))

    @property
    def delays_cRF_msg(self):
        '''True if the surround pool reads the cRF's contribution through the delay buffer.'''
        return self.symmetric_delay and self.n_lag > 0 and self.N_SETS >= 2

    def set_noise(self, kind='none', fano=0.0, bin_ms=1.0, seed=None, loc='output'):
        '''
        Poisson spike-count noise on the principal cells (Eq. noise; not in the manuscript).
        loc selects where it enters:
            'output'    on what the cells transmit (default; described below)
            'membrane'  as a current in the membrane dynamics: tau_y dy/dt = ... + eta (Eq. dy),
                        and every downstream term reads the outputs of the (noisy) y unchanged
            'j'         only in the input current of the adaptation interneurons,
                        j = W_yv^T sqrt(y+)_hat (Eqs. dv, dg, dmu); the recurrent drive and the
                        normalization pool read the noise-free outputs
        kind selects the signal s whose Poisson counts set the noise:
            'none'       no noise (default)
            'rate'       s = y+ = floor(y)^2, the firing rate; downstream sqrt(y+) is sqrt(s_hat)
            'sqrt_rate'  s = sqrt(y+) = floor(y); downstream y+ is s_hat^2
        At the start of every bin of bin_ms (the noise is held across the bin and its RK4
        substeps), n ~ Poisson(s / fano) and eta = fano * n - s, so E[eta] = 0 and
        Var[eta] = fano * s (fano: Fano factor in units of s; fano = 1 / (counts per unit s per
        bin)). Within the bin every downstream term reads s_hat = floor(s(t) + eta): the
        recurrent drive (Eq. dy), the normalization pool (Eq. du) and j (Eqs. dv, dg, dmu). The
        leak -y of Eq. dy is the membrane potential itself and stays noise-free. Each neuron
        (all N_TOT, surround sets included) gets an independent sample.

        seed seeds the generator, which persists across run_simulation calls, so a run split into
        chunks (each a whole number of bins) reproduces one long run when surround_delay == 0 (the
        delay buffer restarts with every call). Call again to reset it. bin_ms must be a whole
        number of dt steps.

        Strong noise can break the normalization circuit: it inflates the pool (for loc='output',
        E[s_hat^2] exceeds s^2; for loc='membrane', fluctuations of y do the same), u grows, and
        once u+ >= 1 Eq. da has no fixed point and a diverges. This happens most easily during the
        start-up transient from a zero state, when a+ ~ 0 and the leak of y is weak.
        run_simulation raises FloatingPointError if the state stops being finite under noise.
        For kind='rate' with loc='membrane', eta has the units of y+ but enters Eq. dy, whose
        terms have the units of y, so rho is not comparable across kinds there.
        '''
        assert kind in ('none', 'rate', 'sqrt_rate'), f"unknown noise kind {kind!r}"
        assert loc in ('output', 'membrane', 'j'), f"unknown noise loc {loc!r}"
        self.noise_loc = loc
        if kind != 'none':
            assert fano > 0, f"fano must be > 0 for noise kind {kind!r} (got {fano})"
        self.noise_kind = kind
        self.noise_fano = float(fano)
        self.noise_bin_ms = float(bin_ms)
        self.noise_bin_steps = int(round(bin_ms / self.dt))
        assert self.noise_bin_steps >= 1 and np.isclose(self.noise_bin_steps * self.dt, bin_ms), (
            f"bin_ms ({bin_ms}) must be a whole number (>= 1) of dt ({self.dt}) steps")
        self.noise_seed = seed
        self._noise_rng = np.random.default_rng(seed)
        self._noise_eta = np.zeros(self.N_RF * self.N_SETS)
        self.noise_eta_hist = []   # one (N_TOT,) eta per bin, appended by run_simulation

    def set_pal_noise(self, sigma_f=0.01, tau_f=1.0, sigma_r=0.001, tau_r=1.0, seed=None):
        '''
        Intrinsic circuit noise of Pal et al. (eLife 2026, Appendix 1 "Noise model", Eqs. 72-73;
        parameters from their Appendix 1-table 3 and configs/config.yaml), mapped onto this model
        (docs/equations.md, Eqs. noise_syn and noise_rate). Replaces any noise set by set_noise.

        Synaptic noise (Eq. noise_syn): every membrane potential X in {y, u, a, v} receives its own
        exponentially filtered white noise f_X, added to the bracket of its equation:
            tau_X dX/dt = (right-hand side) + f_X,
            tau_f df = -f dt + (sigma_f / sqrt(tau_f)) dW      ->  Var[f] = sigma_f^2 / 2.
        g and mu are not membrane potentials and get none.

        Firing-rate noise (Eq. noise_rate): every rate read downstream, y+ = floor(y)^2,
        u+ = floor(u)^(1/2) and a+ = floor(a), becomes floor(rate + r), where r is an OU process
        with variance proportional to the rate (Pal et al.'s GR_noise, without its factor
        1 + 2 / (exp(delta_tau / tau_eff) - 1) >= 1.1, which is omitted; negligible at sigma_r = 0.001):
            dr = -r / tau_r dt + sigma_r sqrt(rate / tau_r) dW   ->  Var[r] = sigma_r^2 rate / 2.
        Pal et al. low-pass filter the rates themselves (tau_r); here the deterministic rates stay
        instantaneous, as in the rest of this model, and only the noise component is filtered.

        Integration: f and r are held constant within each RK4 step (like the stimulus) and
        advanced between steps with the exact OU update (amplitude of r frozen at the rate of the
        state the step ends in). Each of the N_TOT principal neurons gets independent noise; u, a, v
        keep one representative surround copy, so their noise is shared by the surround sets.
        The generator persists across run_simulation calls (a run split into chunks reproduces one
        long run when surround_delay == 0); call again to reseed. Times in ms.
        '''
        assert sigma_f >= 0 and sigma_r >= 0 and tau_f > 0 and tau_r > 0
        self.set_noise('none')   # reset the Poisson-noise state; the pal branches below take over
        self.noise_kind = 'pal'
        self.noise_loc = 'pal'
        self.noise_seed = seed
        self.pal_params = dict(sigma_f=float(sigma_f), tau_f=float(tau_f), sigma_r=float(sigma_r),
                               tau_r=float(tau_r))
        self._noise_rng = np.random.default_rng(seed)
        K = self.frame.K
        n_rates = self._off_g_cRF            # y (N_TOT), u_cRF, u_surround, a_cRF, a_surround (N_RF each)
        # State-shaped synaptic-noise current (zero on g and mu) and the matching time constants,
        # so the right-hand side gains f / tau in one vector operation.
        self._pal_f_mask = np.zeros(self.state_size, dtype=bool)
        self._pal_f_mask[:n_rates] = True
        self._pal_f_mask[self._off_v_cRF:self._off_v_surround + K] = True
        tau = np.ones(self.state_size)
        N_TOT = self.N_RF * self.N_SETS
        tau[:N_TOT] = self.tau_y
        tau[self._off_u_cRF:self._off_a_cRF] = self.tau_u
        tau[self._off_a_cRF:self._off_g_cRF] = self.tau_a
        tau[self._off_v_cRF:self._off_v_surround + K] = self.tau_v
        self._pal_tau = tau
        self._pal_f_sd = sigma_f / np.sqrt(2.0)
        self._pal_f = np.zeros(self.state_size)
        self._pal_f[self._pal_f_mask] = self._pal_f_sd * self._noise_rng.standard_normal(
            int(self._pal_f_mask.sum()))                      # start from the stationary distribution
        self._pal_r = np.zeros(n_rates)                       # rates are 0 at rest
        self._pal_decay_f = np.exp(-self.dt / tau_f)
        self._pal_decay_r = np.exp(-self.dt / tau_r)

    def _pal_rates(self, state):
        '''Noise-free rates of the state's first _off_g_cRF entries: floor(y)^2, floor(u)^(1/2), floor(a).'''
        N_TOT = self.N_RF * self.N_SETS
        x = np.maximum(state[:self._off_g_cRF], 0.0)
        rates = x.copy()
        rates[:N_TOT] = x[:N_TOT] ** 2
        rates[self._off_u_cRF:self._off_a_cRF] = np.sqrt(x[self._off_u_cRF:self._off_a_cRF])
        return rates

    def _advance_pal_noise(self, state):
        '''Exact OU step of f and r over dt (Eqs. noise_syn, noise_rate); r's amplitude uses the
        rates of state (the state the step ended in). Draw order: f, then r.'''
        p = self.pal_params
        ef, er = self._pal_decay_f, self._pal_decay_r
        n_f = int(self._pal_f_mask.sum())
        xi_f = self._noise_rng.standard_normal(n_f)
        xi_r = self._noise_rng.standard_normal(self._pal_r.size)
        self._pal_f[self._pal_f_mask] = (ef * self._pal_f[self._pal_f_mask]
                                         + self._pal_f_sd * np.sqrt(1.0 - ef ** 2) * xi_f)
        r_sd = p['sigma_r'] * np.sqrt(self._pal_rates(state) / 2.0)
        self._pal_r = er * self._pal_r + r_sd * np.sqrt(1.0 - er ** 2) * xi_r

    def _noisy_signal(self, y):
        '''Signal s that the noise acts on (see set_noise), from membrane potentials y.'''
        r = np.maximum(y, 0.0)
        return r ** 2 if self.noise_kind == 'rate' else r

    def noisy_output(self, y, eta):
        '''(y+_hat, sqrt(y+)_hat): what downstream neurons read from membrane potentials y given the
        held noise eta (Eq. noise). Broadcasts, so it also reconstructs histories (N_TOT, n_steps)
        post hoc from run_simulation's rectified y_hist and the matching per-step eta. With
        loc='membrane' the outputs are noise-free functions of y (the noise is already in y).'''
        if self.noise_loc == 'membrane':
            y_plus = self.half_wave_rectify(y, 2.0)
            return y_plus, np.sqrt(y_plus)
        s_hat = np.maximum(self._noisy_signal(y) + eta, 0.0)
        if self.noise_kind == 'rate':
            return s_hat, np.sqrt(s_hat)
        return s_hat ** 2, s_hat

    def _sample_noise(self, state):
        '''Draw a new eta for the bin starting at this state (see set_noise).'''
        s0 = self._noisy_signal(state[0:self.N_RF * self.N_SETS])
        F = self.noise_fano
        self._noise_eta = F * self._noise_rng.poisson(s0 / F) - s0
        self.noise_eta_hist.append(self._noise_eta.copy())

    def unpack_state(self, state):
        '''Single source of truth for slicing a raw V1Dynamics_Surround state vector by name.
        Prefer this over hand-deriving offsets (e.g. from dyn.last_state) - that pattern breaks
        silently whenever the state layout changes.'''
        N_RF, K = self.N_RF, self.frame.K
        return dict(
            y=state[0:self._off_u_cRF],
            u_cRF=state[self._off_u_cRF:self._off_u_cRF+N_RF],
            u_surround=state[self._off_u_surround:self._off_u_surround+N_RF],
            a_cRF=state[self._off_a_cRF:self._off_a_cRF+N_RF],
            a_surround=state[self._off_a_surround:self._off_a_surround+N_RF],
            g_cRF=state[self._off_g_cRF:self._off_g_cRF+K],
            g_surround=state[self._off_g_surround:self._off_g_surround+K],
            v_cRF=state[self._off_v_cRF:self._off_v_cRF+K],
            v_surround=state[self._off_v_surround:self._off_v_surround+K],
            mu_cRF=state[self._off_mu_cRF:self._off_mu_cRF+K],
            mu_surround=state[self._off_mu_surround:self._off_mu_surround+K],
        )

    def half_wave_rectify(self, y, alpha=2.0):  # Used to estimate firing rates from membrane potential
        return (np.maximum(y,0)) ** alpha       # Rectify and raise to the power Beta (NOT input gain)

    def calibrate_theta_t(self, j_cRF_hist=None, j_surround_hist=None, mu_cRF_hist=None, mu_surround_hist=None, C_zz_uniform=None,
                          verbose=True, circular_target=False, uniform_target=False):
        '''
        `circular` covariance target:
            Sets self.theta_t as the mean of the empirical variance of (j - mu) over the second half
            of the histories, so every interneuron shares one isotropic threshold. Returns the new
            theta_t. j histories (K, n_steps) are W.T @ y_hist for that RF's rows of y_hist (y_hist
            from run_simulation is already rectified); mu histories are run_simulation's (K, n_steps).

        `uniform` covariance target:
            Sets self.theta_t from the covariance of the uniform ensemble with no noise (C_zz_uniform). 
            theta_t = diag(W)

        Prints a summary (theta_t mean, before -> after) unless verbose=False - this
        overwrite is intentionally never a silent side effect.
        '''
        if circular_target:
            half = j_cRF_hist.shape[1] // 2
            resid_cRF = j_cRF_hist[:, half:] - mu_cRF_hist[:, half:]
            resid_surround = j_surround_hist[:, half:] - mu_surround_hist[:, half:]
            theta_t_before = self.theta_t.copy()
            self.theta_t = np.var(np.concatenate([resid_cRF, resid_surround], axis=1), axis=1)
            # Flatten to one scalar shared by every interneuron (isotropic target, i.e. the implied
            # target covariance is proportional to identity) instead of the per-interneuron profile.
            self.theta_t = np.full_like(self.theta_t, self.theta_t.mean())
            if verbose:
                print(f"  theta_t calibrated: mean {theta_t_before.mean():.5g} -> {self.theta_t.mean():.5g} "
                    f"(min {self.theta_t.min():.5g}, max {self.theta_t.max():.5g})")

        elif uniform_target:
            self.theta_t = np.diag(self.frame.W.T @ C_zz_uniform @ self.frame.W)
            if verbose:
                print(f"  theta_t calculated: mean {self.theta_t.mean():.5g} "
                    f"(min {self.theta_t.min():.5g}, max {self.theta_t.max():.5g})")

        else:
            raise ValueError("No target covariance was set --> cannot compute marginal variance targets (theta_t). " \
            "Please set either 'cicular_target' or 'uniform_target' to 'True' when calling calibrate_theta_t.")
        return self.theta_t

    def _surround_msg(self, state):
        '''Surround's instantaneous contribution to each cRF neuron's pool (Eq. du),
        N[cRF, surround] @ (y_plus * u_plus**2)_surround, shape (N_RF,), from a raw (finalized)
        state vector. This is the "message" that surround_delay clocks between the surround and
        the cRF (see _derivatives). Same formula as _derivatives' surround_msg_now, kept in sync
        manually since this runs on a finalized post-RK4-step state while that one runs on a live
        sub-step state. Zeros at N_SETS==1 (no surround blocks exist).'''
        N_RF, N_SETS = self.N_RF, self.N_SETS
        if N_SETS < 2:
            return np.zeros(N_RF)
        y_plus_surround = self.half_wave_rectify(state[N_RF:N_RF*N_SETS], 2.0)
        if self.noise_kind != 'none' and self.noise_loc == 'output':   # Eq. noise: the pool reads the transmitted output
            y_plus_surround = self.noisy_output(state[N_RF:N_RF*N_SETS], self._noise_eta[N_RF:])[0]
        u_plus_surround = self.half_wave_rectify(
            state[self._off_u_surround:self._off_u_surround+N_RF], 0.5)
        if self.noise_kind == 'pal':   # Eq. noise_rate: the pool reads the noisy rates
            y_plus_surround = np.maximum(y_plus_surround + self._pal_r[N_RF:N_RF*N_SETS], 0.0)
            u_plus_surround = np.maximum(
                u_plus_surround + self._pal_r[self._off_u_surround:self._off_u_surround+N_RF], 0.0)
        return self.N_matrix[:N_RF, N_RF:] @ (y_plus_surround * (np.tile(u_plus_surround, N_SETS - 1) ** 2))

    def _cRF_msg(self, state):
        '''cRF's instantaneous contribution to each (representative) surround neuron's pool
        (Eq. du), N[surround set 1, cRF] @ (y_plus * u_plus**2)_cRF, shape (N_RF,), from a raw
        (finalized) state vector: the message the symmetric delay clocks from the cRF to the
        surround (Eq. du_delay). Mirror of _surround_msg; same noise conventions as
        _derivatives. Zeros at N_SETS==1.'''
        N_RF, N_SETS = self.N_RF, self.N_SETS
        if N_SETS < 2:
            return np.zeros(N_RF)
        y_plus_cRF = self.half_wave_rectify(state[:N_RF], 2.0)
        if self.noise_kind != 'none' and self.noise_loc == 'output':   # Eq. noise: the pool reads the transmitted output
            y_plus_cRF = self.noisy_output(state[:N_RF], self._noise_eta[:N_RF])[0]
        u_plus_cRF = self.half_wave_rectify(state[self._off_u_cRF:self._off_u_cRF+N_RF], 0.5)
        if self.noise_kind == 'pal':   # Eq. noise_rate: the pool reads the noisy rates
            y_plus_cRF = np.maximum(y_plus_cRF + self._pal_r[:N_RF], 0.0)
            u_plus_cRF = np.maximum(u_plus_cRF + self._pal_r[self._off_u_cRF:self._off_u_cRF+N_RF], 0.0)
        return self.N_matrix[N_RF:2*N_RF, :N_RF] @ (y_plus_cRF * u_plus_cRF ** 2)

    def _delay_msgs(self, state):
        '''Both cross messages of Eq. du_delay, shape (2, N_RF): row 0 the surround's contribution
        to the cRF pool (_surround_msg), row 1 the cRF's contribution to the surround pool
        (_cRF_msg). This is the form run_simulation's surround_msg_baseline takes under the
        symmetric delay.'''
        return np.stack([self._surround_msg(state), self._cRF_msg(state)])

    def _derivatives(self, state, z_t, surround_msg_delayed, cRF_msg_delayed=None):
        K = self.frame.K
        N_SETS = self.N_SETS
        N_RF = self.N_RF
        N_TOT = N_RF * N_SETS

        # Primary responses across all RFs
        y = state[0:N_TOT]

        # Normalization pool, split into a cRF-gating copy and a surround-gating copy (see
        # set_surround_delay/_surround_msg): each N_RF-length, "one shared representative copy,
        # broadcast/tiled across N_SETS-1 surround blocks" - the same convention already used
        # for g_surround/v_surround/mu_surround below, not a true scalar (the old single `a`'s
        # all-entries-identical behavior was an emergent consequence of the all-ones N_matrix,
        # not a structural guarantee worth hardcoding).
        u_cRF = state[self._off_u_cRF:self._off_u_cRF+N_RF]
        u_surround = state[self._off_u_surround:self._off_u_surround+N_RF]
        a_cRF = state[self._off_a_cRF:self._off_a_cRF+N_RF]
        a_surround = state[self._off_a_surround:self._off_a_surround+N_RF]

        # Local variables
        g_cRF = state[self._off_g_cRF:self._off_g_cRF+K]
        g_surround = state[self._off_g_surround:self._off_g_surround+K]
        v_cRF = state[self._off_v_cRF:self._off_v_cRF+K]
        v_surround = state[self._off_v_surround:self._off_v_surround+K]

        # Slow mean trackers of j (K each):
        mu_cRF = state[self._off_mu_cRF:self._off_mu_cRF+K]
        mu_surround = state[self._off_mu_surround:self._off_mu_surround+K]

        # Rectifications consistent with Asit's 'Heirarchical ORGaNICs' paper
        u_plus_cRF = self.half_wave_rectify(u_cRF, 0.5)
        u_plus_surround = self.half_wave_rectify(u_surround, 0.5)
        y_plus = self.half_wave_rectify(y, 2.0)
        a_plus_cRF = self.half_wave_rectify(a_cRF, 1.0)
        a_plus_surround = self.half_wave_rectify(a_surround, 1.0)
        sqrt_y_plus = np.sqrt(y_plus)
        # Eq. noise: every downstream term below (recurrent drive, normalization pool, j) reads
        # the transmitted output; only the leak -y uses the membrane potential itself.
        if self.noise_kind != 'none' and self.noise_loc == 'output':
            y_plus, sqrt_y_plus = self.noisy_output(y, self._noise_eta)
        # Eq. noise_rate (Pal et al.): every downstream term reads floor(rate + r), r held for the step
        if self.noise_kind == 'pal':
            r = self._pal_r
            y_plus = np.maximum(y_plus + r[:N_TOT], 0.0)
            sqrt_y_plus = np.sqrt(y_plus)
            u_plus_cRF = np.maximum(u_plus_cRF + r[self._off_u_cRF:self._off_u_cRF+N_RF], 0.0)
            u_plus_surround = np.maximum(u_plus_surround + r[self._off_u_surround:self._off_u_surround+N_RF], 0.0)
            a_plus_cRF = np.maximum(a_plus_cRF + r[self._off_a_cRF:self._off_a_cRF+N_RF], 0.0)
            a_plus_surround = np.maximum(a_plus_surround + r[self._off_a_surround:self._off_a_surround+N_RF], 0.0)

        # Full N_TOT-length view needed for the population-wide recurrent/gain-feedback terms
        # below - built from the split blocks exactly like full_gain_feedback already
        # concatenates cRF_gain_feedback/surround_gain_feedback further down.
        a_plus_full = np.concatenate([a_plus_cRF] + [a_plus_surround] * (N_SETS - 1))
        u_plus_full = np.concatenate([u_plus_cRF] + [u_plus_surround] * (N_SETS - 1))

        theta_t = self.theta_t

        # At N_SETS=1 there is no surround block at all (y only holds the cRF's own N_RF
        # entries) - y[N_RF:2*N_RF] would otherwise silently come back empty and break every
        # broadcast below against the (always K-sized) mu_surround/v_surround/g_surround
        # state. Treat the nonexistent surround as driven by zero input instead: j_surround = 0,
        # so mu_surround and v_surround decay toward 0 from their (zero) initial state and stay
        # there, and g_surround's target term becomes the constant -theta_t/tau_g, clamped to
        # 0 by run_simulation's gains_nonneg floor - i.e. surround adaptation is genuinely inert,
        # matching the single-RF (no surround) model this represents.
        # Eq. noise, loc='j': only the adaptation interneurons' input current reads the noisy output
        sqrt_y_plus_j = sqrt_y_plus
        if self.noise_kind != 'none' and self.noise_loc == 'j':
            sqrt_y_plus_j = self.noisy_output(y, self._noise_eta)[1]
        sqrt_y_plus_surround = sqrt_y_plus_j[N_RF:2*N_RF] if N_SETS >= 2 else np.zeros(N_RF)

        # j = W_yv^T sqrt(y+): input current to the v interneurons (Eqs. dv, dg, dmu), computed
        # once per evaluation from the current y. Surround uses the representative set 1.
        j_cRF = self.frame.W.T @ sqrt_y_plus_j[:N_RF]
        j_surround = self.frame.W.T @ sqrt_y_plus_surround

        # Eq. dmu: running mean of j (K per RF)
        dmu_cRF_dt = (-mu_cRF + j_cRF) / self.tau_mu
        dmu_surround_dt = (-mu_surround + j_surround) / self.tau_mu

        # Eq. dg: gains track the instantaneous squared deviation of j from its mean
        dg_cRF_dt = ((j_cRF - mu_cRF) ** 2 - theta_t) / self.tau_g
        dg_surround_dt = ((j_surround - mu_surround) ** 2 - theta_t) / self.tau_g

        # Eq. dv: v low-pass filters the gain-scaled input g * j
        dv_cRF_dt = (-v_cRF + g_cRF * j_cRF) / self.tau_v
        dv_surround_dt = (-v_surround + g_surround * j_surround) / self.tau_v

        # Eq. dy: gain feedback W_yv v (gated by u+ below); g already enters through v
        cRF_gain_feedback = self.frame.W @ v_cRF
        surround_gain_feedback = self.frame.W @ v_surround

        # W_yy @ sqrt(y1+), rectified/one-sided per Asit's equation (DC_y1_dynamics) -- the
        # old (sqrt_y_plus - sqrt_y_minus) reduced to y itself (max(y,0)-max(-y,0) = y,
        # identically), silently cancelling the rectification. Matches V1Dynamics's own
        # (already-correct) recurrent_drive line above.
        recurrent_drive = (1.0 / (1.0 + a_plus_full)) * (self.W_yy @ sqrt_y_plus)  # Eq. dy: recurrent drive
        input_drive = self.beta * z_t                                                # Eq. dy: input drive

        # Eq. dy: gain feedback u+ * W_yv v, local to each RF (surround sets share one copy)
        full_gain_feedback = u_plus_full * np.concatenate([cRF_gain_feedback]+[surround_gain_feedback]*(N_SETS-1))

        sigma_term = (self.sigma / 2) ** 2

        # --- Eq. du: normalization pool N (y_plus * u_plus**2), split for the surround delay ---
        # Per-neuron pool drive; surround blocks use the shared representative u_plus_surround, tiled.
        u_plus_full = np.concatenate([u_plus_cRF] + [u_plus_surround] * (N_SETS - 1))
        pool_drive = y_plus * (u_plus_full ** 2)
        # Eq. du: cRF rows of N acting on the cRF's own neurons - used fresh at every RK4 substep.
        own_cRF_term = self.N_matrix[:N_RF, :N_RF] @ pool_drive[:N_RF]
        # Eq. du: cRF rows of N acting on the surround neurons (zeros at N_SETS==1). Same formula
        # as _surround_msg.
        surround_msg_now = (self.N_matrix[:N_RF, N_RF:] @ pool_drive[N_RF:]
                            if N_SETS >= 2 else np.zeros(N_RF))

        # Eq. du: surround pathway - the representative surround set's rows of N over the whole
        # population. Without a delay, or with the one-way delay, every term is instantaneous
        # (kept as one product so that delay 0 reproduces the pre-delay model bit for bit).
        # Eq. du_delay (symmetric delay): the surround's own term is instantaneous and the cRF's
        # contribution (_cRF_msg) arrives n_lag steps late, read from run_simulation's buffer.
        if self.delays_cRF_msg:
            if cRF_msg_delayed is None:
                raise ValueError("symmetric surround delay: _derivatives needs cRF_msg_delayed")
            pool_surround = (self.N_matrix[N_RF:2*N_RF, N_RF:] @ pool_drive[N_RF:]   # Eq. du_delay: surround, now
                             + cRF_msg_delayed)                                        # Eq. du_delay: cRF, delayed
        else:
            pool_surround = (self.N_matrix[N_RF:2*N_RF, :] @ pool_drive
                             if N_SETS >= 2 else np.zeros(N_RF))

        # cRF pathway: the surround's contribution arrives surround_delay seconds late. At
        # n_lag==0 (the default), reuse surround_msg_now directly instead of run_simulation's
        # once-per-step buffer sample - otherwise pool_cRF would only agree with pool_surround at
        # the k1 evaluation point and silently diverge at k2/k3/k4 (the buffer is frozen for the
        # whole outer step, this live value isn't), which would make surround_delay=0.0 NOT be an
        # exact reproduction of the pre-delay model. For n_lag>0 there is no live "delayed" value
        # to sample mid-substep, so the buffer is used as designed.
        surround_term_for_cRF = surround_msg_now if self.n_lag == 0 else surround_msg_delayed   # Eq. du_delay
        pool_cRF = own_cRF_term + surround_term_for_cRF

        # ORGaNICs equations taken from Asit's Heirarchical Model (with gain feedback)
        dy_dt = (-y + input_drive + recurrent_drive - full_gain_feedback) / self.tau_y
        if self.noise_kind != 'none' and self.noise_loc == 'membrane':
            dy_dt = dy_dt + self._noise_eta / self.tau_y    # Eq. noise: membrane noise current
        du_cRF_dt = (-u_cRF + sigma_term + pool_cRF) / self.tau_u
        du_surround_dt = (-u_surround + sigma_term + pool_surround) / self.tau_u
        # -a + u+ + a*u+ per Asit's equation (DC_a_dynamics: -a + u+ + a⊙u+ + alpha*du/dt) --
        # raw a, not a_plus, in the multiplicative term (CHANGED FROM (1+a_plus)*u_plus).
        # Asit's own alpha=0, so the additive alpha*du/dt term is correctly absent here, not
        # a missing term.
        da_cRF_dt = (-a_cRF + (1 + a_cRF) * u_plus_cRF) / self.tau_a
        da_surround_dt = (-a_surround + (1 + a_surround) * u_plus_surround) / self.tau_a

        deriv = np.concatenate([dy_dt, du_cRF_dt, du_surround_dt, da_cRF_dt, da_surround_dt,
                                dg_cRF_dt, dg_surround_dt, dv_cRF_dt, dv_surround_dt,
                                dmu_cRF_dt, dmu_surround_dt])
        if self.noise_kind == 'pal':
            # Eq. noise_syn: tau_X dX/dt = ... + f_X for X in {y, u, a, v} (f is 0 on g and mu)
            deriv = deriv + self._pal_f / self._pal_tau
        return deriv

    def j_of_state(self, state):
        '''(j_cRF, j_surround), the adaptation interneurons' input current W_yv^T sqrt(y+) as the
        right-hand side reads it at state with the currently held noise (Poisson eta or Pal et al.
        rate noise r).'''
        N_RF, N_TOT = self.N_RF, self.N_RF * self.N_SETS
        y = state[:N_TOT]
        sqrt_y_plus = np.maximum(y, 0.0)
        if self.noise_kind in ('rate', 'sqrt_rate') and self.noise_loc in ('output', 'j'):
            sqrt_y_plus = self.noisy_output(y, self._noise_eta)[1]
        elif self.noise_kind == 'pal':
            sqrt_y_plus = np.sqrt(np.maximum(sqrt_y_plus ** 2 + self._pal_r[:N_TOT], 0.0))
        j_cRF = self.frame.W.T @ sqrt_y_plus[:N_RF]
        j_surround = (self.frame.W.T @ sqrt_y_plus[N_RF:2*N_RF] if self.N_SETS >= 2
                      else np.zeros(self.frame.K))
        return j_cRF, j_surround

    def run_simulation(self, stimulus_stream, initial_state=None, surround_msg_baseline=0.0):
        '''surround_msg_baseline: value to use for the delayed cross pooling signals (see
        _delay_msgs) for as long as fewer than n_lag steps have elapsed - i.e. before there has
        been time for a real delayed reading to exist. Only read when surround_delay>0 (n_lag==0
        never reads the buffers - see _derivatives). Accepted forms:
          scalar      both messages held at this value (default 0.0: "nothing arrives yet");
          (2, N_RF)   row 0 the surround -> cRF message, row 1 the cRF -> surround message, e.g.
                      dyn._delay_msgs(dyn.last_state) after a calibration run driven by a
                      flat/non-adapting stimulus (response_tools.settled_surround_msg), so the
                      pre-arrival window is continuous with the pre-adaptor operating regime;
          (N_RF,)     surround -> cRF message only - accepted only with the one-way delay
                      (symmetric_delay=False), since the cRF -> surround message would be undefined;
          'continue'  the messages of the last n_lag steps of the previous run_simulation call
                      (self.delay_tail, (2, N_RF, n_lag)), so a run split into chunks
                      (initial_state=self.last_state) has the same delay line as one long run.
        With the symmetric delay, the cRF -> surround messages are kept as self.cRF_msg_hist
        (N_RF, n_steps); the returned surround_msg_hist is the surround -> cRF one, as before.'''
        N, n_steps = stimulus_stream.shape
        N_TOT = self.N_RF * self.N_SETS
        K = self.frame.K
        N_RF = self.N_RF
        n_lag = self.n_lag

        assert N == N_TOT, (
            f"stimulus_stream has {N} rows but N_RF*N_SETS={N_TOT} - "
            f"generate it with matching N_RF/N_SETS."
        )

        if initial_state is not None:
            state = initial_state.copy()
        else:
            state = np.zeros(self.state_size)

        # Tracking histories for later analysis + figures
        y_hist = np.zeros((N_TOT, n_steps))
        u_cRF_hist = np.zeros((N_RF, n_steps))
        u_surround_hist = np.zeros((N_RF, n_steps))
        a_cRF_hist = np.zeros((N_RF, n_steps))
        a_surround_hist = np.zeros((N_RF, n_steps))
        g_cRF_hist = np.zeros((K, n_steps))
        g_surround_hist = np.zeros((K, n_steps))
        v_cRF_hist = np.zeros((K, n_steps))
        v_surround_hist = np.zeros((K, n_steps))
        mu_cRF_hist = np.zeros((K, n_steps))
        mu_surround_hist = np.zeros((K, n_steps))

        # Delayed-surround-message buffer (see _derivatives/_surround_msg). surround_msg_hist[:, t]
        # holds the surround's contribution to each cRF neuron's pool, computed from the state AFTER
        # step t's RK4 update - read back n_lag steps later, held at surround_msg_baseline (scalar
        # or (N_RF,)) before that.
        surround_msg_hist = np.zeros((N_RF, n_steps))
        # Eq. du_delay: cRF -> surround buffer, same convention, used only with the symmetric delay.
        delay_cRF = self.delays_cRF_msg
        surround_msg_base, cRF_msg_base = surround_msg_baseline, None
        tail = None   # (2, N_RF, n_lag): messages of the n_lag steps before this call, if continuing
        if isinstance(surround_msg_baseline, str):
            assert surround_msg_baseline == 'continue', surround_msg_baseline
            surround_msg_base = 0.0   # never read: n_lag == 0, or the tail below is used
            if n_lag > 0:
                tail = getattr(self, 'delay_tail', None)
                assert tail is not None and tail.shape == (2, N_RF, n_lag), (
                    "surround_msg_baseline='continue' needs a previous run_simulation call with the same delay")
                # a one-way run leaves no cRF -> surround line to continue (its row 1 is zeros)
                assert self._delay_tail_symmetric == delay_cRF, (
                    "surround_msg_baseline='continue' needs the previous call to use the same delay mode "
                    "(symmetric / one-way)")
        else:
            base = np.asarray(surround_msg_baseline, dtype=float)
            if base.ndim == 2:
                assert base.shape == (2, N_RF), f"surround_msg_baseline must be (2, {N_RF}) (got {base.shape})"
                surround_msg_base, cRF_msg_base = base[0], base[1]
            elif base.ndim == 0:
                cRF_msg_base = base
            elif delay_cRF:
                raise ValueError("symmetric surround delay: surround_msg_baseline must be a scalar or "
                                 "(2, N_RF), both messages (see _delay_msgs / settled_surround_msg)")
        if delay_cRF:
            cRF_msg_hist = np.zeros((N_RF, n_steps))
        cRF_msg_delayed = None

        # Optional (self.record_j): the input current j the gain pathway read at the end of every
        # step (j_of_state), kept as self.j_cRF_hist / self.j_surround_hist (K, n_steps).
        record_j = getattr(self, 'record_j', False)
        if record_j:
            j_cRF_hist = np.zeros((K, n_steps))
            j_surround_hist = np.zeros((K, n_steps))

        mode_str = "Adaptive"
        print(f"Running {mode_str} Simulation ({n_steps} steps)...")
        t0 = time.time()

        for t in tqdm(range(n_steps)):
            z_t = stimulus_stream[:, t]
            lag_idx = t - n_lag
            if tail is not None and lag_idx < 0:   # continuing: message from the previous call
                surround_msg_delayed = tail[0, :, t]
                if delay_cRF:
                    cRF_msg_delayed = tail[1, :, t]
            else:
                surround_msg_delayed = surround_msg_hist[:, lag_idx] if lag_idx >= 0 else surround_msg_base
                if delay_cRF:
                    cRF_msg_delayed = cRF_msg_hist[:, lag_idx] if lag_idx >= 0 else cRF_msg_base

            # Eq. noise: new spike-count noise at the start of every bin, held for the whole bin
            if self.noise_kind in ('rate', 'sqrt_rate') and t % self.noise_bin_steps == 0:
                if not np.all(np.isfinite(state)):
                    raise FloatingPointError(
                        f"state non-finite by step {t} under {self.noise_kind!r} noise "
                        f"(F = {self.noise_fano:g}): likely u+ >= 1, where Eq. da has no fixed point")
                self._sample_noise(state)

            # RK4 Simulation
            k1 = self._derivatives(state, z_t, surround_msg_delayed, cRF_msg_delayed)
            k2 = self._derivatives(state + 0.5 * self.dt * k1, z_t, surround_msg_delayed, cRF_msg_delayed)
            k3 = self._derivatives(state + 0.5 * self.dt * k2, z_t, surround_msg_delayed, cRF_msg_delayed)
            k4 = self._derivatives(state + self.dt * k3, z_t, surround_msg_delayed, cRF_msg_delayed)

            state += (self.dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

            if self.gains_nonneg:
                # g_cRF and g_surround are contiguous in the state layout - clamp both in one call.
                state[self._off_g_cRF:self._off_g_cRF+2*K] = np.maximum(state[self._off_g_cRF:self._off_g_cRF+2*K], 0)

            y_hist[:, t] = np.maximum(state[0:N_TOT], 0)
            u_cRF_hist[:, t] = state[self._off_u_cRF:self._off_u_cRF+N_RF]
            u_surround_hist[:, t] = state[self._off_u_surround:self._off_u_surround+N_RF]
            a_cRF_hist[:, t] = state[self._off_a_cRF:self._off_a_cRF+N_RF]
            a_surround_hist[:, t] = state[self._off_a_surround:self._off_a_surround+N_RF]
            g_cRF_hist[:, t] = state[self._off_g_cRF:self._off_g_cRF+K]
            g_surround_hist[:, t] = state[self._off_g_surround:self._off_g_surround+K]
            v_cRF_hist[:, t] = state[self._off_v_cRF:self._off_v_cRF+K]
            v_surround_hist[:, t] = state[self._off_v_surround:self._off_v_surround+K]
            mu_cRF_hist[:, t] = state[self._off_mu_cRF:self._off_mu_cRF+K]
            mu_surround_hist[:, t] = state[self._off_mu_surround:self._off_mu_surround+K]

            surround_msg_hist[:, t] = self._surround_msg(state)
            if delay_cRF:
                cRF_msg_hist[:, t] = self._cRF_msg(state)
            if record_j:   # with the noise held during this step, before it advances
                j_cRF_hist[:, t], j_surround_hist[:, t] = self.j_of_state(state)

            if self.noise_kind == 'pal':   # Eqs. noise_syn, noise_rate: advance f and r to the next step
                if not np.all(np.isfinite(state)):
                    raise FloatingPointError(f"state non-finite by step {t} under Pal et al. noise")
                self._advance_pal_noise(state)

        print(f"Simulation complete in {time.time() - t0:.2f}s.")
        if record_j:
            self.j_cRF_hist, self.j_surround_hist = j_cRF_hist, j_surround_hist
        self.cRF_msg_hist = cRF_msg_hist if delay_cRF else None
        # Delay line for surround_msg_baseline='continue': the messages of the last n_lag steps
        # (a call shorter than n_lag keeps the older part of the previous line or baseline).
        if n_lag > 0:
            msgs = np.stack([surround_msg_hist, cRF_msg_hist if delay_cRF else np.zeros_like(surround_msg_hist)])
            if tail is not None:
                before = tail
            else:
                before = np.empty((2, N_RF, n_lag))
                before[0] = np.broadcast_to(np.asarray(surround_msg_base, float).reshape(-1, 1), (N_RF, n_lag)) \
                    if np.ndim(surround_msg_base) else float(surround_msg_base)
                before[1] = 0.0 if cRF_msg_base is None else (
                    np.broadcast_to(np.asarray(cRF_msg_base, float).reshape(-1, 1), (N_RF, n_lag))
                    if np.ndim(cRF_msg_base) else float(cRF_msg_base))
            self.delay_tail = np.concatenate([before, msgs], axis=2)[:, :, -n_lag:].copy()
        else:
            self.delay_tail = None
        self._delay_tail_symmetric = delay_cRF
        self.last_state = state.copy()
        return (y_hist, u_cRF_hist, u_surround_hist, a_cRF_hist, a_surround_hist,
                g_cRF_hist, g_surround_hist, v_cRF_hist, v_surround_hist,
                mu_cRF_hist, mu_surround_hist, surround_msg_hist)

