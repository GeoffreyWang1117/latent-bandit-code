"""
Synthetic HMM Environment for Theory Verification
===================================================
Controllable parameters:
- N: number of hidden states
- mixing_time (via spectral gap γ_A of transition matrix A)
- emission_gap Δ_em (separation between emission means)
- observation_noise σ_obs
- misspecification_level ε (for Theorem 2 verification)

Provides ground-truth posteriors for belief error measurement.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict
from scipy.stats import multivariate_normal
from scipy.linalg import eig


@dataclass
class SyntheticHMMConfig:
    """Configuration for synthetic HMM environment."""
    n_states: int = 2
    obs_dim: int = 3
    n_arms: int = 2  # small LLM vs large LLM
    context_dim: int = 0  # computed: n_states + obs_dim + 1 (budget)

    # Transition matrix control
    spectral_gap: float = 0.3  # γ_A: larger = faster mixing
    # mixing_time ≈ 1/γ_A * log(1/ε)

    # Emission control
    emission_gap: float = 1.0  # Δ_em: L2 distance between state means
    emission_noise: float = 0.25  # σ_obs

    # Reward model (linear)
    reward_noise: float = 0.1  # σ_r
    cost_tradeoff: float = 0.5  # μ in cost-quality tradeoff

    # Arm costs
    arm_costs: Tuple[float, ...] = (0.0001, 0.0005)

    # Misspecification
    misspec_type: str = "none"  # "none", "gaussian_noise", "gmm", "nonlinear"
    misspec_level: float = 0.0  # ε: controls misspecification severity

    seed: int = 42

    def __post_init__(self):
        self.context_dim = self.n_states + self.obs_dim + 1


def build_transition_matrix(n_states: int, spectral_gap: float) -> np.ndarray:
    """Build ergodic transition matrix with specified spectral gap.

    For N states, constructs A such that:
    - Stationary distribution is uniform
    - Second largest eigenvalue magnitude = 1 - spectral_gap
    - A is doubly stochastic (uniform stationary)
    """
    # Self-loop probability that gives desired spectral gap
    # For a symmetric chain: λ_2 = 1 - N*p_off/(N-1) where p_off = (1-p_self)
    # spectral_gap = 1 - λ_2 = N*p_off/(N-1)
    # p_off = spectral_gap * (N-1) / N
    # p_self = 1 - p_off

    if n_states == 1:
        return np.array([[1.0]])

    p_off = spectral_gap * (n_states - 1) / n_states
    p_off = np.clip(p_off, 0.01, 0.99)
    p_self = 1.0 - p_off

    A = np.full((n_states, n_states), p_off / (n_states - 1))
    np.fill_diagonal(A, p_self)

    # Normalize rows
    A = A / A.sum(axis=1, keepdims=True)
    return A


def build_emission_means(n_states: int, obs_dim: int, emission_gap: float) -> np.ndarray:
    """Build emission means with specified pairwise L2 gap.

    Places means on vertices of a simplex scaled by emission_gap.
    """
    means = np.zeros((n_states, obs_dim))

    if n_states == 2:
        # Two states: means at ±Δ/2 along first axis
        means[0, 0] = -emission_gap / 2
        means[1, 0] = emission_gap / 2
    else:
        # General: use simplex vertices in obs_dim space
        for i in range(n_states):
            if i < obs_dim:
                means[i, i] = emission_gap
            else:
                # Extra states: random direction, same distance
                rng = np.random.RandomState(42 + i)
                direction = rng.randn(obs_dim)
                direction /= np.linalg.norm(direction)
                means[i] = direction * emission_gap

    return means


def compute_mixing_time(A: np.ndarray, eps: float = 0.01) -> float:
    """Compute mixing time: min t such that max_i ||A^t[i,:] - π|| < eps."""
    eigenvalues = np.abs(eig(A)[0])
    eigenvalues.sort()
    lambda2 = eigenvalues[-2]  # second largest
    if lambda2 >= 1.0:
        return float('inf')
    spectral_gap = 1.0 - lambda2
    # Upper bound: t_mix ≤ (1/γ) * ln(1/eps)
    return np.log(1.0 / eps) / spectral_gap


class SyntheticHMMEnv:
    """Synthetic HMM environment with ground-truth access."""

    def __init__(self, config: SyntheticHMMConfig):
        self.config = config
        self.rng = np.random.RandomState(config.seed)

        # Build HMM parameters
        self.A = build_transition_matrix(config.n_states, config.spectral_gap)
        self.pi = np.ones(config.n_states) / config.n_states  # uniform
        self.emission_means = build_emission_means(
            config.n_states, config.obs_dim, config.emission_gap
        )
        self.emission_cov = config.emission_noise**2 * np.eye(config.obs_dim)

        # Compute ground-truth mixing time
        self.mixing_time = compute_mixing_time(self.A)

        # Build true reward parameters (per arm)
        # θ_a ∈ R^context_dim, context = [belief; obs; budget_ratio]
        self._build_reward_params()

        # State
        self.t = 0
        self.state = self.rng.choice(config.n_states, p=self.pi)
        self.budget_remaining = 1.0

        # History for ground-truth posterior computation
        self.observations: List[np.ndarray] = []
        self.states: List[int] = []
        self.true_beliefs: List[np.ndarray] = []
        self._current_alpha: Optional[np.ndarray] = None  # incremental forward

    def _build_reward_params(self):
        """Build linear reward parameters for each arm.

        Arm 0 (weak/cheap): moderate quality, low cost
        Arm 1 (strong/expensive): high quality for complex, low for simple
        """
        d = self.config.context_dim
        N = self.config.n_states

        self.theta_star = np.zeros((self.config.n_arms, d))

        # Arm 0 (weak model): quality depends less on state
        self.theta_star[0, :N] = 0.6  # moderate regardless of belief
        self.theta_star[0, N:N + self.config.obs_dim] = 0.1

        # Arm 1 (strong model): quality high when complex state
        self.theta_star[1, :N] = np.linspace(0.5, 0.9, N)  # better for complex
        self.theta_star[1, N:N + self.config.obs_dim] = 0.2

        # Budget ratio dimension
        self.theta_star[0, -1] = 0.0
        self.theta_star[1, -1] = 0.0

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        """Reset environment. Returns first observation."""
        if seed is not None:
            self.rng = np.random.RandomState(seed)
        self.t = 0
        self.state = self.rng.choice(self.config.n_states, p=self.pi)
        self.budget_remaining = 1.0
        self.observations = []
        self.states = []
        self.true_beliefs = []
        self._current_alpha = None

        obs = self._emit()
        self.observations.append(obs)
        self.states.append(self.state)

        # Compute initial true belief (incremental)
        belief = self._update_true_belief_incremental(obs)
        self.true_beliefs.append(belief)

        return obs

    def _emit(self) -> np.ndarray:
        """Generate observation from current state (possibly misspecified)."""
        mean = self.emission_means[self.state]

        if self.config.misspec_type == "none":
            obs = self.rng.multivariate_normal(mean, self.emission_cov)
        elif self.config.misspec_type == "gaussian_noise":
            # Add extra noise beyond what the model assumes
            extra_noise = self.config.misspec_level * self.rng.randn(self.config.obs_dim)
            obs = self.rng.multivariate_normal(mean, self.emission_cov) + extra_noise
        elif self.config.misspec_type == "gmm":
            # True emission is a mixture of Gaussians, model assumes single Gaussian
            if self.rng.rand() < self.config.misspec_level:
                # With prob ε, emit from a shifted component
                shift = self.rng.randn(self.config.obs_dim) * self.config.emission_gap * 0.5
                obs = self.rng.multivariate_normal(mean + shift, self.emission_cov)
            else:
                obs = self.rng.multivariate_normal(mean, self.emission_cov)
        elif self.config.misspec_type == "nonlinear":
            # True emission has nonlinear transformation
            obs = self.rng.multivariate_normal(mean, self.emission_cov)
            obs = obs + self.config.misspec_level * np.sin(obs * 3.0)
        else:
            obs = self.rng.multivariate_normal(mean, self.emission_cov)

        return obs

    def _update_true_belief_incremental(self, obs: np.ndarray) -> np.ndarray:
        """Incremental forward filtering: O(N^2) per step instead of O(T*N^2)."""
        N = self.config.n_states

        if self._current_alpha is None:
            # First observation
            alpha = np.array([
                self.pi[j] * multivariate_normal.pdf(
                    obs, self.emission_means[j], self.emission_cov
                ) for j in range(N)
            ])
        else:
            # Predict + update
            predicted = self.A.T @ self._current_alpha
            likelihoods = np.array([
                multivariate_normal.pdf(obs, self.emission_means[j], self.emission_cov)
                for j in range(N)
            ])
            alpha = predicted * likelihoods

        alpha /= alpha.sum() + 1e-300
        self._current_alpha = alpha
        return alpha.copy()

    def step(self, action: int) -> Tuple[float, np.ndarray, dict]:
        """Take action, get reward, transition to next state.

        Returns: (reward, next_obs, info_dict)
        """
        # Build context
        true_belief = self.true_beliefs[-1] if self.true_beliefs else self.pi
        obs = self.observations[-1]
        context = np.concatenate([true_belief, obs, [self.budget_remaining]])

        # Compute reward
        expected_reward = context @ self.theta_star[action]
        reward = expected_reward + self.config.reward_noise * self.rng.randn()
        reward = np.clip(reward, 0.0, 1.0)

        # Compute optimal action reward (for regret)
        optimal_rewards = []
        for a in range(self.config.n_arms):
            r_a = context @ self.theta_star[a] - self.config.cost_tradeoff * self.config.arm_costs[a]
            optimal_rewards.append(r_a)
        optimal_action = int(np.argmax(optimal_rewards))
        optimal_value = context @ self.theta_star[optimal_action]

        chosen_value = context @ self.theta_star[action]
        instantaneous_regret = (
            (optimal_value - self.config.cost_tradeoff * self.config.arm_costs[optimal_action])
            - (chosen_value - self.config.cost_tradeoff * self.config.arm_costs[action])
        )
        instantaneous_regret = max(0.0, instantaneous_regret)

        # Update budget
        self.budget_remaining -= self.config.arm_costs[action]
        self.budget_remaining = max(0.0, self.budget_remaining)

        # State transition
        self.state = self.rng.choice(
            self.config.n_states, p=self.A[self.state]
        )
        self.t += 1

        # New observation
        new_obs = self._emit()
        self.observations.append(new_obs)
        self.states.append(self.state)

        # Compute new true belief (incremental O(N^2))
        true_belief_new = self._update_true_belief_incremental(new_obs)
        self.true_beliefs.append(true_belief_new)

        info = {
            "true_state": self.state,
            "true_belief": true_belief_new.copy(),
            "optimal_action": optimal_action,
            "instantaneous_regret": instantaneous_regret,
            "context": context.copy(),
        }

        return reward, new_obs, info

    def get_mixing_time(self) -> float:
        return self.mixing_time

    def get_spectral_gap(self) -> float:
        eigenvalues = np.abs(eig(self.A)[0])
        eigenvalues.sort()
        return 1.0 - eigenvalues[-2]

    def get_min_emission_gap(self) -> float:
        """Minimum pairwise L2 distance between emission means."""
        N = self.config.n_states
        min_gap = float('inf')
        for i in range(N):
            for j in range(i + 1, N):
                gap = np.linalg.norm(self.emission_means[i] - self.emission_means[j])
                min_gap = min(min_gap, gap)
        return min_gap


class GaussianFilter:
    """Gaussian emission HMM forward filter (what the algorithm uses)."""

    def __init__(self, n_states: int, obs_dim: int,
                 A: np.ndarray, pi: np.ndarray,
                 emission_means: np.ndarray, emission_std: float):
        self.n_states = n_states
        self.obs_dim = obs_dim
        self.A = A.copy()
        self.belief = pi.copy()
        self.emission_means = emission_means.copy()
        self.emission_cov = emission_std**2 * np.eye(obs_dim)

    def reset(self, pi: Optional[np.ndarray] = None):
        if pi is not None:
            self.belief = pi.copy()
        else:
            self.belief = np.ones(self.n_states) / self.n_states

    def update(self, obs: np.ndarray) -> np.ndarray:
        """Forward filtering step. Returns updated belief."""
        # Predict
        predicted = self.A.T @ self.belief

        # Update with observation likelihood
        likelihoods = np.array([
            multivariate_normal.pdf(obs, self.emission_means[j], self.emission_cov)
            for j in range(self.n_states)
        ])
        self.belief = predicted * likelihoods
        self.belief /= self.belief.sum() + 1e-300

        return self.belief.copy()


class ContextualThompsonSampling:
    """Contextual Thompson Sampling with Bayesian linear regression."""

    def __init__(self, n_arms: int, context_dim: int,
                 prior_var: float = 1.0, noise_var: float = 0.1):
        self.n_arms = n_arms
        self.d = context_dim
        self.noise_var = noise_var

        # Per-arm Bayesian linear regression
        self.Lambda = [np.eye(self.d) / prior_var for _ in range(n_arms)]
        self.mu = [np.zeros(self.d) for _ in range(n_arms)]
        self.b = [np.zeros(self.d) for _ in range(n_arms)]

    def select_arm(self, context: np.ndarray, rng: np.random.RandomState) -> int:
        """Thompson Sampling: sample θ ~ posterior, pick argmax z'θ."""
        scores = []
        for a in range(self.n_arms):
            Lambda_inv = np.linalg.solve(self.Lambda[a], np.eye(self.d))
            theta_sample = rng.multivariate_normal(self.mu[a], self.noise_var * Lambda_inv)
            scores.append(context @ theta_sample)
        return int(np.argmax(scores))

    def update(self, arm: int, context: np.ndarray, reward: float):
        """Bayesian posterior update."""
        z = context.reshape(-1, 1)
        self.Lambda[arm] = self.Lambda[arm] + z @ z.T / self.noise_var
        self.b[arm] = self.b[arm] + context * reward / self.noise_var
        self.mu[arm] = np.linalg.solve(self.Lambda[arm], self.b[arm])


class ContextualLinUCB:
    """LinUCB baseline for comparison."""

    def __init__(self, n_arms: int, context_dim: int, alpha: float = 1.0):
        self.n_arms = n_arms
        self.d = context_dim
        self.alpha = alpha

        self.V = [np.eye(self.d) for _ in range(n_arms)]
        self.b = [np.zeros(self.d) for _ in range(n_arms)]
        self.theta = [np.zeros(self.d) for _ in range(n_arms)]

    def select_arm(self, context: np.ndarray, rng: np.random.RandomState = None) -> int:
        scores = []
        for a in range(self.n_arms):
            V_inv = np.linalg.solve(self.V[a], np.eye(self.d))
            ucb = context @ self.theta[a] + self.alpha * np.sqrt(context @ V_inv @ context)
            scores.append(ucb)
        return int(np.argmax(scores))

    def update(self, arm: int, context: np.ndarray, reward: float):
        z = context.reshape(-1, 1)
        self.V[arm] = self.V[arm] + z @ z.T
        self.b[arm] = self.b[arm] + context * reward
        self.theta[arm] = np.linalg.solve(self.V[arm], self.b[arm])


class EpsilonGreedy:
    """ε-greedy baseline."""

    def __init__(self, n_arms: int, context_dim: int, epsilon: float = 0.1):
        self.n_arms = n_arms
        self.d = context_dim
        self.epsilon = epsilon
        self.V = [np.eye(self.d) for _ in range(n_arms)]
        self.b = [np.zeros(self.d) for _ in range(n_arms)]
        self.theta = [np.zeros(self.d) for _ in range(n_arms)]

    def select_arm(self, context: np.ndarray, rng: np.random.RandomState) -> int:
        if rng.rand() < self.epsilon:
            return rng.randint(self.n_arms)
        scores = [context @ self.theta[a] for a in range(self.n_arms)]
        return int(np.argmax(scores))

    def update(self, arm: int, context: np.ndarray, reward: float):
        z = context.reshape(-1, 1)
        self.V[arm] = self.V[arm] + z @ z.T
        self.b[arm] = self.b[arm] + context * reward
        self.theta[arm] = np.linalg.solve(self.V[arm], self.b[arm])


def compute_belief_error(true_belief: np.ndarray, estimated_belief: np.ndarray) -> float:
    """Total variation distance between true and estimated beliefs."""
    return 0.5 * np.sum(np.abs(true_belief - estimated_belief))


def compute_kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """KL(p || q) for discrete distributions."""
    p_safe = np.clip(p, 1e-10, 1.0)
    q_safe = np.clip(q, 1e-10, 1.0)
    return np.sum(p_safe * np.log(p_safe / q_safe))
