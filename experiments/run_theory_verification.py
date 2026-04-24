"""
Theory Verification Experiments
================================
Experiment 1: Regret vs T for different mixing times / emission gaps (Theorem 1)
Experiment 2: Misspecification level vs regret inflation (Theorem 2)
Experiment 3: BIC consistency — does BIC-optimal N minimize regret?
Experiment 4: Calibration & ablation (belief vs no-belief, TS vs LinUCB vs ε-greedy)

All experiments use the synthetic HMM environment with ground-truth access.
Results saved as JSON with full metadata for reproducibility.
"""

import sys
import numpy as np
import json
import time
import os
from pathlib import Path
from functools import partial
print = partial(print, flush=True)  # force flush
from datetime import datetime
from typing import Dict, List, Any
from itertools import product

from synthetic_hmm_env import (
    SyntheticHMMConfig, SyntheticHMMEnv,
    GaussianFilter, ContextualThompsonSampling, ContextualLinUCB,
    EpsilonGreedy, compute_belief_error, compute_kl_divergence,
    build_transition_matrix, compute_mixing_time,
)

RESULTS_DIR = Path(__file__).parent / "results" / "theory_verification"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_single_episode(
    env: SyntheticHMMEnv,
    hmm_filter: GaussianFilter,
    bandit,
    T: int,
    use_belief: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run one episode of T steps, collect all metrics."""
    rng = np.random.RandomState(seed)
    obs = env.reset(seed=seed)
    hmm_filter.reset()

    cumulative_regret = 0.0
    cumulative_reward = 0.0
    belief_errors_tv = []
    belief_errors_kl = []
    regrets = []
    rewards = []
    actions = []
    cum_regret_trace = []

    for t in range(T):
        # Get estimated belief
        est_belief = hmm_filter.update(obs)

        # Build context
        if use_belief:
            context = np.concatenate([est_belief, obs, [env.budget_remaining]])
        else:
            # Ablation: no belief, use uniform
            uniform = np.ones(env.config.n_states) / env.config.n_states
            context = np.concatenate([uniform, obs, [env.budget_remaining]])

        # Select arm
        action = bandit.select_arm(context, rng)

        # Step environment
        reward, next_obs, info = env.step(action)

        # Update bandit
        bandit.update(action, context, reward)

        # Record metrics
        true_belief = info["true_belief"]
        tv_err = compute_belief_error(true_belief, est_belief)
        kl_err = compute_kl_divergence(true_belief, est_belief)

        belief_errors_tv.append(float(tv_err))
        belief_errors_kl.append(float(kl_err))
        regrets.append(float(info["instantaneous_regret"]))
        rewards.append(float(reward))
        actions.append(int(action))

        cumulative_regret += info["instantaneous_regret"]
        cumulative_reward += reward
        cum_regret_trace.append(float(cumulative_regret))

        obs = next_obs

    return {
        "cumulative_regret": float(cumulative_regret),
        "cumulative_reward": float(cumulative_reward),
        "mean_belief_error_tv": float(np.mean(belief_errors_tv)),
        "mean_belief_error_kl": float(np.mean(belief_errors_kl)),
        "cum_belief_error": float(np.sum(belief_errors_tv)),
        "regret_trace": cum_regret_trace,
        "belief_error_trace": belief_errors_tv,
        "reward_trace": rewards,
        "escalation_rate": float(np.mean(actions)),
        "T": T,
    }


def experiment1_regret_vs_mixing_and_gap():
    """Experiment 1: Verify Theorem 1 — regret depends on mixing time & emission gap.

    Sweep over:
    - spectral_gap ∈ {0.05, 0.1, 0.2, 0.4, 0.8} (mixing times ~92, 46, 23, 12, 6)
    - emission_gap ∈ {0.3, 0.5, 1.0, 2.0, 4.0}
    - T = 5000, seeds = 20
    """
    print("=" * 60)
    print("EXPERIMENT 1: Regret vs Mixing Time & Emission Gap")
    print("=" * 60)

    spectral_gaps = [0.05, 0.1, 0.3, 0.6]
    emission_gaps = [0.3, 1.0, 2.0, 4.0]
    T = 2000
    n_seeds = 10
    n_states = 2

    results = {
        "experiment": "regret_vs_mixing_and_gap",
        "T": T,
        "n_seeds": n_seeds,
        "n_states": n_states,
        "spectral_gaps": spectral_gaps,
        "emission_gaps": emission_gaps,
        "data": [],
    }

    total_runs = len(spectral_gaps) * len(emission_gaps) * n_seeds
    run_idx = 0

    for sg in spectral_gaps:
        for eg in emission_gaps:
            config = SyntheticHMMConfig(
                n_states=n_states,
                obs_dim=3,
                spectral_gap=sg,
                emission_gap=eg,
                emission_noise=0.25,
                reward_noise=0.1,
            )
            mixing_time = compute_mixing_time(
                build_transition_matrix(n_states, sg)
            )

            seed_results = []
            for seed in range(n_seeds):
                run_idx += 1
                if run_idx % 50 == 0:
                    print(f"  Run {run_idx}/{total_runs}")

                env = SyntheticHMMEnv(SyntheticHMMConfig(
                    n_states=n_states, obs_dim=3,
                    spectral_gap=sg, emission_gap=eg,
                    emission_noise=0.25, reward_noise=0.1,
                    seed=seed * 1000 + 1,
                ))
                hmm_filter = GaussianFilter(
                    n_states, 3, env.A, env.pi,
                    env.emission_means, config.emission_noise,
                )
                bandit = ContextualThompsonSampling(
                    n_arms=2, context_dim=config.context_dim,
                    prior_var=1.0, noise_var=config.reward_noise,
                )

                ep = run_single_episode(env, hmm_filter, bandit, T, seed=seed * 1000 + 1)
                seed_results.append(ep["cumulative_regret"])

            mean_regret = float(np.mean(seed_results))
            std_regret = float(np.std(seed_results))

            # Theoretical upper bound (simplified): C * (sqrt(dKT*logT) + t_mix * Phi)
            d = config.context_dim
            K = 2
            theory_term1 = np.sqrt(d * K * T * np.log(T))
            # Phi(Δ_em) ≈ N * exp(-Δ_em^2 / (2*σ^2))
            phi = n_states * np.exp(-eg**2 / (2 * config.emission_noise**2))
            theory_term2 = mixing_time * phi * np.sqrt(T)
            # Scale to match empirical (find C empirically)
            theory_bound_raw = theory_term1 + theory_term2

            entry = {
                "spectral_gap": sg,
                "emission_gap": eg,
                "mixing_time": float(mixing_time),
                "mean_regret": mean_regret,
                "std_regret": std_regret,
                "all_regrets": seed_results,
                "theory_term1": float(theory_term1),
                "theory_term2": float(theory_term2),
                "theory_bound_raw": float(theory_bound_raw),
                "phi_emission": float(phi),
            }
            results["data"].append(entry)
            print(f"  γ={sg:.2f} Δ={eg:.1f} t_mix={mixing_time:.1f} "
                  f"regret={mean_regret:.1f}±{std_regret:.1f} "
                  f"Φ={phi:.4f}")

    return results


def experiment2_misspecification():
    """Experiment 2: Verify Theorem 2 — misspecification → regret inflation.

    Fix mixing/gap, sweep misspecification level:
    - misspec_type ∈ {"gaussian_noise", "gmm", "nonlinear"}
    - misspec_level ∈ {0.0, 0.1, 0.2, 0.5, 1.0, 2.0}
    - T = 5000, seeds = 20
    """
    print("\n" + "=" * 60)
    print("EXPERIMENT 2: Misspecification → Regret Inflation")
    print("=" * 60)

    misspec_types = ["gaussian_noise", "gmm", "nonlinear"]
    misspec_levels = [0.0, 0.1, 0.3, 0.7, 1.5]
    T = 2000
    n_seeds = 10

    results = {
        "experiment": "misspecification_regret",
        "T": T,
        "n_seeds": n_seeds,
        "misspec_types": misspec_types,
        "misspec_levels": misspec_levels,
        "data": [],
    }

    for mtype in misspec_types:
        for mlevel in misspec_levels:
            seed_regrets = []
            seed_belief_errors = []
            seed_cum_belief_errors = []

            for seed in range(n_seeds):
                config = SyntheticHMMConfig(
                    n_states=2, obs_dim=3,
                    spectral_gap=0.3, emission_gap=1.0,
                    emission_noise=0.25, reward_noise=0.1,
                    misspec_type=mtype, misspec_level=mlevel,
                    seed=seed * 1000 + 2,
                )
                env = SyntheticHMMEnv(config)

                # Filter uses the ASSUMED model (no misspecification)
                hmm_filter = GaussianFilter(
                    2, 3, env.A, env.pi,
                    env.emission_means, config.emission_noise,
                )
                bandit = ContextualThompsonSampling(
                    n_arms=2, context_dim=config.context_dim,
                    prior_var=1.0, noise_var=config.reward_noise,
                )

                ep = run_single_episode(env, hmm_filter, bandit, T, seed=seed * 1000 + 2)
                seed_regrets.append(ep["cumulative_regret"])
                seed_belief_errors.append(ep["mean_belief_error_tv"])
                seed_cum_belief_errors.append(ep["cum_belief_error"])

            entry = {
                "misspec_type": mtype,
                "misspec_level": mlevel,
                "mean_regret": float(np.mean(seed_regrets)),
                "std_regret": float(np.std(seed_regrets)),
                "mean_belief_error_tv": float(np.mean(seed_belief_errors)),
                "mean_cum_belief_error": float(np.mean(seed_cum_belief_errors)),
                "std_cum_belief_error": float(np.std(seed_cum_belief_errors)),
                "all_regrets": seed_regrets,
                "all_cum_belief_errors": seed_cum_belief_errors,
            }
            results["data"].append(entry)
            print(f"  {mtype} ε={mlevel:.1f}: regret={entry['mean_regret']:.1f}±{entry['std_regret']:.1f} "
                  f"E_T={entry['mean_cum_belief_error']:.1f}")

    return results


def experiment3_bic_consistency():
    """Experiment 3: BIC model selection consistency.

    True model has N_true states. Fit with N=1..8 and check:
    - Does BIC select N_true?
    - Does regret align with BIC-optimal N?
    """
    print("\n" + "=" * 60)
    print("EXPERIMENT 3: BIC Model Selection Consistency")
    print("=" * 60)

    true_n_states_list = [2, 3]
    fit_n_states_range = [1, 2, 3, 4, 5, 6]
    T = 1500
    n_seeds = 5

    results = {
        "experiment": "bic_consistency",
        "T": T,
        "n_seeds": n_seeds,
        "true_n_states_list": true_n_states_list,
        "fit_n_states_range": fit_n_states_range,
        "data": [],
    }

    for n_true in true_n_states_list:
        print(f"\n  True N={n_true}")
        for n_fit in fit_n_states_range:
            seed_regrets = []
            seed_lls = []

            for seed in range(n_seeds):
                # Generate data from true model
                config_true = SyntheticHMMConfig(
                    n_states=n_true, obs_dim=3,
                    spectral_gap=0.3, emission_gap=1.0,
                    emission_noise=0.25, reward_noise=0.1,
                    seed=seed * 1000 + 3,
                )
                env = SyntheticHMMEnv(config_true)

                # Filter uses n_fit states (possibly wrong)
                from synthetic_hmm_env import build_emission_means
                fit_means = build_emission_means(n_fit, 3, 1.0)
                fit_A = build_transition_matrix(n_fit, 0.3)
                fit_pi = np.ones(n_fit) / n_fit

                hmm_filter = GaussianFilter(
                    n_fit, 3, fit_A, fit_pi,
                    fit_means, config_true.emission_noise,
                )

                # Context dim changes with n_fit
                ctx_dim = n_fit + 3 + 1
                bandit = ContextualThompsonSampling(
                    n_arms=2, context_dim=ctx_dim,
                    prior_var=1.0, noise_var=config_true.reward_noise,
                )

                # Run episode
                rng = np.random.RandomState(seed * 1000 + 3)
                obs = env.reset(seed=seed * 1000 + 3)
                hmm_filter.reset()

                cumulative_regret = 0.0
                log_likelihood = 0.0

                for t in range(T):
                    est_belief = hmm_filter.update(obs)
                    context = np.concatenate([est_belief, obs, [env.budget_remaining]])
                    action = bandit.select_arm(context, rng)
                    reward, next_obs, info = env.step(action)
                    bandit.update(action, context, reward)
                    cumulative_regret += info["instantaneous_regret"]

                    # Approximate log-likelihood under fit model
                    from scipy.stats import multivariate_normal as mvn
                    ll_t = np.log(sum(
                        est_belief[j] * mvn.pdf(obs, fit_means[j],
                                                config_true.emission_noise**2 * np.eye(3))
                        for j in range(n_fit)
                    ) + 1e-300)
                    log_likelihood += ll_t
                    obs = next_obs

                seed_regrets.append(cumulative_regret)
                seed_lls.append(log_likelihood)

            # BIC = -2*LL + k*log(T)
            n_params = n_fit * n_fit + n_fit * 3 + n_fit  # A + means + pi
            mean_ll = float(np.mean(seed_lls))
            bic = -2 * mean_ll + n_params * np.log(T)

            entry = {
                "true_n_states": n_true,
                "fit_n_states": n_fit,
                "n_params": n_params,
                "mean_regret": float(np.mean(seed_regrets)),
                "std_regret": float(np.std(seed_regrets)),
                "mean_log_likelihood": mean_ll,
                "bic": float(bic),
            }
            results["data"].append(entry)
            print(f"    N_fit={n_fit}: regret={entry['mean_regret']:.1f}±{entry['std_regret']:.1f} "
                  f"BIC={bic:.1f}")

    return results


def experiment4_ablation_suite():
    """Experiment 4: Ablation & calibration experiments.

    4a. Belief vs no-belief ablation
    4b. TS vs LinUCB vs ε-greedy comparison
    4c. Context composition: [b;o] vs [o] vs [b]
    4d. Calibration metrics: ECE and CI coverage
    """
    print("\n" + "=" * 60)
    print("EXPERIMENT 4: Ablation & Calibration Suite")
    print("=" * 60)

    T = 2000
    n_seeds = 10

    results = {
        "experiment": "ablation_calibration",
        "T": T,
        "n_seeds": n_seeds,
        "sub_experiments": {},
    }

    # --- 4a: Belief vs no-belief ---
    print("\n  4a: Belief vs No-Belief")
    belief_results = {"with_belief": [], "without_belief": []}
    for seed in range(n_seeds):
        config = SyntheticHMMConfig(
            n_states=2, obs_dim=3,
            spectral_gap=0.3, emission_gap=1.0,
            seed=seed * 1000 + 4,
        )
        for use_belief in [True, False]:
            env = SyntheticHMMEnv(config)
            hmm_filter = GaussianFilter(
                2, 3, env.A, env.pi,
                env.emission_means, config.emission_noise,
            )
            bandit = ContextualThompsonSampling(
                n_arms=2, context_dim=config.context_dim,
            )
            ep = run_single_episode(env, hmm_filter, bandit, T,
                                    use_belief=use_belief, seed=seed * 1000 + 4)
            key = "with_belief" if use_belief else "without_belief"
            belief_results[key].append(ep["cumulative_regret"])

    results["sub_experiments"]["belief_ablation"] = {
        "with_belief_mean": float(np.mean(belief_results["with_belief"])),
        "with_belief_std": float(np.std(belief_results["with_belief"])),
        "without_belief_mean": float(np.mean(belief_results["without_belief"])),
        "without_belief_std": float(np.std(belief_results["without_belief"])),
        "all_with_belief": belief_results["with_belief"],
        "all_without_belief": belief_results["without_belief"],
    }
    print(f"    With belief: {results['sub_experiments']['belief_ablation']['with_belief_mean']:.1f}"
          f"±{results['sub_experiments']['belief_ablation']['with_belief_std']:.1f}")
    print(f"    Without belief: {results['sub_experiments']['belief_ablation']['without_belief_mean']:.1f}"
          f"±{results['sub_experiments']['belief_ablation']['without_belief_std']:.1f}")

    # --- 4b: TS vs LinUCB vs ε-greedy ---
    print("\n  4b: Exploration Strategy Comparison")
    strategy_results = {}
    strategy_configs = {
        "Thompson": lambda d: ContextualThompsonSampling(2, d),
        "LinUCB_a0.5": lambda d: ContextualLinUCB(2, d, alpha=0.5),
        "LinUCB_a1.0": lambda d: ContextualLinUCB(2, d, alpha=1.0),
        "LinUCB_a2.0": lambda d: ContextualLinUCB(2, d, alpha=2.0),
        "EpsGreedy_0.1": lambda d: EpsilonGreedy(2, d, epsilon=0.1),
        "EpsGreedy_0.3": lambda d: EpsilonGreedy(2, d, epsilon=0.3),
    }

    for name, make_bandit in strategy_configs.items():
        regrets = []
        regret_traces = []
        for seed in range(n_seeds):
            config = SyntheticHMMConfig(
                n_states=2, obs_dim=3,
                spectral_gap=0.3, emission_gap=1.0,
                seed=seed * 1000 + 5,
            )
            env = SyntheticHMMEnv(config)
            hmm_filter = GaussianFilter(
                2, 3, env.A, env.pi,
                env.emission_means, config.emission_noise,
            )
            bandit = make_bandit(config.context_dim)
            ep = run_single_episode(env, hmm_filter, bandit, T, seed=seed * 1000 + 5)
            regrets.append(ep["cumulative_regret"])
            if seed == 0:
                regret_traces.append(ep["regret_trace"])

        strategy_results[name] = {
            "mean_regret": float(np.mean(regrets)),
            "std_regret": float(np.std(regrets)),
            "all_regrets": regrets,
            "example_trace": regret_traces[0] if regret_traces else [],
        }
        print(f"    {name}: {strategy_results[name]['mean_regret']:.1f}"
              f"±{strategy_results[name]['std_regret']:.1f}")

    results["sub_experiments"]["strategy_comparison"] = strategy_results

    # --- 4c: Context composition ---
    print("\n  4c: Context Composition Ablation")
    context_modes = {
        "belief+obs+budget": "full",
        "obs+budget_only": "obs_only",
        "belief+budget_only": "belief_only",
    }
    context_results = {}

    for label, mode in context_modes.items():
        regrets = []
        for seed in range(n_seeds):
            config = SyntheticHMMConfig(
                n_states=2, obs_dim=3,
                spectral_gap=0.3, emission_gap=1.0,
                seed=seed * 1000 + 6,
            )
            env = SyntheticHMMEnv(config)
            hmm_filter = GaussianFilter(
                2, 3, env.A, env.pi,
                env.emission_means, config.emission_noise,
            )

            rng = np.random.RandomState(seed * 1000 + 6)
            obs = env.reset(seed=seed * 1000 + 6)
            hmm_filter.reset()

            # Context dim varies by mode
            if mode == "full":
                ctx_dim = config.context_dim
            elif mode == "obs_only":
                ctx_dim = 3 + 1
            elif mode == "belief_only":
                ctx_dim = 2 + 1

            bandit = ContextualThompsonSampling(n_arms=2, context_dim=ctx_dim)
            cumulative_regret = 0.0

            for t in range(T):
                est_belief = hmm_filter.update(obs)

                if mode == "full":
                    context = np.concatenate([est_belief, obs, [env.budget_remaining]])
                elif mode == "obs_only":
                    context = np.concatenate([obs, [env.budget_remaining]])
                elif mode == "belief_only":
                    context = np.concatenate([est_belief, [env.budget_remaining]])

                action = bandit.select_arm(context, rng)
                reward, next_obs, info = env.step(action)
                bandit.update(action, context, reward)
                cumulative_regret += info["instantaneous_regret"]
                obs = next_obs

            regrets.append(cumulative_regret)

        context_results[label] = {
            "mean_regret": float(np.mean(regrets)),
            "std_regret": float(np.std(regrets)),
            "all_regrets": regrets,
        }
        print(f"    {label}: {context_results[label]['mean_regret']:.1f}"
              f"±{context_results[label]['std_regret']:.1f}")

    results["sub_experiments"]["context_ablation"] = context_results

    # --- 4d: Calibration (CI coverage for Thompson Sampling) ---
    print("\n  4d: Calibration Metrics")
    config = SyntheticHMMConfig(
        n_states=2, obs_dim=3,
        spectral_gap=0.3, emission_gap=1.0,
        seed=42,
    )
    env = SyntheticHMMEnv(config)
    hmm_filter = GaussianFilter(
        2, 3, env.A, env.pi,
        env.emission_means, config.emission_noise,
    )

    n_arms = 2
    d = config.context_dim
    Lambda = [np.eye(d) for _ in range(n_arms)]
    mu_post = [np.zeros(d) for _ in range(n_arms)]
    b_vec = [np.zeros(d) for _ in range(n_arms)]

    rng = np.random.RandomState(42)
    obs = env.reset(seed=42)
    hmm_filter.reset()

    # Track calibration
    predicted_means = []
    predicted_stds = []
    actual_rewards = []

    for t in range(T):
        est_belief = hmm_filter.update(obs)
        context = np.concatenate([est_belief, obs, [env.budget_remaining]])

        # Thompson sample
        scores = []
        for a in range(n_arms):
            Lambda_inv = np.linalg.solve(Lambda[a], np.eye(d))
            theta_sample = rng.multivariate_normal(mu_post[a], config.reward_noise * Lambda_inv)
            scores.append(context @ theta_sample)
        action = int(np.argmax(scores))

        # Record prediction for chosen arm
        pred_mean = context @ mu_post[action]
        Lambda_inv_a = np.linalg.solve(Lambda[action], np.eye(d))
        pred_var = config.reward_noise * (context @ Lambda_inv_a @ context)
        pred_std = np.sqrt(max(pred_var, 1e-10))
        predicted_means.append(float(pred_mean))
        predicted_stds.append(float(pred_std))

        # Step
        reward, next_obs, info = env.step(action)
        actual_rewards.append(float(reward))

        # Update posterior
        z = context.reshape(-1, 1)
        Lambda[action] = Lambda[action] + z @ z.T / config.reward_noise
        b_vec[action] = b_vec[action] + context * reward / config.reward_noise
        mu_post[action] = np.linalg.solve(Lambda[action], b_vec[action])

        obs = next_obs

    # Compute calibration metrics
    predicted_means = np.array(predicted_means)
    predicted_stds = np.array(predicted_stds)
    actual_rewards = np.array(actual_rewards)

    # 95% CI coverage
    ci_lower = predicted_means - 1.96 * predicted_stds
    ci_upper = predicted_means + 1.96 * predicted_stds
    coverage_95 = float(np.mean((actual_rewards >= ci_lower) & (actual_rewards <= ci_upper)))

    # 80% CI coverage
    ci_lower_80 = predicted_means - 1.28 * predicted_stds
    ci_upper_80 = predicted_means + 1.28 * predicted_stds
    coverage_80 = float(np.mean((actual_rewards >= ci_lower_80) & (actual_rewards <= ci_upper_80)))

    # ECE (Expected Calibration Error) — binned
    n_bins = 10
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    residuals = np.abs(actual_rewards - predicted_means)
    for i in range(n_bins):
        mask = (predicted_stds >= bin_edges[i]) & (predicted_stds < bin_edges[i + 1])
        if mask.sum() > 0:
            expected_error = np.mean(predicted_stds[mask])
            actual_error = np.mean(residuals[mask])
            ece += mask.sum() / len(predicted_stds) * abs(expected_error - actual_error)

    # Sharpness (mean predicted std)
    sharpness = float(np.mean(predicted_stds))

    results["sub_experiments"]["calibration"] = {
        "coverage_95": coverage_95,
        "coverage_80": coverage_80,
        "ece": float(ece),
        "sharpness": sharpness,
        "mean_residual": float(np.mean(residuals)),
        "predicted_means_sample": predicted_means[:100].tolist(),
        "predicted_stds_sample": predicted_stds[:100].tolist(),
        "actual_rewards_sample": actual_rewards[:100].tolist(),
    }
    print(f"    95% CI coverage: {coverage_95:.3f} (ideal: 0.950)")
    print(f"    80% CI coverage: {coverage_80:.3f} (ideal: 0.800)")
    print(f"    ECE: {ece:.4f}")
    print(f"    Sharpness: {sharpness:.4f}")

    return results


def main():
    start_time = time.time()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print(f"Theory Verification Experiments — {timestamp}")
    print(f"Results will be saved to: {RESULTS_DIR}")
    print()

    all_results = {
        "metadata": {
            "timestamp": timestamp,
            "description": "Synthetic HMM experiments for theory verification",
            "environment": "Synthetic (ground-truth access)",
        }
    }

    # Run all experiments
    all_results["experiment1"] = experiment1_regret_vs_mixing_and_gap()
    all_results["experiment2"] = experiment2_misspecification()
    all_results["experiment3"] = experiment3_bic_consistency()
    all_results["experiment4"] = experiment4_ablation_suite()

    elapsed = time.time() - start_time
    all_results["metadata"]["total_time_seconds"] = elapsed
    print(f"\nTotal time: {elapsed:.1f}s ({elapsed/60:.1f} min)")

    # Save results
    outpath = RESULTS_DIR / f"theory_verification_{timestamp}.json"
    with open(outpath, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"Results saved to: {outpath}")

    return all_results


if __name__ == "__main__":
    main()
