"""
Generate publication-quality figures for theory verification experiments.
Produces 4 figures corresponding to the 4 experiments.
"""

import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from pathlib import Path
from scipy import stats

# Style
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 10,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.dpi': 300,
})

COLORS = {
    'thompson': '#2171B5',
    'linucb': '#CB4335',
    'random': '#7D7D7D',
    'eps_greedy': '#F39C12',
    'optimal': '#27AE60',
    'bic': '#2C3E50',
    'highlight': '#E74C3C',
    'gaussian': '#2171B5',
    'gmm': '#E67E22',
    'nonlinear': '#8E44AD',
    'belief': '#2171B5',
    'no_belief': '#CB4335',
}

RESULTS_DIR = Path(__file__).parent / "results" / "theory_verification"
FIG_DIR = Path(__file__).parent.parent / "workshop_icml2026" / "version_c_probml" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_results():
    # Find most recent result file
    files = sorted(RESULTS_DIR.glob("theory_verification_*.json"))
    if not files:
        raise FileNotFoundError("No results found")
    with open(files[-1]) as f:
        return json.load(f)


def fig1_regret_heatmap_and_emission(data):
    """Figure: 2-panel — (a) regret heatmap (γ × Δ), (b) regret vs emission gap for each γ."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    exp1 = data["experiment1"]
    sgs = exp1["spectral_gaps"]
    egs = exp1["emission_gaps"]

    # Build matrix
    regret_matrix = np.zeros((len(sgs), len(egs)))
    for entry in exp1["data"]:
        i = sgs.index(entry["spectral_gap"])
        j = egs.index(entry["emission_gap"])
        regret_matrix[i, j] = entry["mean_regret"]

    # (a) Heatmap
    ax = axes[0]
    im = ax.imshow(regret_matrix, cmap='YlOrRd', aspect='auto', origin='lower')
    ax.set_xticks(range(len(egs)))
    ax.set_xticklabels([f'{e:.1f}' for e in egs])
    ax.set_yticks(range(len(sgs)))
    ax.set_yticklabels([f'{s:.2f}' for s in sgs])
    ax.set_xlabel(r'Emission Gap $\Delta_{\mathrm{em}}$')
    ax.set_ylabel(r'Spectral Gap $\gamma_A$')
    ax.set_title('(a) Cumulative Regret', fontweight='bold')
    # Add text annotations
    for i in range(len(sgs)):
        for j in range(len(egs)):
            val = regret_matrix[i, j]
            color = 'white' if val > 4.0 else 'black'
            ax.text(j, i, f'{val:.1f}', ha='center', va='center', fontsize=9, color=color)
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Regret', fontsize=9)

    # (b) Line plot: regret vs emission gap for each spectral gap
    ax = axes[1]
    markers = ['o', 's', '^', 'D']
    for idx, sg in enumerate(sgs):
        regrets = []
        stds = []
        for eg in egs:
            entry = [e for e in exp1["data"]
                     if e["spectral_gap"] == sg and e["emission_gap"] == eg][0]
            regrets.append(entry["mean_regret"])
            stds.append(entry["std_regret"])
        regrets = np.array(regrets)
        stds = np.array(stds)
        mixing_time = entry["mixing_time"]  # same for all eg with same sg
        # Use first entry's mixing time
        mt = [e for e in exp1["data"] if e["spectral_gap"] == sg][0]["mixing_time"]
        ax.errorbar(egs, regrets, yerr=stds/np.sqrt(10), marker=markers[idx],
                     capsize=3, linewidth=1.5, markersize=6,
                     label=rf'$\gamma_A$={sg} ($t_{{mix}}$≈{mt:.0f})')

    ax.set_xlabel(r'Emission Gap $\Delta_{\mathrm{em}}$')
    ax.set_ylabel('Cumulative Regret')
    ax.set_title(r'(b) Regret vs $\Delta_{\mathrm{em}}$ by Mixing Speed', fontweight='bold')
    ax.legend(loc='upper right', framealpha=0.8)
    ax.set_xscale('log')
    ax.axhline(y=3.0, color='gray', linestyle=':', alpha=0.5, label='_nolegend_')

    plt.tight_layout(pad=1.5)
    outpath = FIG_DIR / "fig_theorem1_regret.png"
    fig.savefig(outpath, dpi=300, bbox_inches='tight')
    print(f"Saved: {outpath}")
    plt.close()


def fig2_misspecification(data):
    """Figure: 2-panel — (a) regret vs ε for 3 misspec types, (b) scatter E_T vs regret + linear fit."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    exp2 = data["experiment2"]
    types = exp2["misspec_types"]
    levels = exp2["misspec_levels"]

    type_colors = {'gaussian_noise': COLORS['gaussian'], 'gmm': COLORS['gmm'], 'nonlinear': COLORS['nonlinear']}
    type_labels = {'gaussian_noise': 'Gaussian Noise', 'gmm': 'GMM', 'nonlinear': 'Nonlinear'}
    type_markers = {'gaussian_noise': 'o', 'gmm': 's', 'nonlinear': '^'}

    # (a) Regret vs misspec level
    ax = axes[0]
    for mtype in types:
        entries = [e for e in exp2["data"] if e["misspec_type"] == mtype]
        lvls = [e["misspec_level"] for e in entries]
        regs = [e["mean_regret"] for e in entries]
        stds = [e["std_regret"] for e in entries]
        ax.errorbar(lvls, regs, yerr=np.array(stds)/np.sqrt(10),
                     marker=type_markers[mtype], color=type_colors[mtype],
                     capsize=3, linewidth=1.5, markersize=6,
                     label=type_labels[mtype])

    ax.set_xlabel(r'Misspecification Level $\varepsilon$')
    ax.set_ylabel('Cumulative Regret')
    ax.set_title(r'(a) Regret vs Misspecification $\varepsilon$', fontweight='bold')
    ax.legend(loc='upper left', framealpha=0.8)

    # (b) Scatter: E_T (cum belief error) vs regret + linear fit
    ax = axes[1]
    for mtype in types:
        entries = [e for e in exp2["data"] if e["misspec_type"] == mtype]
        E_T_all = []
        reg_all = []
        for e in entries:
            for et, reg in zip(e["all_cum_belief_errors"], e["all_regrets"]):
                E_T_all.append(et)
                reg_all.append(reg)
        ax.scatter(E_T_all, reg_all, alpha=0.3, s=15, color=type_colors[mtype],
                   label=type_labels[mtype])

    # Global linear fit (gaussian_noise only — cleanest signal)
    gauss_entries = [e for e in exp2["data"] if e["misspec_type"] == "gaussian_noise"]
    all_et = []
    all_reg = []
    for e in gauss_entries:
        for et, reg in zip(e["all_cum_belief_errors"], e["all_regrets"]):
            all_et.append(et)
            all_reg.append(reg)
    all_et = np.array(all_et)
    all_reg = np.array(all_reg)
    slope, intercept, r_value, p_value, std_err = stats.linregress(all_et, all_reg)

    x_fit = np.linspace(all_et.min(), all_et.max(), 100)
    y_fit = slope * x_fit + intercept
    ax.plot(x_fit, y_fit, '--', color=COLORS['highlight'], linewidth=2,
            label=f'Linear fit: slope={slope:.3f}\n$R^2$={r_value**2:.3f}, p={p_value:.2e}')

    ax.set_xlabel(r'Cumulative Belief Error $E_T = \sum \epsilon_t$')
    ax.set_ylabel('Cumulative Regret')
    ax.set_title(r'(b) $E_T$ vs Regret (Theorem 2)', fontweight='bold')
    ax.legend(loc='upper left', fontsize=8, framealpha=0.8)

    plt.tight_layout(pad=1.5)
    outpath = FIG_DIR / "fig_theorem2_misspec.png"
    fig.savefig(outpath, dpi=300, bbox_inches='tight')
    print(f"Saved: {outpath}")
    plt.close()


def fig3_bic_consistency(data):
    """Figure: 2-panel — (a) True N=2, (b) True N=3. Each shows BIC and regret vs N_fit."""
    exp3 = data["experiment3"]
    true_ns = exp3["true_n_states_list"]
    fit_range = exp3["fit_n_states_range"]

    fig, axes = plt.subplots(1, len(true_ns), figsize=(5.5 * len(true_ns), 4.5))
    if len(true_ns) == 1:
        axes = [axes]

    for idx, n_true in enumerate(true_ns):
        ax1 = axes[idx]
        entries = [e for e in exp3["data"] if e["true_n_states"] == n_true]
        n_fits = [e["fit_n_states"] for e in entries]
        bics = [e["bic"] for e in entries]
        regs = [e["mean_regret"] for e in entries]
        reg_stds = [e["std_regret"] for e in entries]

        # BIC (left y-axis)
        color_bic = COLORS['bic']
        ax1.plot(n_fits, bics, 'o-', color=color_bic, linewidth=1.5, markersize=7, label='BIC')
        ax1.set_xlabel(r'Fitted $N$ (number of states)')
        ax1.set_ylabel('BIC Score', color=color_bic)
        ax1.tick_params(axis='y', labelcolor=color_bic)

        # Highlight BIC minimum
        best_bic_idx = np.argmin(bics)
        ax1.plot(n_fits[best_bic_idx], bics[best_bic_idx], '*', color=COLORS['highlight'],
                 markersize=18, zorder=5)

        # Regret (right y-axis)
        ax2 = ax1.twinx()
        color_reg = COLORS['thompson']
        ax2.errorbar(n_fits, regs, yerr=np.array(reg_stds)/np.sqrt(5),
                      fmt='s--', color=color_reg, linewidth=1.5, markersize=6,
                      capsize=3, label='Regret')
        ax2.set_ylabel('Cumulative Regret', color=color_reg)
        ax2.tick_params(axis='y', labelcolor=color_reg)

        # Highlight regret minimum
        best_reg_idx = np.argmin(regs)
        ax2.plot(n_fits[best_reg_idx], regs[best_reg_idx], '*', color=COLORS['optimal'],
                 markersize=18, zorder=5)

        panel_label = chr(ord('a') + idx)
        ax1.set_title(f'({panel_label}) True $N$={n_true}', fontweight='bold')

        # Combined legend
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right', framealpha=0.8)

    plt.tight_layout(pad=1.5)
    outpath = FIG_DIR / "fig_bic_consistency.png"
    fig.savefig(outpath, dpi=300, bbox_inches='tight')
    print(f"Saved: {outpath}")
    plt.close()


def fig4_ablation(data):
    """Figure: 2×2 panel — (a) belief ablation bar, (b) strategy comparison bar,
    (c) context composition bar, (d) calibration annotation."""
    exp4 = data["experiment4"]
    sub = exp4["sub_experiments"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # (a) Belief vs No-Belief
    ax = axes[0, 0]
    ba = sub["belief_ablation"]
    means = [ba["with_belief_mean"], ba["without_belief_mean"]]
    stds = [ba["with_belief_std"], ba["without_belief_std"]]
    bars = ax.bar(['With Belief\n(HMM filter)', 'Without Belief\n(uniform)'],
                  means, yerr=np.array(stds)/np.sqrt(10),
                  color=[COLORS['belief'], COLORS['no_belief']],
                  capsize=5, width=0.5, edgecolor='white', linewidth=1.5)
    ax.set_ylabel('Cumulative Regret')
    ax.set_title('(a) Belief Ablation', fontweight='bold')
    # Annotate ratio
    ratio = means[1] / means[0]
    ax.annotate(f'{ratio:.1f}× reduction', xy=(0.5, means[0] + 2),
                fontsize=10, fontweight='bold', color=COLORS['optimal'],
                ha='center')
    for bar, val in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.0,
                f'{val:.1f}', ha='center', fontsize=9)

    # (b) Strategy comparison
    ax = axes[0, 1]
    sc = sub["strategy_comparison"]
    names = list(sc.keys())
    means = [sc[n]["mean_regret"] for n in names]
    stds = [sc[n]["std_regret"] for n in names]
    display_names = ['Thompson\n(Bayes)', 'LinUCB\nα=0.5', 'LinUCB\nα=1.0',
                     'LinUCB\nα=2.0', 'ε-greedy\nε=0.1', 'ε-greedy\nε=0.3']
    colors = [COLORS['thompson'], '#CB4335', '#E74C3C', '#F1948A',
              COLORS['eps_greedy'], '#F5B041']
    bars = ax.bar(display_names, means, yerr=np.array(stds)/np.sqrt(10),
                  color=colors, capsize=4, width=0.6, edgecolor='white', linewidth=1)
    ax.set_ylabel('Cumulative Regret')
    ax.set_title('(b) Exploration Strategy Comparison', fontweight='bold')
    ax.tick_params(axis='x', labelsize=8)
    for bar, val in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
                f'{val:.1f}', ha='center', fontsize=8)

    # (c) Context composition
    ax = axes[1, 0]
    ca = sub["context_ablation"]
    ctx_names = list(ca.keys())
    ctx_means = [ca[n]["mean_regret"] for n in ctx_names]
    ctx_stds = [ca[n]["std_regret"] for n in ctx_names]
    display_ctx = [r'$[\mathbf{b}_t; \mathbf{o}_t; \rho_t]$' + '\n(full)',
                   r'$[\mathbf{o}_t; \rho_t]$' + '\n(obs only)',
                   r'$[\mathbf{b}_t; \rho_t]$' + '\n(belief only)']
    ctx_colors = [COLORS['thompson'], COLORS['no_belief'], COLORS['gmm']]
    bars = ax.bar(display_ctx, ctx_means, yerr=np.array(ctx_stds)/np.sqrt(10),
                  color=ctx_colors, capsize=5, width=0.5, edgecolor='white', linewidth=1.5)
    ax.set_ylabel('Cumulative Regret')
    ax.set_title('(c) Context Composition Ablation', fontweight='bold')
    for bar, val in zip(bars, ctx_means):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8,
                f'{val:.1f}', ha='center', fontsize=9)

    # (d) Calibration summary
    ax = axes[1, 1]
    cal = sub["calibration"]
    metrics = {
        '95% CI\nCoverage': (cal['coverage_95'], 0.95),
        '80% CI\nCoverage': (cal['coverage_80'], 0.80),
    }
    x = list(range(len(metrics)))
    actual_vals = [v[0] for v in metrics.values()]
    ideal_vals = [v[1] for v in metrics.values()]
    width = 0.3
    bars1 = ax.bar([xi - width/2 for xi in x], actual_vals, width,
                   color=COLORS['thompson'], label='Actual', edgecolor='white')
    bars2 = ax.bar([xi + width/2 for xi in x], ideal_vals, width,
                   color='#BDC3C7', label='Ideal', edgecolor='white')
    ax.set_xticks(x)
    ax.set_xticklabels(list(metrics.keys()))
    ax.set_ylabel('Coverage / Value')
    ax.set_title('(d) Posterior Calibration', fontweight='bold')
    ax.legend(loc='upper right')
    ax.set_ylim(0, 1.1)

    # Annotate ECE and sharpness
    ax.text(0.95, 0.55, f"ECE = {cal['ece']:.4f}\nSharpness = {cal['sharpness']:.4f}",
            transform=ax.transAxes, fontsize=9, ha='right', va='top',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.8))

    # Add note about under-dispersion
    ax.text(0.95, 0.35, "Posterior under-dispersed\n→ needs prior tuning",
            transform=ax.transAxes, fontsize=8, ha='right', va='top',
            color=COLORS['highlight'], style='italic')

    plt.tight_layout(pad=2.0)
    outpath = FIG_DIR / "fig_ablation_calibration.png"
    fig.savefig(outpath, dpi=300, bbox_inches='tight')
    print(f"Saved: {outpath}")
    plt.close()


def fig_combined_theory(data):
    """Combined 2×2 figure for the paper: Theorem1, Theorem2, BIC, Ablation."""
    fig = plt.figure(figsize=(14, 10))

    exp1 = data["experiment1"]
    exp2 = data["experiment2"]
    exp3 = data["experiment3"]
    exp4 = data["experiment4"]

    # (a) Regret vs emission gap
    ax = fig.add_subplot(2, 2, 1)
    sgs = exp1["spectral_gaps"]
    egs = exp1["emission_gaps"]
    markers = ['o', 's', '^', 'D']
    for idx, sg in enumerate(sgs):
        entries = [e for e in exp1["data"] if e["spectral_gap"] == sg]
        regs = [e["mean_regret"] for e in entries]
        stds = [e["std_regret"] for e in entries]
        mt = entries[0]["mixing_time"]
        ax.errorbar(egs, regs, yerr=np.array(stds)/np.sqrt(10),
                     marker=markers[idx], capsize=3, linewidth=1.5, markersize=5,
                     label=rf'$\gamma_A$={sg} ($t_{{mix}}$≈{mt:.0f})')
    ax.set_xlabel(r'Emission Gap $\Delta_{\mathrm{em}}$')
    ax.set_ylabel('Cumulative Regret')
    ax.set_title(r'(a) Regret vs $\Delta_{\mathrm{em}}$ (Theorem 1)', fontweight='bold')
    ax.legend(fontsize=7, loc='upper right', framealpha=0.8)
    ax.set_xscale('log')

    # (b) Misspecification scatter + linear fit
    ax = fig.add_subplot(2, 2, 2)
    type_colors = {'gaussian_noise': COLORS['gaussian'], 'gmm': COLORS['gmm'], 'nonlinear': COLORS['nonlinear']}
    type_labels = {'gaussian_noise': 'Gaussian', 'gmm': 'GMM', 'nonlinear': 'Nonlinear'}

    for mtype in exp2["misspec_types"]:
        entries = [e for e in exp2["data"] if e["misspec_type"] == mtype]
        E_T_all, reg_all = [], []
        for e in entries:
            for et, reg in zip(e["all_cum_belief_errors"], e["all_regrets"]):
                E_T_all.append(et)
                reg_all.append(reg)
        ax.scatter(E_T_all, reg_all, alpha=0.25, s=12, color=type_colors[mtype],
                   label=type_labels[mtype])

    # Linear fit on gaussian_noise
    gauss_entries = [e for e in exp2["data"] if e["misspec_type"] == "gaussian_noise"]
    all_et, all_reg = [], []
    for e in gauss_entries:
        for et, reg in zip(e["all_cum_belief_errors"], e["all_regrets"]):
            all_et.append(et)
            all_reg.append(reg)
    all_et, all_reg = np.array(all_et), np.array(all_reg)
    slope, intercept, r_val, p_val, _ = stats.linregress(all_et, all_reg)
    x_fit = np.linspace(all_et.min(), all_et.max(), 100)
    ax.plot(x_fit, slope * x_fit + intercept, '--', color=COLORS['highlight'], linewidth=2,
            label=f'Fit: C\'={slope:.3f}, $R^2$={r_val**2:.2f}')
    ax.set_xlabel(r'Cumulative Belief Error $E_T$')
    ax.set_ylabel('Cumulative Regret')
    ax.set_title(r'(b) $E_T$ vs Regret (Theorem 2)', fontweight='bold')
    ax.legend(fontsize=7, loc='upper left', framealpha=0.8)

    # (c) BIC consistency (True N=2)
    ax = fig.add_subplot(2, 2, 3)
    entries_2 = [e for e in exp3["data"] if e["true_n_states"] == 2]
    n_fits = [e["fit_n_states"] for e in entries_2]
    bics = [e["bic"] for e in entries_2]
    regs = [e["mean_regret"] for e in entries_2]
    reg_stds = [e["std_regret"] for e in entries_2]

    ax.plot(n_fits, bics, 'o-', color=COLORS['bic'], linewidth=1.5, markersize=7, label='BIC')
    best_bic = np.argmin(bics)
    ax.plot(n_fits[best_bic], bics[best_bic], '*', color=COLORS['highlight'], markersize=18, zorder=5)
    ax.set_xlabel(r'Fitted $N$')
    ax.set_ylabel('BIC Score', color=COLORS['bic'])
    ax.tick_params(axis='y', labelcolor=COLORS['bic'])

    ax2 = ax.twinx()
    ax2.errorbar(n_fits, regs, yerr=np.array(reg_stds)/np.sqrt(5),
                  fmt='s--', color=COLORS['thompson'], linewidth=1.5, markersize=5, capsize=3, label='Regret')
    ax2.set_ylabel('Regret', color=COLORS['thompson'])
    ax2.tick_params(axis='y', labelcolor=COLORS['thompson'])
    best_reg = np.argmin(regs)
    ax2.plot(n_fits[best_reg], regs[best_reg], '*', color=COLORS['optimal'], markersize=18, zorder=5)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc='center right', fontsize=8)
    ax.set_title('(c) BIC vs Regret (True $N$=2)', fontweight='bold')

    # (d) Ablation bar chart (belief + strategy + context in one)
    ax = fig.add_subplot(2, 2, 4)
    sub = exp4["sub_experiments"]
    # Combine key results
    labels_all = [
        'TS\n+belief',
        'TS\n−belief',
        'LinUCB\nα=1.0',
        'ε-greedy\nε=0.1',
        'obs\nonly',
        'belief\nonly',
    ]
    vals_all = [
        sub["belief_ablation"]["with_belief_mean"],
        sub["belief_ablation"]["without_belief_mean"],
        sub["strategy_comparison"]["LinUCB_a1.0"]["mean_regret"],
        sub["strategy_comparison"]["EpsGreedy_0.1"]["mean_regret"],
        sub["context_ablation"]["obs+budget_only"]["mean_regret"],
        sub["context_ablation"]["belief+budget_only"]["mean_regret"],
    ]
    stds_all = [
        sub["belief_ablation"]["with_belief_std"],
        sub["belief_ablation"]["without_belief_std"],
        sub["strategy_comparison"]["LinUCB_a1.0"]["std_regret"],
        sub["strategy_comparison"]["EpsGreedy_0.1"]["std_regret"],
        sub["context_ablation"]["obs+budget_only"]["std_regret"],
        sub["context_ablation"]["belief+budget_only"]["std_regret"],
    ]
    colors_all = [COLORS['thompson'], COLORS['no_belief'], '#CB4335',
                  COLORS['eps_greedy'], '#95A5A6', COLORS['gmm']]

    bars = ax.bar(labels_all, vals_all, yerr=np.array(stds_all)/np.sqrt(10),
                  color=colors_all, capsize=3, width=0.6, edgecolor='white', linewidth=1)
    ax.set_ylabel('Cumulative Regret')
    ax.set_title('(d) Ablation Summary', fontweight='bold')
    ax.tick_params(axis='x', labelsize=8)
    for bar, val in zip(bars, vals_all):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8,
                f'{val:.1f}', ha='center', fontsize=7)

    plt.tight_layout(pad=2.0)
    outpath = FIG_DIR / "fig_theory_combined.png"
    fig.savefig(outpath, dpi=300, bbox_inches='tight')
    print(f"Saved: {outpath}")
    plt.close()


if __name__ == "__main__":
    data = load_results()

    # Individual figures (for appendix / detailed view)
    fig1_regret_heatmap_and_emission(data)
    fig2_misspecification(data)
    fig3_bic_consistency(data)
    fig4_ablation(data)

    # Combined figure for main paper
    fig_combined_theory(data)

    print("\nAll figures generated successfully!")
