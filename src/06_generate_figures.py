import json
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.metrics import roc_curve, roc_auc_score

from config import (
    DATA_DIR, TABLES_DIR, FIGURES_DIR,
    CRITERIA_CODES, CRITERIA_SHORT_NAMES
)

warnings.filterwarnings("ignore")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "legend.fontsize": 8.2,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Colorblind-safe + grayscale-distinct styles for journal print
RANKER_STYLES = {
    "MOORA":  {"color": "#0072B2", "ls": "-",          "marker": "o", "hatch": ""},
    "MABAC":  {"color": "#D55E00", "ls": "--",         "marker": "s", "hatch": "//"},
    "MARCOS": {"color": "#009E73", "ls": "-.",         "marker": "^", "hatch": ".."},
    "TOPSIS": {"color": "#555555", "ls": ":",          "marker": "D", "hatch": "xx"},
}

WEIGHT_STYLES = {
    "Full_Entropy":    {"label": "Entropy",            "color": "#56B4E9", "hatch": "//"},
    "Full_CRITIC":     {"label": "CRITIC",             "color": "#E69F00", "hatch": ".."},
    "Full_MEREC":      {"label": "MEREC",              "color": "#009E73", "hatch": "xx"},
    "Full_Hybrid_Geo": {"label": "Hybrid (Geometric)", "color": "#0072B2", "hatch": ""},
}


def fig1_architecture(eps_dir=None):
    fig, ax = plt.subplots(figsize=(11.8, 4.4))
    ax.set_xlim(0, 26)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    ax.text(13, 4.88, "Applied Mathematics Hybrid Multi-Criteria Decision Framework & 4-Pillar Validation",
            ha="center", va="center", fontsize=11.8, fontweight="bold")

    def box(x, y, w, h, fc, title, body, tc="white"):
        r = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12",
                                    facecolor=fc, edgecolor="#222222", lw=1.0)
        ax.add_patch(r)
        ax.text(x + w / 2, y + h * 0.72, title, ha="center", va="center", fontsize=8.8, fontweight="bold", color=tc)
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=7.6, color=tc)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color="#222222", lw=1.2))

    # Stage 1
    box(0.4, 2.35, 4.5, 1.85, "#333333",
        "1. Decision Matrix X",
        "UCI ID 572 (m = 6,819)\nPanel (m = 50, Stratified)\n10 Continuous Criteria\n(6 Benefit, 4 Cost)")

    # Stage 2
    box(5.7, 2.35, 4.9, 1.85, "#0072B2",
        "2. Objective Weighting",
        "W1: Shannon Entropy\nW2: CRITIC (Correlation)\nW3: MEREC (Removal)\nW4: Hybrid Geometric (KL)")

    # Stage 3
    box(11.4, 2.35, 4.9, 1.85, "#009E73",
        "3. Multi-Criteria Ranking",
        "16 Hybrid Models:\nMOORA (Vector)\nMABAC (Min-Max)\nMARCOS (Ratio) | TOPSIS")

    # Stage 4 (Two parallel validation boxes on right)
    box(17.2, 2.95, 8.4, 1.45, "#D55E00",
        "4A. Internal Mathematical Validation",
        "16x16 Agreement (Spearman, Kendall, WS) | Norm. Audit\nOAT (+-10%..50%), 1,000 Dirichlet MC | Rank-Reversal")

    box(17.2, 1.05, 8.4, 1.45, "#E69F00",
        "4B. External Ground-Truth Validation (m = 6,819)",
        "Label-Free Distress Screening (Bankrupt? in {0,1})\nROC-AUC (95% CI), PR-AUC, Bottom-K% Capture & Lift\nBenchmarked vs. 10-Fold CV Supervised Baselines",
        tc="#111111")

    # Preprocessing bar at bottom left
    box(0.4, 0.45, 15.9, 1.25, "#EFEFEF",
        "Positive Domain & Algebraic Rigor Checks",
        "Quantile Winsorization [1%, 99%] vs. Raw Outlier Audit\nStrict Positive Shift Sensitivity (eps in {1e-4 .. 1.0}) | KL vs. L2 Barycenter Proof",
        tc="#111111")

    arrow(4.95, 3.28, 5.65, 3.28)
    arrow(10.65, 3.28, 11.35, 3.28)
    arrow(16.35, 3.55, 17.15, 3.65)
    arrow(16.35, 2.80, 17.15, 1.85)
    arrow(8.2, 1.70, 8.2, 2.30)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_hybrid_mcdm_architecture.png", bbox_inches="tight", dpi=300)
    if eps_dir is not None:
        fig.savefig(Path(eps_dir) / "fig1_hybrid_mcdm_architecture.eps", format="eps", bbox_inches="tight")
    plt.close(fig)


def fig2_weights_and_corr():
    t2 = pd.read_csv(TABLES_DIR / "table2_objective_weights.csv")
    corr = pd.read_csv(TABLES_DIR / "criteria_correlation_matrix.csv", index_col=0)

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.2), gridspec_kw={"width_ratios": [1.22, 1.0]})

    # Panel A: Grouped bar chart with hatches (grayscale-safe)
    ax = axes[0]
    x = np.arange(len(t2))
    w = 0.20
    cols = ["Full_Entropy", "Full_CRITIC", "Full_MEREC", "Full_Hybrid_Geo"]
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    for col, off in zip(cols, offsets):
        st = WEIGHT_STYLES[col]
        ax.bar(x + off, t2[col].values, width=w, color=st["color"], edgecolor="#222222",
               lw=0.6, hatch=st["hatch"], label=st["label"])
    ax.axhline(0.10, color="#444444", ls="--", lw=0.9, label="Equal Weight (0.10)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n({'B' if t=='Benefit' else 'C'})" for c, t in zip(t2["Code"], t2["Type"])], fontsize=8.5)
    ax.set_ylabel("Objective Criterion Weight")
    ax.set_title("(a) Objective Weight Distributions Across 10 Criteria (m = 6,819)")
    ax.legend(loc="upper right", ncol=2, frameon=True, fontsize=8)
    ax.set_ylim(0, max(t2[cols].max().max() * 1.25, 0.25))

    # Panel B: Pearson correlation heatmap among 10 criteria
    ax = axes[1]
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                annot_kws={"size": 7.5}, linewidths=0.4, cbar_kws={"label": "Pearson r"}, ax=ax)
    ax.set_title("(b) Inter-Criteria Pearson Correlation Matrix")

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig2_objective_weights_and_corr.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def fig3_rank_agreement_16x16():
    rho = pd.read_csv(TABLES_DIR / "corr16x16_panel50_spearman.csv", index_col=0)
    ws = pd.read_csv(TABLES_DIR / "corr16x16_panel50_ws.csv", index_col=0)

    # Combine into single clean 16x16 matrix: lower triangle = Spearman rho, upper triangle = Salabun WS
    comb = np.ones_like(rho.values)
    n = len(rho)
    for i in range(n):
        for j in range(n):
            if i > j:
                comb[i, j] = rho.values[i, j]
            elif i < j:
                comb[i, j] = ws.values[i, j]
    short_labels = [
        k.replace("Hybrid_Geo", "HybG").replace("Entropy", "Ent").replace("CRITIC", "CRI").replace("MEREC", "MER").replace("__", "-")
        for k in rho.index
    ]
    comb_df = pd.DataFrame(comb, index=short_labels, columns=short_labels)

    fig, ax = plt.subplots(figsize=(11.2, 9.2))
    sns.heatmap(comb_df, annot=True, fmt=".2f", cmap="YlGnBu", vmin=0.88, vmax=1.00,
                annot_kws={"size": 7.3}, linewidths=0.4,
                cbar_kws={"label": "Lower Triangle: Spearman ρ  |  Upper Triangle: Salabun WS"}, ax=ax)
    ax.set_title("16 × 16 Hybrid MCDM Rank Agreement Matrix (Panel m = 50)\nLower Triangle: Spearman's ρ  |  Upper Triangle: Salabun Weighted Similarity (WS)")
    ax.tick_params(axis="x", rotation=45)
    ax.tick_params(axis="y", rotation=0)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_rank_agreement_16x16.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def fig4_normalization_sensitivity():
    t4b = pd.read_csv(TABLES_DIR / "table4b_normalization_sensitivity.csv")
    rankers = ["MOORA", "MABAC", "MARCOS", "TOPSIS"]
    norms = ["vector", "minmax", "linear_ratio"]
    norm_labels = {"vector": "Vector (L2)", "minmax": "Min-Max", "linear_ratio": "Linear Ratio"}
    norm_styles = {
        "vector":       {"color": "#0072B2", "hatch": ""},
        "minmax":       {"color": "#E69F00", "hatch": "//"},
        "linear_ratio": {"color": "#009E73", "hatch": ".."},
    }

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))
    x = np.arange(len(rankers))
    w = 0.25

    for panel_idx, (col, ylabel, title) in enumerate([
        ("Panel50_Spearman", "Spearman ρ vs. Canonical Normalization", "(a) Global Rank Agreement (Spearman ρ, Panel m = 50)"),
        ("Panel50_Top10_Overlap_Pct", "Top-10 Set Overlap (%)", "(b) Top-10 Decision Preservation Across Normalizations"),
    ]):
        ax = axes[panel_idx]
        for ni, nm in enumerate(norms):
            sub = t4b[t4b["Tested_Norm"] == nm].set_index("Ranker").loc[rankers]
            vals = sub[col].values
            st = norm_styles[nm]
            bars = ax.bar(x + (ni - 1) * w, vals, width=w, color=st["color"], edgecolor="#222222",
                          lw=0.6, hatch=st["hatch"], label=norm_labels[nm])
            for b in bars:
                h = b.get_height()
                txt = f"{h:.2f}" if panel_idx == 0 else f"{h:.0f}%"
                ax.text(b.get_x() + b.get_width() / 2, h + (0.012 if panel_idx == 0 else 1.2),
                        txt, ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(rankers)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_ylim(0.80 if panel_idx == 0 else 65, 1.06 if panel_idx == 0 else 112)
        if panel_idx == 0:
            handles, labels = ax.get_legend_handles_labels()

    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=3, frameon=True, fontsize=9)
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(FIGURES_DIR / "fig4_normalization_sensitivity.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def fig5_weight_sensitivity_oat_mc():
    oat = pd.read_csv(TABLES_DIR / "table5a_oat_sensitivity.csv")
    mc_raw = np.load(DATA_DIR / "mc_dirichlet_raw.npz")
    rankers = ["MOORA", "MABAC", "MARCOS", "TOPSIS"]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))

    # Panel A: OAT Perturbation Curve (WS Similarity across +-10%..50%)
    ax = axes[0]
    dom_code = oat["Dominant_Criterion"].iloc[0]
    for rm in rankers:
        sub = oat[oat["Ranker"] == rm].sort_values("Delta_Pct")
        st = RANKER_STYLES[rm]
        ax.plot(sub["Delta_Pct"], sub["Spearman_Rho"], color=st["color"], ls=st["ls"],
                marker=st["marker"], lw=2.0, ms=4.5, label=rm)
    ax.axvline(0, color="#666666", ls=":", lw=1.0)
    ax.set_xlabel(f"Dominant Criterion ({dom_code}) Weight Perturbation (%)")
    ax.set_ylabel("Spearman ρ vs. Baseline Ranking")
    ax.set_title("(a) One-At-a-Time Weight Sensitivity (±10% to ±50%)")
    ax.set_ylim(0.85, 1.01)
    ax.legend(loc="lower left", frameon=True, handlelength=2.8)

    # Panel B: Monte Carlo Dirichlet (S=1,000, alpha=10 high-uncertainty) Spearman boxplot
    ax = axes[1]
    data_a10 = [mc_raw[f"rho_a10_{rm}"] for rm in rankers]
    data_a50 = [mc_raw[f"rho_a50_{rm}"] for rm in rankers]
    pos1 = np.arange(len(rankers)) - 0.18
    pos2 = np.arange(len(rankers)) + 0.18

    bp1 = ax.boxplot(data_a10, positions=pos1, widths=0.30, patch_artist=True,
                     boxprops=dict(facecolor="#D55E00", alpha=0.65, edgecolor="#222222"),
                     medianprops=dict(color="#111111", lw=1.6), flierprops=dict(marker="o", ms=2.5, alpha=0.4))
    bp2 = ax.boxplot(data_a50, positions=pos2, widths=0.30, patch_artist=True,
                     boxprops=dict(facecolor="#0072B2", alpha=0.65, edgecolor="#222222"),
                     medianprops=dict(color="#111111", lw=1.6), flierprops=dict(marker="^", ms=2.5, alpha=0.4))
    ax.set_xticks(np.arange(len(rankers)))
    ax.set_xticklabels(rankers)
    ax.set_ylabel("Spearman ρ Across 1,000 Dirichlet Draws")
    ax.set_title("(b) Monte Carlo Dirichlet Stability (S = 1,000 Trials)")
    p1 = mpatches.Patch(facecolor="#D55E00", alpha=0.65, edgecolor="#222222", label="High Uncertainty (α = 10)")
    p2 = mpatches.Patch(facecolor="#0072B2", alpha=0.65, edgecolor="#222222", label="Moderate Uncertainty (α = 50)")
    ax.legend(handles=[p1, p2], loc="lower left", frameon=True)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig5_weight_sensitivity_oat_mc.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def fig6_rank_reversal():
    rr = pd.read_csv(TABLES_DIR / "table6_rank_reversal.csv")
    rankers = ["MOORA", "MABAC", "MARCOS", "TOPSIS"]
    levels = ["1..10 worst", "5% (2 alts)", "10% (5 alts)", "20% (10 alts)"]
    level_short = ["Seq. Worst\n(1–10)", "Random\n5% Del.", "Random\n10% Del.", "Random\n20% Del."]

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.7))
    x = np.arange(len(levels))
    w = 0.19

    # Panel A: Mean Pairwise Rank-Reversal Rate (%) - lower is better
    ax = axes[0]
    for ri, rm in enumerate(rankers):
        sub = rr[rr["Ranker"] == rm].set_index("Deletion_Level").loc[levels]
        st = RANKER_STYLES[rm]
        vals = sub["Mean_Pairwise_RR_Rate_Pct"].values
        bars = ax.bar(x + (ri - 1.5) * w, vals, width=w, color=st["color"], edgecolor="#222222",
                      lw=0.6, hatch=st["hatch"], label=rm)
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.08, f"{h:.2f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels(level_short)
    ax.set_ylabel("Mean Pairwise Rank-Reversal Rate (%)")
    ax.set_title("(a) Pairwise Rank-Reversal Rate (Lower = More Robust)")
    ax.legend(loc="upper left", frameon=True)
    ax.set_ylim(0, max(rr["Mean_Pairwise_RR_Rate_Pct"].max() * 1.25, 1.0))

    # Panel B: Top-10 Exact Order Preservation (%) - higher is better
    ax = axes[1]
    for ri, rm in enumerate(rankers):
        sub = rr[rr["Ranker"] == rm].set_index("Deletion_Level").loc[levels]
        st = RANKER_STYLES[rm]
        vals = sub["Top10_Exact_Order_Preserved_Pct"].values
        bars = ax.bar(x + (ri - 1.5) * w, vals, width=w, color=st["color"], edgecolor="#222222",
                      lw=0.6, hatch=st["hatch"], label=rm)
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(x)
    ax.set_xticklabels(level_short)
    ax.set_ylabel("Top-10 Exact Order Preserved (%)")
    ax.set_title("(b) Top-10 Order Preservation Under Alternative Deletion")
    ax.set_ylim(0, 118)
    ax.legend(loc="upper right", frameon=True, ncol=2, fontsize=8)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig6_rank_reversal_robustness.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def fig7_external_ground_truth(eps_dir=None):
    d = np.load(DATA_DIR / "prepared_matrices.npz")
    y = d["y"]
    risk = np.load(DATA_DIR / "ground_truth_risk_scores.npz")
    curves = pd.read_csv(TABLES_DIR / "ground_truth_capture_curves.csv")

    series_spec = [
        ("Hybrid_Geo__MOORA",             "HybG-MOORA (Label-Free)",    "#0072B2", "-",          "o"),
        ("Hybrid_Geo__MABAC",             "HybG-MABAC (Label-Free)",    "#D55E00", "--",         "s"),
        ("Hybrid_Geo__MARCOS",            "HybG-MARCOS (Label-Free)",   "#009E73", "-.",         "^"),
        ("Hybrid_Geo__TOPSIS",            "HybG-TOPSIS (Label-Free)",   "#555555", ":",          "D"),
        ("Supervised_LogisticRegression", "Logistic Reg. (10-Fold CV)", "#CC79A7", (0, (5, 2, 1, 2)), "v"),
        ("Supervised_RandomForest",       "Random Forest (10-Fold CV)", "#111111", (0, (8, 3)),  "P"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.9))

    # Panel A: ROC Curves on Full m=6,819
    ax = axes[0]
    for key, label, col, ls, mk in series_spec:
        sc = risk[key]
        fpr, tpr, _ = roc_curve(y, sc)
        auc_v = roc_auc_score(y, sc)
        lw = 2.2 if "MABAC" in key or "MOORA" in key else 1.75
        ax.plot(fpr, tpr, color=col, linestyle=ls, lw=lw, label=f"{label} (AUC={auc_v:.3f})")
    ax.plot([0, 1], [0, 1], color="#888888", ls=(0, (1, 3)), lw=1.0)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Distress Detection)")
    ax.set_title("(a) External Ground-Truth ROC Curves (m = 6,819)")
    ax.legend(loc="lower right", frameon=True, fontsize=7.8, handlelength=2.8)

    # Panel B: Cumulative Bankruptcy Capture Gain Curve
    ax = axes[1]
    for key, label, col, ls, mk in series_spec:
        sub = curves[curves["Series"] == key]
        lw = 2.2 if "MABAC" in key or "MOORA" in key else 1.75
        ax.plot(sub["Top_Risk_Pct"], sub["Cumulative_Bankruptcy_Capture_Pct"],
                color=col, linestyle=ls, marker=mk, markevery=2, ms=4.5, lw=lw, label=label)
    ax.plot([0, 100], [0, 100], color="#888888", ls=(0, (1, 3)), lw=1.0, label="Random Screening")
    ax.axvline(10, color="#333333", ls=":", lw=1.0)
    ax.axvline(20, color="#333333", ls=":", lw=1.0)
    ax.set_xlabel("Lowest-Ranked Firms Flagged for Risk Review (%)")
    ax.set_ylabel("Actual Bankruptcies Captured (%)")
    ax.set_title("(b) Cumulative Financial Distress Capture Gain (m = 6,819)")
    ax.legend(loc="lower right", frameon=True, fontsize=7.8, handlelength=2.8)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig7_external_ground_truth_validation.png", bbox_inches="tight", dpi=300)
    if eps_dir is not None:
        fig.savefig(Path(eps_dir) / "fig7_external_ground_truth_validation.eps", format="eps", bbox_inches="tight")
    plt.close(fig)


def main():
    fig1_architecture()
    fig2_weights_and_corr()
    fig3_rank_agreement_16x16()
    fig4_normalization_sensitivity()
    fig5_weight_sensitivity_oat_mc()
    fig6_rank_reversal()
    fig7_external_ground_truth()
    print("All 7 grayscale-safe 300 DPI figures generated in:", FIGURES_DIR)


if __name__ == "__main__":
    main()
