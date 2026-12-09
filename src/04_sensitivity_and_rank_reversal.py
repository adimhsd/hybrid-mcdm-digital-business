import json
import numpy as np
import pandas as pd

from config import RANDOM_STATE, DATA_DIR, TABLES_DIR, CRITERIA_CODES, CRITERIA_TYPES
from mcdm_core import (
    to_strictly_positive, rank_moora, rank_mabac, rank_marcos, rank_topsis,
    scores_to_ranks, compare_rankings, ws_coefficient
)

RANK_FUNCS = {
    "MOORA":  (rank_moora,  "vector"),
    "MABAC":  (rank_mabac,  "minmax"),
    "MARCOS": (rank_marcos, "linear_ratio"),
    "TOPSIS": (rank_topsis, "vector"),
}


def perturb_oat(w_base: np.ndarray, dom_idx: int, delta_frac: float) -> np.ndarray:
    """Perturb dominant criterion weight by delta_frac and proportionally renormalize others on simplex."""
    w_new = w_base.copy()
    w_star = float(np.clip(w_base[dom_idx] * (1.0 + delta_frac), 1e-4, 0.95))
    rem_old = 1.0 - w_base[dom_idx]
    rem_new = 1.0 - w_star
    scale = rem_new / max(rem_old, 1e-12)
    for j in range(len(w_base)):
        w_new[j] = w_star if j == dom_idx else w_base[j] * scale
    return w_new / np.sum(w_new)


def pairwise_rank_reversal_rate(ranks_orig_sub: np.ndarray, ranks_new: np.ndarray) -> float:
    """Fraction of pairs (i, j) whose relative order flipped after deleting non-optimal alternatives."""
    k = len(ranks_orig_sub)
    if k < 2:
        return 0.0
    diff_o = ranks_orig_sub[:, None] - ranks_orig_sub[None, :]
    diff_n = ranks_new[:, None] - ranks_new[None, :]
    tri = np.triu_indices(k, k=1)
    flipped = np.sum((diff_o[tri] * diff_n[tri]) < 0)
    total_pairs = len(tri[0])
    return float(flipped / total_pairs * 100.0)


def main():
    d = np.load(DATA_DIR / "prepared_matrices.npz")
    X_win = d["X_win"]
    panel_idx = d["panel_idx"]
    w_npz = np.load(DATA_DIR / "objective_weights.npz")
    eps_main = float(w_npz["eps_main"][0])

    X_panel_raw_win = X_win[panel_idx]
    X_panel_pos = to_strictly_positive(X_panel_raw_win, eps=eps_main)
    w_base = w_npz["panel_Hybrid_Geo"]
    dom_idx = int(np.argmax(w_base))
    dom_code = CRITERIA_CODES[dom_idx]
    print(f"Panel-50 dominant Hybrid_Geo criterion: {dom_code} (w={w_base[dom_idx]:.4f})")

    # Baseline scores & ranks for each ranker
    base_scores = {}
    base_ranks = {}
    base_top10 = {}
    for rm, (fn, norm) in RANK_FUNCS.items():
        s = fn(X_panel_pos, w_base, CRITERIA_TYPES, norm=norm)
        base_scores[rm] = s
        base_ranks[rm] = scores_to_ranks(s)
        base_top10[rm] = set(np.argsort(-s)[:10])

    # ==========================================================================
    # 1. ONE-AT-A-TIME (OAT) WEIGHT PERTURBATION (+-10% to +-50%)
    # ==========================================================================
    deltas = [-0.50, -0.40, -0.30, -0.20, -0.10, 0.0, 0.10, 0.20, 0.30, 0.40, 0.50]
    oat_rows = []
    for delta in deltas:
        w_p = perturb_oat(w_base, dom_idx, delta)
        for rm, (fn, norm) in RANK_FUNCS.items():
            s_p = fn(X_panel_pos, w_p, CRITERIA_TYPES, norm=norm)
            cmp = compare_rankings(base_scores[rm], s_p)
            top10_p = set(np.argsort(-s_p)[:10])
            oat_rows.append({
                "Dominant_Criterion": dom_code,
                "Delta_Pct": int(round(delta * 100)),
                "Perturbed_Dom_Weight": round(float(w_p[dom_idx]), 5),
                "Ranker": rm,
                "Spearman_Rho": round(cmp["spearman"], 4),
                "Kendall_Tau": round(cmp["kendall"], 4),
                "WS_Similarity": round(cmp["ws_xy"], 4),
                "Top10_Retention_Pct": round(len(base_top10[rm] & top10_p) / 10.0 * 100.0, 1),
            })
    oat_df = pd.DataFrame(oat_rows)
    oat_df.to_csv(TABLES_DIR / "table5a_oat_sensitivity.csv", index=False)

    # ==========================================================================
    # 2. MONTE CARLO DIRICHLET WEIGHT SIMULATION (S=1,000 per alpha in {10, 50, 100})
    # ==========================================================================
    rng = np.random.default_rng(RANDOM_STATE)
    n_sim = 1000
    alphas = [10, 50, 100]
    mc_rows = []
    mc_raw_store = {}

    for alpha in alphas:
        conc = alpha * w_base
        W_draws = rng.dirichlet(conc, size=n_sim)
        for rm, (fn, norm) in RANK_FUNCS.items():
            rhos = np.empty(n_sim)
            wss = np.empty(n_sim)
            top10_ret = np.empty(n_sim)
            top10_counts = np.zeros(len(X_panel_pos), dtype=int)
            for s_i in range(n_sim):
                sc = fn(X_panel_pos, W_draws[s_i], CRITERIA_TYPES, norm=norm)
                r_s = scores_to_ranks(sc)
                # Fast Spearman on ranks (Pearson on rank vectors)
                rhos[s_i] = float(np.corrcoef(base_ranks[rm], r_s)[0, 1])
                wss[s_i] = ws_coefficient(base_ranks[rm], r_s)
                t10 = np.argsort(-sc)[:10]
                top10_counts[t10] += 1
                top10_ret[s_i] = len(base_top10[rm] & set(t10)) / 10.0 * 100.0

            mc_raw_store[f"rho_a{alpha}_{rm}"] = rhos
            mc_raw_store[f"ws_a{alpha}_{rm}"] = wss
            mc_raw_store[f"rai_top10_a{alpha}_{rm}"] = top10_counts / n_sim

            # Mean Rank Acceptability Index for baseline Top-10 alternatives
            base_t10_idx = list(base_top10[rm])
            mean_rai_top10 = float(np.mean(top10_counts[base_t10_idx] / n_sim) * 100.0)
            mc_rows.append({
                "Dirichlet_Alpha": alpha,
                "N_Simulations": n_sim,
                "Ranker": rm,
                "Mean_Spearman": round(float(np.mean(rhos)), 4),
                "SD_Spearman": round(float(np.std(rhos, ddof=1)), 4),
                "P05_Spearman": round(float(np.percentile(rhos, 5)), 4),
                "Mean_WS": round(float(np.mean(wss)), 4),
                "SD_WS": round(float(np.std(wss, ddof=1)), 4),
                "P05_WS": round(float(np.percentile(wss, 5)), 4),
                "Mean_Top10_Retention_Pct": round(float(np.mean(top10_ret)), 2),
                "Mean_Top10_RAI_Pct": round(mean_rai_top10, 2),
            })

    mc_df = pd.DataFrame(mc_rows)
    mc_df.to_csv(TABLES_DIR / "table5b_montecarlo_dirichlet.csv", index=False)
    np.savez_compressed(DATA_DIR / "mc_dirichlet_raw.npz", **mc_raw_store)

    # ==========================================================================
    # 3. RANK-REVERSAL ROBUSTNESS TEST (Sequential Worst Deletion & Stochastic Deletion)
    # ==========================================================================
    rr_rows = []
    # Protocol A: Sequential deletion of the worst-ranked alternative (10 steps, recomputing positive transform & scores)
    for rm, (fn, norm) in RANK_FUNCS.items():
        active_idx = np.arange(len(X_panel_raw_win))
        step_rr_rates = []
        step_top10_exact = []
        step_mean_disp = []
        orig_top10_order = np.argsort(-base_scores[rm])[:10]

        for step in range(1, 11):
            # Remove current worst alternative according to current active ranking
            X_curr_pos = to_strictly_positive(X_panel_raw_win[active_idx], eps=eps_main)
            s_curr = fn(X_curr_pos, w_base, CRITERIA_TYPES, norm=norm)
            worst_local = int(np.argmin(s_curr))
            active_idx = np.delete(active_idx, worst_local)

            # Recompute full MCDM ranking on reduced matrix
            X_red_pos = to_strictly_positive(X_panel_raw_win[active_idx], eps=eps_main)
            s_red = fn(X_red_pos, w_base, CRITERIA_TYPES, norm=norm)
            r_red = scores_to_ranks(s_red)
            r_orig_sub = scores_to_ranks(base_scores[rm][active_idx])

            rr_rate = pairwise_rank_reversal_rate(r_orig_sub, r_red)
            disp = float(np.mean(np.abs(r_orig_sub - r_red)))
            new_top10_order = active_idx[np.argsort(-s_red)[:10]]
            exact_top10 = float(np.array_equal(orig_top10_order, new_top10_order)) * 100.0

            step_rr_rates.append(rr_rate)
            step_top10_exact.append(exact_top10)
            step_mean_disp.append(disp)

        rr_rows.append({
            "Protocol": "Sequential_Worst_Deletion_10_Steps",
            "Deletion_Level": "1..10 worst",
            "Ranker": rm,
            "Mean_Pairwise_RR_Rate_Pct": round(float(np.mean(step_rr_rates)), 3),
            "Max_Pairwise_RR_Rate_Pct": round(float(np.max(step_rr_rates)), 3),
            "Mean_Rank_Displacement": round(float(np.mean(step_mean_disp)), 3),
            "Top10_Exact_Order_Preserved_Pct": round(float(np.mean(step_top10_exact)), 1),
        })

    # Protocol B: Stochastic deletion of 5%, 10%, 20% non-Top-10 alternatives (50 repeats each)
    n_rep = 50
    for del_pct in [5, 10, 20]:
        k_del = max(1, int(round(len(X_panel_raw_win) * del_pct / 100.0)))
        for rm, (fn, norm) in RANK_FUNCS.items():
            orig_top10_order = np.argsort(-base_scores[rm])[:10]
            non_top10 = np.array([i for i in range(len(X_panel_raw_win)) if i not in set(orig_top10_order)])
            rates, disps, exacts = [], [], []
            for rep in range(n_rep):
                drop = set(rng.choice(non_top10, size=k_del, replace=False).tolist())
                keep = np.array([i for i in range(len(X_panel_raw_win)) if i not in drop])
                X_red_pos = to_strictly_positive(X_panel_raw_win[keep], eps=eps_main)
                s_red = fn(X_red_pos, w_base, CRITERIA_TYPES, norm=norm)
                r_red = scores_to_ranks(s_red)
                r_orig_sub = scores_to_ranks(base_scores[rm][keep])
                rates.append(pairwise_rank_reversal_rate(r_orig_sub, r_red))
                disps.append(float(np.mean(np.abs(r_orig_sub - r_red))))
                new_top10_order = keep[np.argsort(-s_red)[:10]]
                exacts.append(float(np.array_equal(orig_top10_order, new_top10_order)) * 100.0)
            rr_rows.append({
                "Protocol": "Stochastic_NonTop10_Deletion_50Rep",
                "Deletion_Level": f"{del_pct}% ({k_del} alts)",
                "Ranker": rm,
                "Mean_Pairwise_RR_Rate_Pct": round(float(np.mean(rates)), 3),
                "Max_Pairwise_RR_Rate_Pct": round(float(np.max(rates)), 3),
                "Mean_Rank_Displacement": round(float(np.mean(disps)), 3),
                "Top10_Exact_Order_Preserved_Pct": round(float(np.mean(exacts)), 1),
            })

    rr_df = pd.DataFrame(rr_rows)
    rr_df.to_csv(TABLES_DIR / "table6_rank_reversal.csv", index=False)

    print("\n=== TABLE 5b: MONTE CARLO DIRICHLET SUMMARY ===")
    print(mc_df.to_string(index=False))
    print("\n=== TABLE 6: RANK-REVERSAL ROBUSTNESS SUMMARY ===")
    print(rr_df.to_string(index=False))


if __name__ == "__main__":
    main()
