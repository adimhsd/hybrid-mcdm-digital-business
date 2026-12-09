import json
import time
import numpy as np
import pandas as pd

from config import DATA_DIR, TABLES_DIR, CRITERIA_TYPES
from mcdm_core import (
    to_strictly_positive, rank_moora, rank_mabac, rank_marcos, rank_topsis,
    scores_to_ranks, compare_rankings
)

WEIGHT_METHODS = ["Entropy", "CRITIC", "MEREC", "Hybrid_Geo"]
ALL_WEIGHT_METHODS = ["Entropy", "CRITIC", "MEREC", "Hybrid_Geo", "Hybrid_Lin"]
RANK_FUNCS = {
    "MOORA":  (rank_moora,  "vector"),
    "MABAC":  (rank_mabac,  "minmax"),
    "MARCOS": (rank_marcos, "linear_ratio"),
    "TOPSIS": (rank_topsis, "vector"),
}


def main():
    d = np.load(DATA_DIR / "prepared_matrices.npz")
    X_win = d["X_win"]
    y = d["y"]
    panel_idx = d["panel_idx"]

    w_npz = np.load(DATA_DIR / "objective_weights.npz")
    eps_main = float(w_npz["eps_main"][0])

    X_full_pos = to_strictly_positive(X_win, eps=eps_main)
    X_panel_pos = to_strictly_positive(X_win[panel_idx], eps=eps_main)

    # 1. Run 16 core combinations (+ 4 Hybrid_Lin reference) on Full (m=6,819) & Panel (m=50)
    full_scores = {}
    panel_scores = {}
    timings_ms = {}

    for wm in ALL_WEIGHT_METHODS:
        wf = w_npz[f"full_{wm}"]
        wp = w_npz[f"panel_{wm}"]
        for rm, (fn, default_norm) in RANK_FUNCS.items():
            key = f"{wm}__{rm}"
            t0 = time.perf_counter()
            sf = fn(X_full_pos, wf, CRITERIA_TYPES, norm=default_norm)
            timings_ms[key] = round((time.perf_counter() - t0) * 1000.0, 3)
            full_scores[key] = sf
            panel_scores[key] = fn(X_panel_pos, wp, CRITERIA_TYPES, norm=default_norm)

    # Save scores tables
    df_full_sc = pd.DataFrame(full_scores)
    df_full_sc.insert(0, "Row_Idx", np.arange(len(y)))
    df_full_sc.insert(1, "Bankrupt", y)
    df_full_sc.to_parquet(DATA_DIR / "full_mcdm_scores.parquet", index=False)

    df_panel_sc = pd.DataFrame(panel_scores)
    df_panel_sc.insert(0, "Alt_ID", [f"F{i+1:02d}" for i in range(len(panel_idx))])
    df_panel_sc.insert(1, "Original_Row_Idx", panel_idx)
    df_panel_sc.insert(2, "Bankrupt", y[panel_idx])
    df_panel_sc.to_parquet(DATA_DIR / "panel50_mcdm_scores.parquet", index=False)

    # 2. Table 3: Explicit Panel-50 Rankings for 4 Ranking Methods under Hybrid_Geo Weights
    t3 = df_panel_sc[["Alt_ID", "Original_Row_Idx", "Bankrupt"]].copy()
    for rm in ["MOORA", "MABAC", "MARCOS", "TOPSIS"]:
        k = f"Hybrid_Geo__{rm}"
        t3[f"{rm}_Score"] = np.round(panel_scores[k], 5)
        t3[f"{rm}_Rank"] = scores_to_ranks(panel_scores[k]).astype(int)
    t3["Mean_Rank"] = t3[[f"{rm}_Rank" for rm in ["MOORA", "MABAC", "MARCOS", "TOPSIS"]]].mean(axis=1).round(2)
    t3 = t3.sort_values("Mean_Rank").reset_index(drop=True)
    t3.to_csv(TABLES_DIR / "table3_panel50_rankings.csv", index=False)

    # 3. 16x16 Rank Agreement Matrices (Spearman, Kendall, Salabun WS) on Panel-50 & Full-6819
    keys16 = [f"{wm}__{rm}" for wm in WEIGHT_METHODS for rm in ["MOORA", "MABAC", "MARCOS", "TOPSIS"]]
    for tag, sc_dict in [("panel50", panel_scores), ("full6819", full_scores)]:
        n16 = len(keys16)
        m_rho = np.eye(n16)
        m_tau = np.eye(n16)
        m_ws = np.eye(n16)
        for i in range(n16):
            for j in range(n16):
                if i == j:
                    continue
                cmp = compare_rankings(sc_dict[keys16[i]], sc_dict[keys16[j]])
                m_rho[i, j] = cmp["spearman"]
                m_tau[i, j] = cmp["kendall"]
                m_ws[i, j] = cmp["ws_xy"]
        pd.DataFrame(m_rho, index=keys16, columns=keys16).round(4).to_csv(TABLES_DIR / f"corr16x16_{tag}_spearman.csv")
        pd.DataFrame(m_tau, index=keys16, columns=keys16).round(4).to_csv(TABLES_DIR / f"corr16x16_{tag}_kendall.csv")
        pd.DataFrame(m_ws, index=keys16, columns=keys16).round(4).to_csv(TABLES_DIR / f"corr16x16_{tag}_ws.csv")

    # Summary Table 4a: Pairwise agreement among 4 Rankers under Hybrid_Geo (Panel-50 & Full-6819)
    rankers = ["MOORA", "MABAC", "MARCOS", "TOPSIS"]
    t4a_rows = []
    for i in range(len(rankers)):
        for j in range(i + 1, len(rankers)):
            r1, r2 = rankers[i], rankers[j]
            cp = compare_rankings(panel_scores[f"Hybrid_Geo__{r1}"], panel_scores[f"Hybrid_Geo__{r2}"])
            cf = compare_rankings(full_scores[f"Hybrid_Geo__{r1}"], full_scores[f"Hybrid_Geo__{r2}"])
            t4a_rows.append({
                "Pair": f"{r1} vs {r2}",
                "Panel50_Spearman": round(cp["spearman"], 4),
                "Panel50_Kendall": round(cp["kendall"], 4),
                "Panel50_WS_Sym": round(cp["ws_sym"], 4),
                "Full6819_Spearman": round(cf["spearman"], 4),
                "Full6819_Kendall": round(cf["kendall"], 4),
                "Full6819_WS_Sym": round(cf["ws_sym"], 4),
            })
    # Also add average agreement across all 16 combinations
    p_rho = pd.read_csv(TABLES_DIR / "corr16x16_panel50_spearman.csv", index_col=0).values
    p_tau = pd.read_csv(TABLES_DIR / "corr16x16_panel50_kendall.csv", index_col=0).values
    p_ws = pd.read_csv(TABLES_DIR / "corr16x16_panel50_ws.csv", index_col=0).values
    f_rho = pd.read_csv(TABLES_DIR / "corr16x16_full6819_spearman.csv", index_col=0).values
    f_tau = pd.read_csv(TABLES_DIR / "corr16x16_full6819_kendall.csv", index_col=0).values
    f_ws = pd.read_csv(TABLES_DIR / "corr16x16_full6819_ws.csv", index_col=0).values
    off = ~np.eye(16, dtype=bool)
    t4a_rows.append({
        "Pair": "ALL 16 HYBRIDS (Mean Off-Diagonal)",
        "Panel50_Spearman": round(float(p_rho[off].mean()), 4),
        "Panel50_Kendall": round(float(p_tau[off].mean()), 4),
        "Panel50_WS_Sym": round(float(p_ws[off].mean()), 4),
        "Full6819_Spearman": round(float(f_rho[off].mean()), 4),
        "Full6819_Kendall": round(float(f_tau[off].mean()), 4),
        "Full6819_WS_Sym": round(float(f_ws[off].mean()), 4),
    })
    t4a = pd.DataFrame(t4a_rows)
    t4a.to_csv(TABLES_DIR / "table4a_rank_agreement_summary.csv", index=False)

    # 4. Table 4b: Normalization Technique Sensitivity Audit (Vector vs Min-Max vs Linear Ratio)
    w_p_geo = w_npz["panel_Hybrid_Geo"]
    w_f_geo = w_npz["full_Hybrid_Geo"]
    norm_rows = []
    for rm, (fn, canon_norm) in RANK_FUNCS.items():
        base_p = fn(X_panel_pos, w_p_geo, CRITERIA_TYPES, norm=canon_norm)
        base_f = fn(X_full_pos, w_f_geo, CRITERIA_TYPES, norm=canon_norm)
        base_top10 = set(np.argsort(-base_p)[:10])
        for alt_norm in ["vector", "minmax", "linear_ratio"]:
            alt_p = fn(X_panel_pos, w_p_geo, CRITERIA_TYPES, norm=alt_norm)
            alt_f = fn(X_full_pos, w_f_geo, CRITERIA_TYPES, norm=alt_norm)
            cp = compare_rankings(base_p, alt_p)
            cf = compare_rankings(base_f, alt_f)
            alt_top10 = set(np.argsort(-alt_p)[:10])
            top10_overlap = len(base_top10 & alt_top10) / 10.0 * 100.0
            norm_rows.append({
                "Ranker": rm,
                "Canonical_Norm": canon_norm,
                "Tested_Norm": alt_norm,
                "Panel50_Spearman": round(cp["spearman"], 4),
                "Panel50_Kendall": round(cp["kendall"], 4),
                "Panel50_WS": round(cp["ws_xy"], 4),
                "Panel50_Top10_Overlap_Pct": round(top10_overlap, 1),
                "Full6819_Spearman": round(cf["spearman"], 4),
                "Full6819_WS": round(cf["ws_xy"], 4),
            })
    t4b = pd.DataFrame(norm_rows)
    t4b.to_csv(TABLES_DIR / "table4b_normalization_sensitivity.csv", index=False)

    with open(TABLES_DIR / "largescale_timings_ms.json", "w", encoding="utf-8") as f:
        json.dump(timings_ms, f, indent=2)

    print("=== TABLE 4a: RANK AGREEMENT SUMMARY ===")
    print(t4a.to_string(index=False))
    print("\n=== TABLE 4b: NORMALIZATION SENSITIVITY ===")
    print(t4b.to_string(index=False))
    print("\nLarge-scale (m=6,819) runtime range (ms):", min(timings_ms.values()), "to", max(timings_ms.values()))


if __name__ == "__main__":
    main()
