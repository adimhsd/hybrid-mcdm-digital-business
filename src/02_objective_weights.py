import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from config import (
    DATA_DIR, TABLES_DIR, CRITERIA_CODES, CRITERIA_SHORT_NAMES, CRITERIA_TYPES
)
from mcdm_core import (
    to_strictly_positive, weights_entropy, weights_critic,
    weights_merec, weights_hybrid_geometric, weights_hybrid_linear,
    kl_divergence
)


def compute_all_weights(X_mat: np.ndarray, eps: float = 0.01) -> dict:
    X_pos = to_strictly_positive(X_mat, eps=eps)
    w_e = weights_entropy(X_pos)
    w_c = weights_critic(X_mat, CRITERIA_TYPES)
    w_m = weights_merec(X_pos, CRITERIA_TYPES)
    w_geo = weights_hybrid_geometric([w_e, w_c, w_m])
    w_lin = weights_hybrid_linear([w_e, w_c, w_m])
    return {
        "Entropy": w_e,
        "CRITIC": w_c,
        "MEREC": w_m,
        "Hybrid_Geo": w_geo,
        "Hybrid_Lin": w_lin,
    }


def main():
    d = np.load(DATA_DIR / "prepared_matrices.npz")
    X_raw = d["X_raw"]
    X_win = d["X_win"]
    panel_idx = d["panel_idx"]

    # Primary canonical strictly-positive shift: eps = 0.01 (maps winsorized [0,1] -> [0.01, 1.01], ratio span = 101)
    # Also audit eps in {1e-4, 1e-2, 1e-1, 1.0} and Raw (un-winsorized) vs Winsorized!
    EPS_MAIN = 0.01
    w_full = compute_all_weights(X_win, eps=EPS_MAIN)
    w_panel = compute_all_weights(X_win[panel_idx], eps=EPS_MAIN)
    w_raw = compute_all_weights(X_raw, eps=EPS_MAIN)

    # Table 2: Objective Weights Comparison (Full m=6,819 & Panel m=50)
    rows = []
    for i, code in enumerate(CRITERIA_CODES):
        rows.append({
            "Code": code,
            "Criterion": CRITERIA_SHORT_NAMES[code],
            "Type": CRITERIA_TYPES[i].capitalize(),
            "Full_Entropy": round(float(w_full["Entropy"][i]), 5),
            "Full_CRITIC": round(float(w_full["CRITIC"][i]), 5),
            "Full_MEREC": round(float(w_full["MEREC"][i]), 5),
            "Full_Hybrid_Geo": round(float(w_full["Hybrid_Geo"][i]), 5),
            "Full_Hybrid_Lin": round(float(w_full["Hybrid_Lin"][i]), 5),
            "Panel50_Hybrid_Geo": round(float(w_panel["Hybrid_Geo"][i]), 5),
        })
    t2 = pd.DataFrame(rows)
    t2.to_csv(TABLES_DIR / "table2_objective_weights.csv", index=False)

    # Mathematical Verification of Barycenter Optimality Proposition (KL Divergence vs L2 Squared Distance)
    base_ws = [w_full["Entropy"], w_full["CRITIC"], w_full["MEREC"]]
    bary_rows = []
    for name, w in w_full.items():
        mean_kl = float(np.mean([kl_divergence(w, wb) for wb in base_ws]))
        mean_l2_sq = float(np.mean([np.sum((w - wb) ** 2) for wb in base_ws]))
        max_w = float(np.max(w))
        min_w = float(np.min(w))
        cv_w = float(np.std(w, ddof=1) / np.mean(w))
        h_shannon = float(-np.sum(w * np.log(np.maximum(w, 1e-15))) / np.log(len(w)))
        bary_rows.append({
            "Weight_Scheme": name,
            "Mean_KL_Div_to_Base": round(mean_kl, 6),
            "Mean_L2_Sq_to_Base": round(mean_l2_sq, 6),
            "Min_Weight": round(min_w, 5),
            "Max_Weight": round(max_w, 5),
            "Weight_CV": round(cv_w, 4),
            "Normalized_Weight_Entropy": round(h_shannon, 4),
        })
    bary_df = pd.DataFrame(bary_rows)
    bary_df.to_csv(TABLES_DIR / "weights_barycenter_optimality.csv", index=False)

    # Sensitivity of Weights to Strict-Positive Shift eps & Winsorization (Raw vs Winsorized)
    sens_rows = []
    for eps_val in [1e-4, 1e-3, 1e-2, 1e-1, 1.0]:
        w_e_test = compute_all_weights(X_win, eps=eps_val)
        for mname in ["Entropy", "CRITIC", "MEREC", "Hybrid_Geo"]:
            l1_diff = float(np.sum(np.abs(w_e_test[mname] - w_full[mname])))
            rho = float(spearmanr(w_e_test[mname], w_full[mname]).statistic)
            sens_rows.append({
                "Experiment": f"Shift_eps={eps_val:g}",
                "Weight_Method": mname,
                "L1_Deviation_vs_Main": round(l1_diff, 5),
                "Spearman_vs_Main": round(rho, 4),
                "Top_Criterion": CRITERIA_CODES[int(np.argmax(w_e_test[mname]))],
                "Max_Weight": round(float(np.max(w_e_test[mname])), 5),
            })

    # Raw (un-winsorized) vs Winsorized comparison
    for mname in ["Entropy", "CRITIC", "MEREC", "Hybrid_Geo"]:
        l1_diff = float(np.sum(np.abs(w_raw[mname] - w_full[mname])))
        rho = float(spearmanr(w_raw[mname], w_full[mname]).statistic)
        sens_rows.append({
            "Experiment": "Raw_Unwinsorized_vs_Winsorized",
            "Weight_Method": mname,
            "L1_Deviation_vs_Main": round(l1_diff, 5),
            "Spearman_vs_Main": round(rho, 4),
            "Top_Criterion": CRITERIA_CODES[int(np.argmax(w_raw[mname]))],
            "Max_Weight": round(float(np.max(w_raw[mname])), 5),
        })
    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(TABLES_DIR / "weights_epsilon_winsor_sensitivity.csv", index=False)

    # Save weights archive
    np.savez_compressed(
        DATA_DIR / "objective_weights.npz",
        eps_main=np.array([EPS_MAIN]),
        **{f"full_{k}": v for k, v in w_full.items()},
        **{f"panel_{k}": v for k, v in w_panel.items()},
        **{f"raw_{k}": v for k, v in w_raw.items()},
    )

    print("=== TABLE 2: OBJECTIVE WEIGHTS (FULL m=6,819, eps=0.01) ===")
    print(t2.to_string(index=False))
    print("\n=== BARYCENTER OPTIMALITY VERIFICATION ===")
    print(bary_df.to_string(index=False))
    print("\n=== EPSILON & WINSORIZATION WEIGHT SENSITIVITY ===")
    print(sens_df.to_string(index=False))


if __name__ == "__main__":
    main()
