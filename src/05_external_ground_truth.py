import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from config import RANDOM_STATE, DATA_DIR, TABLES_DIR


def capture_and_lift(y_true: np.ndarray, risk_score: np.ndarray, frac: float):
    """Fraction of actual bankruptcies captured in top `frac` highest-risk (lowest health score) firms."""
    n = len(y_true)
    k = max(1, int(round(n * frac)))
    order = np.argsort(-risk_score)
    cap = float(y_true[order[:k]].sum() / max(y_true.sum(), 1) * 100.0)
    lift = cap / (frac * 100.0)
    return round(cap, 2), round(lift, 3)


def bootstrap_auc_ci(y_true: np.ndarray, risk_score: np.ndarray, n_boot: int = 1000, seed: int = RANDOM_STATE):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        aucs.append(roc_auc_score(yt, risk_score[idx]))
    return round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)


def paired_bootstrap_diff_p(y_true: np.ndarray, score_a: np.ndarray, score_b: np.ndarray, n_boot: int = 1000, seed: int = RANDOM_STATE):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        diffs.append(roc_auc_score(yt, score_a[idx]) - roc_auc_score(yt, score_b[idx]))
    diffs = np.asarray(diffs)
    p_two = float(2.0 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)))
    return {
        "mean_diff": round(float(np.mean(diffs)), 5),
        "ci95": [round(float(np.percentile(diffs, 2.5)), 5), round(float(np.percentile(diffs, 97.5)), 5)],
        "p_value_two_sided": round(min(p_two, 1.0), 5),
    }


def main():
    d = np.load(DATA_DIR / "prepared_matrices.npz")
    X_win = d["X_win"]
    y = d["y"]
    df_sc = pd.read_parquet(DATA_DIR / "full_mcdm_scores.parquet")

    weight_methods = ["Entropy", "CRITIC", "MEREC", "Hybrid_Geo", "Hybrid_Lin"]
    rank_methods = ["MOORA", "MABAC", "MARCOS", "TOPSIS"]

    rows = []
    risk_scores_store = {}
    for wm in weight_methods:
        for rm in rank_methods:
            key = f"{wm}__{rm}"
            # Higher MCDM score = healthier firm => distress risk = -score
            risk = -df_sc[key].values
            risk_scores_store[key] = risk
            auc = float(roc_auc_score(y, risk))
            pr = float(average_precision_score(y, risk))
            ci_lo, ci_hi = bootstrap_auc_ci(y, risk, n_boot=1000, seed=RANDOM_STATE)
            c5, l5 = capture_and_lift(y, risk, 0.05)
            c10, l10 = capture_and_lift(y, risk, 0.10)
            c20, l20 = capture_and_lift(y, risk, 0.20)
            rows.append({
                "Paradigm": "Zero-Training MCDM",
                "Weight_Scheme": wm,
                "Ranker": rm,
                "Model_Key": key,
                "ROC_AUC": round(auc, 4),
                "ROC_AUC_CI95": f"[{ci_lo:.4f}, {ci_hi:.4f}]",
                "PR_AUC": round(pr, 4),
                "Bottom5_Capture_Pct": c5,
                "Bottom5_Lift": l5,
                "Bottom10_Capture_Pct": c10,
                "Bottom10_Lift": l10,
                "Bottom20_Capture_Pct": c20,
                "Bottom20_Lift": l20,
            })

    # Reference Supervised Baselines (10-Fold Stratified CV on exact same 10 winsorized criteria)
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
    sup_models = {
        "Supervised_LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE)),
        ]),
        "Supervised_RandomForest": RandomForestClassifier(
            n_estimators=300, max_depth=8, min_samples_leaf=5, n_jobs=-1, random_state=RANDOM_STATE
        ),
    }
    for sname, est in sup_models.items():
        oof_prob = np.zeros(len(y), dtype=float)
        for tr_i, va_i in skf.split(X_win, y):
            est.fit(X_win[tr_i], y[tr_i])
            oof_prob[va_i] = est.predict_proba(X_win[va_i])[:, 1]
        risk_scores_store[sname] = oof_prob
        auc = float(roc_auc_score(y, oof_prob))
        pr = float(average_precision_score(y, oof_prob))
        ci_lo, ci_hi = bootstrap_auc_ci(y, oof_prob, n_boot=1000, seed=RANDOM_STATE)
        c5, l5 = capture_and_lift(y, oof_prob, 0.05)
        c10, l10 = capture_and_lift(y, oof_prob, 0.10)
        c20, l20 = capture_and_lift(y, oof_prob, 0.20)
        rows.append({
            "Paradigm": "Supervised Baseline (10-Fold CV)",
            "Weight_Scheme": "Supervised",
            "Ranker": sname.replace("Supervised_", ""),
            "Model_Key": sname,
            "ROC_AUC": round(auc, 4),
            "ROC_AUC_CI95": f"[{ci_lo:.4f}, {ci_hi:.4f}]",
            "PR_AUC": round(pr, 4),
            "Bottom5_Capture_Pct": c5,
            "Bottom5_Lift": l5,
            "Bottom10_Capture_Pct": c10,
            "Bottom10_Lift": l10,
            "Bottom20_Capture_Pct": c20,
            "Bottom20_Lift": l20,
        })

    t7 = pd.DataFrame(rows)
    t7.to_csv(TABLES_DIR / "table7_external_ground_truth.csv", index=False)

    # Save cumulative capture curves (every 5% from 0% to 100%) for Fig 7
    curve_keys = [
        "Hybrid_Geo__MOORA", "Hybrid_Geo__MABAC", "Hybrid_Geo__MARCOS", "Hybrid_Geo__TOPSIS",
        "Supervised_LogisticRegression", "Supervised_RandomForest"
    ]
    curve_rows = []
    for k in curve_keys:
        sc = risk_scores_store[k]
        order = np.argsort(-sc)
        y_ord = y[order]
        tot_b = float(y.sum())
        for pct in range(0, 105, 5):
            idx_end = int(round(len(y) * pct / 100.0))
            cap = float(y_ord[:idx_end].sum() / tot_b * 100.0) if idx_end > 0 else 0.0
            curve_rows.append({"Series": k, "Top_Risk_Pct": pct, "Cumulative_Bankruptcy_Capture_Pct": round(cap, 2)})
    pd.DataFrame(curve_rows).to_csv(TABLES_DIR / "ground_truth_capture_curves.csv", index=False)

    # Paired bootstrap significance tests: best zero-training MCDM vs single-weight counterparts & supervised LR
    mcdm_sub = t7[t7["Paradigm"] == "Zero-Training MCDM"].sort_values("ROC_AUC", ascending=False)
    best_mcdm_key = str(mcdm_sub.iloc[0]["Model_Key"])
    best_hyb_geo_key = str(mcdm_sub[mcdm_sub["Weight_Scheme"] == "Hybrid_Geo"].iloc[0]["Model_Key"])
    best_rm = best_hyb_geo_key.split("__")[1]

    sig = {
        "best_overall_mcdm": best_mcdm_key,
        "best_hybrid_geo_mcdm": best_hyb_geo_key,
        "comparisons": {},
    }
    for comp_k in [f"Entropy__{best_rm}", f"CRITIC__{best_rm}", f"MEREC__{best_rm}", f"Hybrid_Lin__{best_rm}",
                   "Supervised_LogisticRegression", "Supervised_RandomForest"]:
        if comp_k != best_hyb_geo_key:
            sig["comparisons"][f"{best_hyb_geo_key}_vs_{comp_k}"] = paired_bootstrap_diff_p(
                y, risk_scores_store[best_hyb_geo_key], risk_scores_store[comp_k]
            )
    with open(TABLES_DIR / "ground_truth_significance.json", "w", encoding="utf-8") as f:
        json.dump(sig, f, indent=2)

    # Also save OOF probabilities of supervised models for ROC curve plotting in Fig 7
    np.savez_compressed(DATA_DIR / "ground_truth_risk_scores.npz", **risk_scores_store)

    print("=== TABLE 7: EXTERNAL GROUND-TRUTH VALIDATION (m=6,819) ===")
    print(t7[["Weight_Scheme", "Ranker", "ROC_AUC", "ROC_AUC_CI95", "PR_AUC", "Bottom5_Capture_Pct", "Bottom10_Capture_Pct", "Bottom20_Capture_Pct", "Bottom10_Lift"]].to_string(index=False))
    print("\nPaired Bootstrap Significance:")
    print(json.dumps(sig, indent=2))


if __name__ == "__main__":
    main()
