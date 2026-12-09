import hashlib
import json
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, skew
from sklearn.metrics import roc_auc_score

from config import (
    RANDOM_STATE, RAW_CSV, DATA_DIR, TABLES_DIR,
    CRITERIA_SPEC, CRITERIA_CODES, CRITERIA_RAW_COLS, CRITERIA_TYPES
)
from mcdm_core import winsorize_matrix


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def main():
    df = pd.read_csv(RAW_CSV)
    df.columns = [c.strip() for c in df.columns]
    file_sha = sha256_file(RAW_CSV)

    y = df["Bankrupt?"].astype(int).values
    n_total = int(len(df))
    n_bankrupt = int(y.sum())
    n_healthy = int((y == 0).sum())
    n_missing = int(df.isna().sum().sum())

    # Extract 10 canonical criteria matrix
    X_raw = df[CRITERIA_RAW_COLS].astype(float).values
    X_win = winsorize_matrix(X_raw, q_low=0.01, q_high=0.99)

    # Table 1: Criteria Descriptives (Raw & Winsorized + Healthy vs Bankrupt + Mann-Whitney U + Single-Criterion AUC)
    rows = []
    for idx, (code, raw_col, short_name, pillar, ctype) in enumerate(CRITERIA_SPEC):
        s_raw = X_raw[:, idx]
        s_win = X_win[:, idx]
        s_h = s_win[y == 0]
        s_b = s_win[y == 1]
        _, p_mw = mannwhitneyu(s_h, s_b, alternative="two-sided")
        auc_single = roc_auc_score(y, -s_win if ctype == "benefit" else s_win)
        rows.append({
            "Code": code,
            "Criterion_Name": short_name,
            "Original_UCI_Column": raw_col,
            "Pillar": pillar,
            "Type": ctype.capitalize(),
            "Raw_Min": round(float(np.min(s_raw)), 5),
            "Raw_Max": round(float(np.max(s_raw)), 5),
            "Win_Mean": round(float(np.mean(s_win)), 5),
            "Win_SD": round(float(np.std(s_win, ddof=1)), 5),
            "Win_Median": round(float(np.median(s_win)), 5),
            "Win_IQR": round(float(np.quantile(s_win, 0.75) - np.quantile(s_win, 0.25)), 5),
            "Win_Skewness": round(float(skew(s_win)), 3),
            "Healthy_Median": round(float(np.median(s_h)), 5),
            "Bankrupt_Median": round(float(np.median(s_b)), 5),
            "MWU_p_value": float(p_mw),
            "Single_Criterion_ROC_AUC": round(float(auc_single), 4),
        })
    t1 = pd.DataFrame(rows)
    t1.to_csv(TABLES_DIR / "table1_criteria_descriptives.csv", index=False)

    # Correlation matrix on winsorized 10 criteria (for CRITIC redundancy discussion & Fig 2b)
    corr_df = pd.DataFrame(X_win, columns=CRITERIA_CODES).corr(method="pearson").round(4)
    corr_df.to_csv(TABLES_DIR / "criteria_correlation_matrix.csv")

    # Build deterministic Stratified Controlled Panel (m = 50: 25 Healthy + 25 Bankrupt, seed=42)
    rng = np.random.default_rng(RANDOM_STATE)
    healthy_idx = np.where(y == 0)[0]
    bankrupt_idx = np.where(y == 1)[0]
    sel_h = np.sort(rng.choice(healthy_idx, size=25, replace=False))
    sel_b = np.sort(rng.choice(bankrupt_idx, size=25, replace=False))
    panel_idx = np.concatenate([sel_h, sel_b])

    panel_df = pd.DataFrame(X_win[panel_idx], columns=CRITERIA_CODES)
    panel_df.insert(0, "Alt_ID", [f"F{i+1:02d}" for i in range(len(panel_idx))])
    panel_df.insert(1, "Original_Row_Idx", panel_idx)
    panel_df["Bankrupt"] = y[panel_idx]
    panel_df.to_csv(TABLES_DIR / "panel50_decision_matrix.csv", index=False)

    # Save prepared clean arrays for downstream scripts
    np.savez_compressed(
        DATA_DIR / "prepared_matrices.npz",
        X_raw=X_raw,
        X_win=X_win,
        y=y,
        panel_idx=panel_idx,
    )

    audit = {
        "dataset_name": "UCI Taiwanese Bankruptcy Prediction (ID 572)",
        "doi": "10.24432/C5004D",
        "license": "CC BY 4.0",
        "sha256": file_sha,
        "n_enterprises": n_total,
        "n_raw_features": int(df.shape[1] - 1),
        "n_missing_total": n_missing,
        "n_healthy": n_healthy,
        "n_bankrupt": n_bankrupt,
        "bankruptcy_prevalence_pct": round(n_bankrupt / n_total * 100.0, 3),
        "n_selected_criteria": len(CRITERIA_SPEC),
        "n_benefit": sum(1 for t in CRITERIA_TYPES if t == "benefit"),
        "n_cost": sum(1 for t in CRITERIA_TYPES if t == "cost"),
        "panel50_composition": {"total": 50, "healthy": 25, "bankrupt": 25, "seed": RANDOM_STATE},
        "excluded_audit_notes": (
            "Operating Expense Rate (TEJ mixed scale p99=9.79e+09) replaced by Total expense/Assets [0,1]; "
            "Interest Expense Ratio (non-monotonic directionality AUC=0.2824) replaced by Current Liability to Current Assets [0,1] (AUC=0.8097)."
        ),
    }
    with open(TABLES_DIR / "dataset_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    print("Audit complete:", json.dumps(audit, indent=2))
    print("\nTable 1 Summary:")
    print(t1[["Code", "Criterion_Name", "Type", "Win_Median", "Healthy_Median", "Bankrupt_Median", "Single_Criterion_ROC_AUC"]].to_string(index=False))


if __name__ == "__main__":
    main()
