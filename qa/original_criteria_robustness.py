import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(r"C:\Users\adimhsd\OpenBot\Shared\riset-bkd\semester-2-hybrid-dss")
sys.path.insert(0, str(ROOT / "src"))
from mcdm_core import (  # noqa: E402
    winsorize_matrix, to_strictly_positive, weights_entropy, weights_critic,
    weights_merec, weights_hybrid_geometric, rank_mabac,
)

NEW_COLS = [
    "ROA(A) before interest and % after tax", "Operating Gross Margin", "Current Ratio",
    "Working Capital to Total Assets", "Total Asset Turnover", "Cash flow rate",
    "Debt ratio %", "Borrowing dependency", "Total expense/Assets",
    "Current Liability to Current Assets",
]
OLD_COLS = NEW_COLS[:8] + ["Operating Expense Rate", "Interest Expense Ratio"]
TYPES = ["benefit"] * 6 + ["cost"] * 4

df = pd.read_csv(ROOT / "data" / "taiwanese_bankruptcy.csv")
df.columns = [c.strip() for c in df.columns]
y = df["Bankrupt?"].astype(int).values
rows = []
for label, cols in [("canonical_replaced", NEW_COLS), ("original_candidates", OLD_COLS)]:
    X = winsorize_matrix(df[cols].astype(float).values, 0.01, 0.99)
    Xp = to_strictly_positive(X, 0.01)
    w_e = weights_entropy(Xp)
    w_c = weights_critic(X, TYPES)
    w_m = weights_merec(Xp, TYPES)
    w_g = weights_hybrid_geometric([w_e, w_c, w_m])
    for scheme, w in [("Entropy", w_e), ("CRITIC", w_c), ("MEREC", w_m), ("Hybrid_Geo", w_g)]:
        score = rank_mabac(Xp, w, TYPES, norm="minmax")
        risk = -score
        n = len(y)
        k10 = max(1, int(round(n * 0.10)))
        order = np.argsort(-risk)
        cap10 = float(y[order[:k10]].sum() / y.sum() * 100.0)
        rows.append({
            "criteria_set": label,
            "weight_scheme": scheme,
            "ranker": "MABAC",
            "ROC_AUC": round(float(roc_auc_score(y, risk)), 4),
            "PR_AUC": round(float(average_precision_score(y, risk)), 4),
            "Bottom10_Capture_Pct": round(cap10, 2),
            "Bottom10_Lift": round(cap10 / 10.0, 3),
            "top_weight_criterion_index": int(np.argmax(w)) + 1,
            "top_weight": round(float(np.max(w)), 4),
        })
out = pd.DataFrame(rows)
out.to_csv(ROOT / "qa" / "original_criteria_robustness.csv", index=False)
print(out.to_string(index=False))
(ROOT / "qa" / "original_criteria_robustness.json").write_text(out.to_json(orient="records", indent=2), encoding="utf-8")
