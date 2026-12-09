from pathlib import Path

p = Path(r"C:\Users\adimhsd\OpenBot\Shared\riset-bkd\semester-2-hybrid-dss\manuscript\full_manuscript_misro.md")
t = p.read_text(encoding="utf-8")

repls = [
    # Abstract + framing terminology
    ("4×4 factorial multi-criteria optimization framework", "4 × 4 full-crossing multi-criteria optimization framework"),
    ("zero-training CRITIC–MABAC", "label-free CRITIC–MABAC"),
    ("a zero-training, fully inspectable ranking mechanism", "a label-free-at-scoring, fully inspectable ranking mechanism"),
    ("leaving the factorial interaction between objective weighting geometry", "leaving the crossed behavior between objective weighting geometry"),
    ("a $4 \\times 4$ factorial hybrid multi-criteria optimization framework", "a $4 \\times 4$ full-crossing hybrid multi-criteria optimization framework"),
    ("**Full $4 \\times 4$ Factorial Benchmarking and Normalization Audit:**", "**Full $4 \\times 4$ Crossed Benchmarking and Normalization Audit:**"),
    ("**Large-Scale Zero-Training Ground-Truth Validation:**", "**Large-Scale Label-Free Ground-Truth Validation:**"),
    ("The `Bankrupt?` label is strictly excluded from all weighting, normalization, and ranking steps", "The `Bankrupt?` label is strictly excluded from all weighting, normalization, ranking, and scoring steps"),
    ("**Pillar 4 — Zero-Training External Ground-Truth Validation", "**Pillar 4 — Label-Free External Ground-Truth Validation"),
    # Table 1 / results text
    ("($p < 10^{-11}$ across all ten attributes)", "($p < 10^{-10}$ across all ten attributes)"),
    ("Confirming the pre-modeling audit, the two replaced candidates (`C9` Total Expense/Assets `0.6337` and `C10` Current Liability/Current Assets `0.8097`) exhibited clean bounded distributions and strong monotonic economic separation.",
     "The two replacement criteria—`C9` Total Expense/Assets (`0.6337`) and `C10` Current Liability/Current Assets (`0.8097`)—also exhibited bounded distributions and monotonic economic separation. A post-hoc sensitivity re-run retaining the two original candidates produced materially weaker MABAC discrimination (ROC-AUC `0.7304–0.8743`) than the canonical set (`0.9141–0.9219`), showing that the label-informed criterion screen materially affects performance and is disclosed here rather than presented as label-blind feature discovery."),
    # Panel counts
    ("**19 of the Bottom-20 firms (95%)**", "**18 of the Bottom-20 firms (90%)**"),
    # Results / table labels
    ("all 16 zero-training hybrid MCDM combinations", "all 16 label-free hybrid MCDM combinations"),
    ("**Zero-training `CRITIC–MABAC`**", "**Label-free `CRITIC–MABAC`**"),
    ("#1 in zero-training bankruptcy discrimination", "#1 in label-free bankruptcy discrimination"),
    ("comparing all 16 zero-training hybrid MCDM models", "comparing all 16 label-free hybrid MCDM models"),
    ("cumulative bankruptcy capture gain for zero-training Hybrid Geometric MCDM", "cumulative bankruptcy capture gain for label-free Hybrid Geometric MCDM"),
    ("requires **no historical default labels**", "requires **no default labels at scoring time**"),
    # Conclusion
    ("$4 \\times 4$ factorial objective weighting and compromise", "$4 \\times 4$ full-crossing objective weighting and compromise"),
    ("zero-training **CRITIC–MABAC** (`ROC-AUC = 0.9219`, `PR-AUC = 0.3599`, Lift `7.32x`) and **Hybrid_Geo–MABAC** (`0.9193`) significantly outperformed Entropy and MEREC hybrids ($p \\le 0.040$)",
     "label-free **CRITIC–MABAC** (`ROC-AUC = 0.9219`, `PR-AUC = 0.3599`, Lift `7.32x`) achieved the highest discrimination, while **Hybrid_Geo–MABAC** (`0.9193`) significantly outperformed the Entropy and MEREC counterparts ($p \\le 0.040$)"),
    ("Pareto-optimal, zero-training decision framework", "Pareto-optimal, label-free-at-scoring decision framework"),
    # AI declaration
    ("Portions of this manuscript were edited and refined with the assistance of generative artificial intelligence tools (Google Gemini via the OpenBot local research assistant environment).",
     "Portions of this manuscript were edited and refined with the assistance of generative artificial intelligence tools deployed through the OpenBot local research-assistant environment (large language model assistants used for drafting, editing, and code review)."),
]

for old, new in repls:
    n = t.count(old)
    if n != 1:
        raise SystemExit(f"Expected 1 occurrence, found {n}: {old[:80]!r}")
    t = t.replace(old, new)

# Table 6 paradigm labels
t = t.replace("| Zero-Training |", "| Label-Free |")

# Insert method disclosures
anchor1 = "Table 1 details all ten verified criteria and their empirical distributions."
insert1 = (" Because this audit also consulted univariate AUC, the criterion screen was label-informed; "
           "the canonical set is therefore treated as a pre-specified analytical configuration rather than a label-blind discovery, "
           "and its sensitivity to retaining the two original candidates is reported in Section 3.1.")
if t.count(anchor1) != 1:
    raise SystemExit("anchor1 not unique")
t = t.replace(anchor1, anchor1 + insert1)

anchor2 = "To isolate normalization sensitivity [6], [25], all four rankers are cross-evaluated under Vector, Min-Max, and Linear Max-Min Ratio normalization at fixed $\\mathbf{w}^{(\\text{Hyb-Geo})}$."
insert2 = ("\n\nBecause `Hybrid_Geo` is algebraically derived from the three base weight vectors, the 16-cell grid is a full-crossing evaluation benchmark rather than a factorial experiment with four independent factor levels; "
           "results are therefore interpreted as comparative architecture performance, not as causal main effects or interaction estimates.")
if t.count(anchor2) != 1:
    raise SystemExit("anchor2 not unique")
t = t.replace(anchor2, anchor2 + insert2)

# Limitations: three -> four, append fourth limitation
old_lim = ("Three limitations frame future research transparently. First, the UCI Taiwanese Bankruptcy archive (1999–2009) represents historical corporate financials used here as a **controlled continuous-ratio mathematical benchmark** rather than live streaming fintech telemetry; validating the framework on real-time digital lending, e-commerce merchant cash-flow, and Southeast Asian SME credit panels is a priority next step. Second, purely objective weights assume all ten financial criteria carry equal managerial policy legitimacy unless bounded; integrating hybrid subjective–objective constraints (e.g., regulatory capital floors alongside CRITIC/MGC weights) merits investigation. Third, extending the simplex barycenter analysis to non-stationary temporal panels and fuzzy/interval financial uncertainty represents a fertile direction for applied decision mathematics.")
new_lim = ("Four limitations frame future research transparently. First, the UCI Taiwanese Bankruptcy archive (1999–2009) represents historical corporate financials used here as a **controlled continuous-ratio mathematical benchmark** rather than live streaming fintech telemetry; validating the framework on real-time digital lending, e-commerce merchant cash-flow, and Southeast Asian SME credit panels is a priority next step. Second, purely objective weights assume all ten financial criteria carry equal managerial policy legitimacy unless bounded; integrating hybrid subjective–objective constraints (e.g., regulatory capital floors alongside CRITIC/MGC weights) merits investigation. Third, extending the simplex barycenter analysis to non-stationary temporal panels and fuzzy/interval financial uncertainty represents a fertile direction for applied decision mathematics. Fourth, although the ranking scores themselves are label-free, the criterion audit and the selection of the best-performing hybrid were informed by bankruptcy outcomes; the reported AUCs are therefore post-hoc descriptive estimates rather than pre-registered out-of-sample results, and prospective evaluation on live lending portfolios is required before operational deployment.")
if t.count(old_lim) != 1:
    raise SystemExit("limitations anchor not unique")
t = t.replace(old_lim, new_lim)

# Table 1 p-value bounds: make every "<10^-k" strictly below the actual p-value
p_fixes = {
    "| $C_3$ | Current Ratio | Liquidity | Benefit | 0.01059 | 0.01077 | 0.00603 | $<10^{-55}$ | 0.8099 |":
    "| $C_3$ | Current Ratio | Liquidity | Benefit | 0.01059 | 0.01077 | 0.00603 | $<10^{-54}$ | 0.8099 |",
    "| $C_4$ | Working Capital / Assets | Liquidity | Benefit | 0.81028 | 0.81182 | 0.75287 | $<10^{-46}$ | 0.7829 |":
    "| $C_4$ | Working Capital / Assets | Liquidity | Benefit | 0.81028 | 0.81182 | 0.75287 | $<10^{-45}$ | 0.7829 |",
    "| $C_5$ | Total Asset Turnover | Efficiency | Benefit | 0.11844 | 0.11994 | 0.08396 | $<10^{-13}$ | 0.6471 |":
    "| $C_5$ | Total Asset Turnover | Efficiency | Benefit | 0.11844 | 0.11994 | 0.08396 | $<10^{-12}$ | 0.6471 |",
    "| $C_9$ | Total Expense / Assets | Efficiency | Cost | 0.02267 | 0.02254 | 0.03204 | $<10^{-11}$ | 0.6337 |":
    "| $C_9$ | Total Expense / Assets | Efficiency | Cost | 0.02267 | 0.02254 | 0.03204 | $<10^{-10}$ | 0.6337 |",
    "| $C_{10}$ | Current Liab. / Current Assets | Solvency | Cost | 0.02760 | 0.02713 | 0.04767 | $<10^{-55}$ | 0.8097 |":
    "| $C_{10}$ | Current Liab. / Current Assets | Solvency | Cost | 0.02760 | 0.02713 | 0.04767 | $<10^{-54}$ | 0.8097 |",
}
for old, new in p_fixes.items():
    if t.count(old) != 1:
        raise SystemExit(f"p table row not unique: {old[:60]}")
    t = t.replace(old, new)

p.write_text(t, encoding="utf-8")
print("updated", p)
