"""Standalone repository audit for the hybrid-mcdm-digital-business CRORR package."""

import csv
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SHA256 = "67BF2E7C75490F7AD3F76BBCE57D49CDC25967CDAB607527B94F944863FA14D8"
MAX_GITHUB_BYTES = 100 * 1024 * 1024

TEXT_EXTS = {".md", ".py", ".bib", ".ris", ".txt", ".json"}
SKIP_DIRS = {".git", ".venv", "__pycache__"}

FORBIDDEN_TERMS = (
    "MI" + "SRO",
    "2962" + "-7842",
    "Qona" + "'ah",
    "Arief " + "Surya",
    "Muhamad " + "Rifaldi",
    "C:\\" + "Users\\",
    "ord" + ".pwr.edu.pl",
    "experiment_results" + "_ord",
    "references_" + "ord_" + "complete",
    "ord" + ".cls",
)

REQUIRED_FIGURES = [
    "fig1_hybrid_mcdm_architecture.png",
    "fig2_objective_weights_and_corr.png",
    "fig3_rank_agreement_16x16.png",
    "fig4_normalization_sensitivity.png",
    "fig5_weight_sensitivity_oat_mc.png",
    "fig6_rank_reversal_robustness.png",
    "fig7_external_ground_truth_validation.png",
]

REQUIRED_TABLES = [
    "dataset_audit.json",
    "table1_criteria_descriptives.csv",
    "table2_objective_weights.csv",
    "weights_barycenter_optimality.csv",
    "table3_panel50_rankings.csv",
    "table4a_rank_agreement_summary.csv",
    "table4b_normalization_sensitivity.csv",
    "table5a_oat_sensitivity.csv",
    "table5b_montecarlo_dirichlet.csv",
    "table6_rank_reversal.csv",
    "table7_external_ground_truth.csv",
    "ground_truth_significance.json",
    "largescale_timings_ms.json",
    "run_manifest.json",
]


def iter_repo_files(exts=None):
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        if any(part in SKIP_DIRS for part in p.relative_to(ROOT).parts):
            continue
        if exts is None or p.suffix.lower() in exts:
            yield p


def load_csv_rows(path: Path):
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def fmt_id(val: float, decimals: int) -> str:
    return f"{val:.{decimals}f}".replace(".", ",")


def main() -> int:
    checks = []

    def record(name: str, cond: bool, detail: str):
        checks.append((name, bool(cond), detail))

    # 1. Zero em-dash across all text/code/reference files
    em_hits = []
    for p in iter_repo_files(TEXT_EXTS):
        cnt = p.read_text(encoding="utf-8", errors="ignore").count("\u2014")
        if cnt:
            em_hits.append(f"{p.relative_to(ROOT)}:{cnt}")
    record("zero_em_dash", len(em_hits) == 0, ", ".join(em_hits) or "0 occurrences")

    # 2. Zero legacy journal, former co-author, or hardcoded local Windows paths
    legacy_hits = []
    for p in iter_repo_files(TEXT_EXTS):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for term in FORBIDDEN_TERMS:
            if term.lower() in txt.lower():
                legacy_hits.append(f"{p.relative_to(ROOT)}:{term}")
    record("zero_legacy_refs", len(legacy_hits) == 0, ", ".join(legacy_hits) or "clean")

    # 3. CRORR bibliography completeness (30 entries + 30 DOIs in both BibTeX and RIS) and clean repo file alignment
    bib_path = ROOT / "references" / "references_crorr_complete.bib"
    ris_path = ROOT / "references" / "references_crorr_complete.ris"
    bib_txt = bib_path.read_text(encoding="utf-8") if bib_path.exists() else ""
    ris_txt = ris_path.read_text(encoding="utf-8") if ris_path.exists() else ""
    bib_entries = len(re.findall(r"^@", bib_txt, re.M))
    bib_dois = len(re.findall(r"^\s*doi\s*=", bib_txt, re.M | re.I))
    ris_entries = len(re.findall(r"^TY\s+-", ris_txt, re.M))
    ris_dois = len(re.findall(r"^DO\s+-", ris_txt, re.M))
    record(
        "crorr_references_30",
        bib_entries == 30 and bib_dois == 30 and ris_entries == 30 and ris_dois == 30,
        f"bib={bib_entries}/{bib_dois}, ris={ris_entries}/{ris_dois}",
    )
    stale_files_absent = (
        (ROOT / "experiment_results.md").exists()
        and not (ROOT / ("experiment_results" + "_ord.md")).exists()
        and not (ROOT / "references" / ("references_" + "ord_complete.bib")).exists()
        and not (ROOT / "references" / ("references_" + "ord_complete.ris")).exists()
    )
    record("crorr_clean_filenames", stale_files_absent, "experiment_results.md present; stale ORD files removed")

    # 4. Dataset checksum, figures, and tables
    csv_path = ROOT / "data" / "taiwanese_bankruptcy.csv"
    sha_ok = False
    sha_val = "missing"
    if csv_path.exists():
        sha_val = hashlib.sha256(csv_path.read_bytes()).hexdigest().upper()
        sha_ok = sha_val == EXPECTED_SHA256
    record("dataset_sha256", sha_ok, sha_val)

    missing_figs = [f for f in REQUIRED_FIGURES if not (ROOT / "outputs" / "figures" / f).exists()]
    missing_tabs = [t for t in REQUIRED_TABLES if not (ROOT / "outputs" / "tables" / t).exists()]
    record(
        "outputs_artifacts",
        not missing_figs and not missing_tabs,
        f"missing_figs={missing_figs}, missing_tabs={missing_tabs}",
    )

    # 5. README metadata and numerical parity against CSV/JSON outputs
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    authors_ok = all(
        name in readme for name in ("Adi Muhamad Muhsidi", "Fahmi Yusuf", "Satria Abadi", "Croatian Operational Research Review")
    )
    record("readme_crorr_authors", authors_ok, "3 CRORR authors + journal present")

    t_bary = {r["Weight_Scheme"]: r for r in load_csv_rows(ROOT / "outputs" / "tables" / "weights_barycenter_optimality.csv")}
    t_agree = {r["Pair"]: r for r in load_csv_rows(ROOT / "outputs" / "tables" / "table4a_rank_agreement_summary.csv")}
    t_mc = {
        (r["Dirichlet_Alpha"], r["Ranker"]): r
        for r in load_csv_rows(ROOT / "outputs" / "tables" / "table5b_montecarlo_dirichlet.csv")
    }
    t_rr = {
        (r["Protocol"], r["Ranker"]): r
        for r in load_csv_rows(ROOT / "outputs" / "tables" / "table6_rank_reversal.csv")
    }
    t_gt = {r["Model_Key"]: r for r in load_csv_rows(ROOT / "outputs" / "tables" / "table7_external_ground_truth.csv")}
    audit_json = json.loads((ROOT / "outputs" / "tables" / "dataset_audit.json").read_text(encoding="utf-8"))

    expected_tokens = [
        f"{audit_json['n_enterprises']:,}".replace(",", "."),
        fmt_id(float(t_bary["Hybrid_Geo"]["Mean_KL_Div_to_Base"]), 4),
        fmt_id(float(t_agree["ALL 16 HYBRIDS (Mean Off-Diagonal)"]["Panel50_Spearman"]), 4),
        fmt_id(float(t_agree["MOORA vs MABAC"]["Panel50_Spearman"]), 4),
        fmt_id(float(t_agree["MOORA vs MABAC"]["Full6819_Spearman"]), 4),
        fmt_id(float(t_mc[("100", "MABAC")]["Mean_Top10_Retention_Pct"]), 2) + "%",
        fmt_id(float(t_rr[("Sequential_Worst_Deletion_10_Steps", "MABAC")]["Top10_Exact_Order_Preserved_Pct"]), 1) + "%",
        fmt_id(float(t_rr[("Sequential_Worst_Deletion_10_Steps", "MABAC")]["Mean_Pairwise_RR_Rate_Pct"]), 3) + "%",
        fmt_id(float(t_rr[("Sequential_Worst_Deletion_10_Steps", "TOPSIS")]["Mean_Pairwise_RR_Rate_Pct"]), 3) + "%",
        fmt_id(float(t_gt["CRITIC__MABAC"]["ROC_AUC"]), 4),
        fmt_id(float(t_gt["CRITIC__MABAC"]["Bottom10_Lift"]), 2) + "x",
        fmt_id(float(t_gt["Hybrid_Geo__MABAC"]["ROC_AUC"]), 4),
    ]
    missing_tokens = [tok for tok in expected_tokens if tok not in readme]
    record("readme_numeric_parity", not missing_tokens, f"checked {len(expected_tokens)} tokens; missing={missing_tokens}")

    # 6. GitHub 100 MB file-size limit
    oversized = [
        f"{p.relative_to(ROOT)} ({p.stat().st_size / (1024 * 1024):.2f} MB)"
        for p in iter_repo_files()
        if p.stat().st_size >= MAX_GITHUB_BYTES
    ]
    record("github_size_limit", not oversized, ", ".join(oversized) or "all files < 100 MB")

    failed = 0
    for name, ok, detail in checks:
        tag = "PASS" if ok else "FAIL"
        if not ok:
            failed += 1
        print(f"[{tag}] {name}: {detail}")
    print(f"Summary: {len(checks) - failed}/{len(checks)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
