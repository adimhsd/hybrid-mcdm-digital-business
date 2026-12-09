import json
import platform
import subprocess
import sys
import time
import importlib.metadata as md
from config import SRC_DIR, TABLES_DIR, RANDOM_STATE, RAW_SHA256

SCRIPTS = [
    "01_ingest_and_audit.py",
    "02_objective_weights.py",
    "03_mcdm_ranking_and_norm.py",
    "04_sensitivity_and_rank_reversal.py",
    "05_external_ground_truth.py",
    "06_generate_figures.py",
]

TRACKED_PKGS = ["numpy", "scipy", "pandas", "scikit-learn", "matplotlib", "seaborn", "pyarrow"]


def main():
    t_all = time.time()
    timings = {}
    for sc in SCRIPTS:
        t0 = time.time()
        subprocess.run([sys.executable, str(SRC_DIR / sc)], check=True)
        timings[sc] = round(time.time() - t0, 2)
    manifest = {
        "python_version": sys.version,
        "platform": platform.platform(),
        "random_state": RANDOM_STATE,
        "dataset": "UCI Taiwanese Bankruptcy Prediction (ID 572, DOI 10.24432/C5004D)",
        "dataset_sha256": RAW_SHA256,
        "package_versions": {p: md.version(p) for p in TRACKED_PKGS},
        "script_timings_sec": timings,
        "total_elapsed_sec": round(time.time() - t_all, 2),
    }
    with open(TABLES_DIR / "run_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print("Run manifest saved. Total elapsed:", manifest["total_elapsed_sec"], "s")


if __name__ == "__main__":
    main()
