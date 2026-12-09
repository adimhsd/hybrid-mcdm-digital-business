from pathlib import Path

RANDOM_STATE = 42

PROJ_DIR = Path(r"C:\Users\adimhsd\OpenBot\Shared\riset-bkd\semester-2-hybrid-dss")
DATA_DIR = PROJ_DIR / "data"
SRC_DIR = PROJ_DIR / "src"
OUT_DIR = PROJ_DIR / "outputs"
TABLES_DIR = OUT_DIR / "tables"
FIGURES_DIR = OUT_DIR / "figures"

for d in [DATA_DIR, SRC_DIR, TABLES_DIR, FIGURES_DIR]:
    d.mkdir(parents=True, exist_ok=True)

RAW_CSV = DATA_DIR / "taiwanese_bankruptcy.csv"
RAW_SHA256 = "67BF2E7C75490F7AD3F76BBCE57D49CDC25967CDAB607527B94F944863FA14D8"

# 10 canonical continuous financial health criteria across 5 pillars (6 Benefit, 4 Cost)
# Verified clean directionality & scale from UCI ID 572 (Taiwan Economic Journal)
CRITERIA_SPEC = [
    ("C1",  "ROA(A) before interest and % after tax", "ROA (After Tax)",               "Profitability", "benefit"),
    ("C2",  "Operating Gross Margin",                 "Operating Gross Margin",        "Profitability", "benefit"),
    ("C3",  "Current Ratio",                          "Current Ratio",                 "Liquidity",     "benefit"),
    ("C4",  "Working Capital to Total Assets",        "Working Capital / Assets",      "Liquidity",     "benefit"),
    ("C5",  "Total Asset Turnover",                   "Total Asset Turnover",          "Efficiency",    "benefit"),
    ("C6",  "Cash flow rate",                         "Cash Flow Rate",                "Cash Flow",     "benefit"),
    ("C7",  "Debt ratio %",                           "Debt Ratio",                    "Solvency",      "cost"),
    ("C8",  "Borrowing dependency",                   "Borrowing Dependency",          "Solvency",      "cost"),
    ("C9",  "Total expense/Assets",                   "Total Expense / Assets",        "Efficiency",    "cost"),
    ("C10", "Current Liability to Current Assets",    "Current Liab. / Current Assets","Solvency",      "cost"),
]

CRITERIA_CODES = [c[0] for c in CRITERIA_SPEC]
CRITERIA_RAW_COLS = [c[1] for c in CRITERIA_SPEC]
CRITERIA_SHORT_NAMES = {c[0]: c[2] for c in CRITERIA_SPEC}
CRITERIA_PILLARS = {c[0]: c[3] for c in CRITERIA_SPEC}
CRITERIA_TYPES = [c[4] for c in CRITERIA_SPEC]  # 'benefit' or 'cost'
BENEFIT_IDX = [i for i, t in enumerate(CRITERIA_TYPES) if t == "benefit"]
COST_IDX = [i for i, t in enumerate(CRITERIA_TYPES) if t == "cost"]
