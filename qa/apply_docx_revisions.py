import shutil
from pathlib import Path

from docx import Document

ROOT = Path(r"C:\Users\adimhsd\OpenBot\Shared\riset-bkd\semester-2-hybrid-dss")
DOCX = ROOT / "manuscript" / "manuscript_misro_ready.docx"
BACKUP = ROOT / "qa" / "manuscript_misro_ready_pre_revision.docx"

shutil.copy2(DOCX, BACKUP)
doc = Document(DOCX)


def replace_once(par, old, new):
    runs = list(par.runs)
    if not runs:
        return False
    texts = [r.text for r in runs]
    full = "".join(texts)
    idx = full.find(old)
    if idx < 0:
        return False
    end = idx + len(old)
    offs = []
    o = 0
    for tx in texts:
        offs.append(o)
        o += len(tx)
    first = last = None
    for i, (st, tx) in enumerate(zip(offs, texts)):
        en = st + len(tx)
        if en <= idx:
            continue
        if st >= end:
            break
        if first is None:
            first = i
        last = i
    if first is None:
        return False
    prefix = texts[first][: idx - offs[first]]
    suffix = texts[last][end - offs[last] :]
    if first == last:
        runs[first].text = prefix + new + suffix
    else:
        runs[first].text = prefix + new
        for i in range(first + 1, last):
            runs[i].text = ""
        runs[last].text = suffix
    return True


def all_paragraphs(document):
    for p in document.paragraphs:
        yield p
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    yield p
    for section in document.sections:
        for part in (section.header, section.footer, section.first_page_header, section.first_page_footer):
            for p in part.paragraphs:
                yield p


edits = [
    # framing terminology
    ("a zero-training, fully inspectable ranking mechanism", "a label-free-at-scoring, fully inspectable ranking mechanism"),
    ("leaving the factorial interaction between objective weighting geometry", "leaving the crossed behavior between objective weighting geometry"),
    ("a 4 × 4 factorial hybrid multi-criteria optimization framework", "a 4 × 4 full-crossing hybrid multi-criteria optimization framework"),
    ("2. Full 4 × 4 Factorial Benchmarking and Normalization Audit:", "2. Full 4 × 4 Crossed Benchmarking and Normalization Audit:"),
    ("4. Large-Scale Zero-Training Ground-Truth Validation:", "4. Large-Scale Label-Free Ground-Truth Validation:"),
    ("4. Pillar 4 — Zero-Training External Ground-Truth Validation", "4. Pillar 4 — Label-Free External Ground-Truth Validation"),
    # criteria audit + p bound
    ("weighting, normalization, and ranking steps", "weighting, normalization, ranking, and scoring steps"),
    ("(p < 10⁻¹¹ across all ten attributes)", "(p < 10⁻¹⁰ across all ten attributes)"),
    (
        "Confirming the pre-modeling audit, the two replaced candidates (C9 Total Expense/Assets 0.6337 and C10 Current Liability/Current Assets 0.8097) exhibited clean bounded distributions and strong monotonic economic separation.",
        "The two replacement criteria—C9 Total Expense/Assets (0.6337) and C10 Current Liability/Current Assets (0.8097)—also exhibited bounded distributions and monotonic economic separation. A post-hoc sensitivity re-run retaining the two original candidates produced materially weaker MABAC discrimination (ROC-AUC 0.7304–0.8743) than the canonical set (0.9141–0.9219), showing that the label-informed criterion screen materially affects performance and is disclosed here rather than presented as label-blind feature discovery.",
    ),
    # panel count
    ("19 of the Bottom-20 firms (95%)", "18 of the Bottom-20 firms (90%)"),
    # external validation naming
    ("all 16 zero-training hybrid MCDM combinations", "all 16 label-free hybrid MCDM combinations"),
    ("Zero-training CRITIC–MABAC", "Label-free CRITIC–MABAC"),
    ("#1 in zero-training bankruptcy discrimination", "#1 in label-free bankruptcy discrimination"),
    ("comparing all 16 zero-training hybrid MCDM models", "comparing all 16 label-free hybrid MCDM models"),
    ("cumulative bankruptcy capture gain for zero-training Hybrid Geometric MCDM", "cumulative bankruptcy capture gain for label-free Hybrid Geometric MCDM"),
    ("no historical default labels", "no default labels at scoring time"),
    # conclusion
    ("a 4 × 4 factorial objective weighting and compromise", "a 4 × 4 full-crossing objective weighting and compromise"),
    ("zero-training CRITIC–MABAC", "label-free CRITIC–MABAC"),
    (
        " and Hybrid_Geo–MABAC (0.9193) significantly outperformed Entropy and MEREC hybrids",
        " achieved the highest discrimination, while Hybrid_Geo–MABAC (0.9193) significantly outperformed the Entropy and MEREC counterparts",
    ),
    ("Pareto-optimal, zero-training decision framework", "Pareto-optimal, label-free-at-scoring decision framework"),
    # AI declaration
    (
        "Portions of this manuscript were edited and refined with the assistance of generative artificial intelligence tools (Google Gemini via the OpenBot local research assistant environment).",
        "Portions of this manuscript were edited and refined with the assistance of generative artificial intelligence tools deployed through the OpenBot local research-assistant environment (large language model assistants used for drafting, editing, and code review).",
    ),
    # appended method disclosures
    (
        "Table 1 details all ten verified criteria and their empirical distributions.",
        "Table 1 details all ten verified criteria and their empirical distributions. Because this audit also consulted univariate AUC, the criterion screen was label-informed; the canonical set is therefore treated as a pre-specified analytical configuration rather than a label-blind discovery, and its sensitivity to retaining the two original candidates is reported in Section 3.1.",
    ),
    (
        "To isolate normalization sensitivity [6], [25], all four rankers are cross-evaluated under Vector, Min-Max, and Linear Max-Min Ratio normalization at fixed w^(Hyb-Geo).",
        "To isolate normalization sensitivity [6], [25], all four rankers are cross-evaluated under Vector, Min-Max, and Linear Max-Min Ratio normalization at fixed w^(Hyb-Geo). Because Hybrid_Geo is algebraically derived from the three base weight vectors, the 16-cell grid is a full-crossing evaluation benchmark rather than a factorial experiment with four independent factor levels; results are therefore interpreted as comparative architecture performance, not as causal main effects or interaction estimates.",
    ),
    # limitations
    ("Three limitations frame future research transparently.", "Four limitations frame future research transparently."),
    (
        "Third, extending the simplex barycenter analysis to non-stationary temporal panels and fuzzy/interval financial uncertainty represents a fertile direction for applied decision mathematics.",
        "Third, extending the simplex barycenter analysis to non-stationary temporal panels and fuzzy/interval financial uncertainty represents a fertile direction for applied decision mathematics. Fourth, although the ranking scores themselves are label-free, the criterion audit and the selection of the best-performing hybrid were informed by bankruptcy outcomes; the reported AUCs are therefore post-hoc descriptive estimates rather than pre-registered out-of-sample results, and prospective evaluation on live lending portfolios is required before operational deployment.",
    ),
]

paras = list(all_paragraphs(doc))
unique = []
seen = set()
for p in paras:
    key = id(p._p)
    if key in seen:
        continue
    seen.add(key)
    unique.append(p)
paras = unique
for old, new in edits:
    hits = [p for p in paras if old in "".join(r.text for r in p.runs)]
    if not hits:
        raise SystemExit(f"No paragraph for {old[:70]!r}")
    for p in hits:
        if not replace_once(p, old, new):
            raise SystemExit(f"replace failed: {old[:70]!r}")
    print(f"replaced {len(hits)}x: {old[:60]!r}")

# Table 6 paradigm labels
table6 = doc.tables[21]
n_labels = 0
for row in table6.rows[1:]:
    for p in row.cells[0].paragraphs:
        if "Zero-Training" in p.text:
            if not replace_once(p, "Zero-Training", "Label-Free"):
                raise SystemExit("failed to relabel Table 6")
            n_labels += 1
print("Table 6 relabelled rows:", n_labels)

# Table 1 p-value cells: every displayed bound must be strictly below the actual p
table1 = doc.tables[15]
fix = {
    "C₃": "<10⁻⁵⁴",
    "C₄": "<10⁻⁴⁵",
    "C₅": "<10⁻¹²",
    "C₉": "<10⁻¹⁰",
    "C₁₀": "<10⁻⁵⁴",
}
for row in table1.rows[1:]:
    code = row.cells[0].text.strip()
    if code in fix:
        cell = row.cells[7]
        p = cell.paragraphs[0]
        # Replace the whole cell text while preserving first-run formatting.
        runs = p.runs
        if not runs:
            p.add_run(fix[code])
        else:
            runs[0].text = fix[code]
            for r in runs[1:]:
                r.text = ""
        print("p bound", code, "->", fix[code])

doc.save(DOCX)
print("saved", DOCX)
