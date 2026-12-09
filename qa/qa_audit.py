import csv
import hashlib
import io
import json
import math
import re
import sys
import zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from docx import Document
from pypdf import PdfReader

ROOT = Path(r"C:\Users\adimhsd\OpenBot\Shared\riset-bkd\semester-2-hybrid-dss")
MS = ROOT / "manuscript"
MD = MS / "full_manuscript_misro.md"
DOCX = MS / "manuscript_misro_ready.docx"
PDF = MS / "manuscript_misro_ready.pdf"
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"

results = []
def ok(name, condition, detail=""):
    results.append({"check": name, "pass": bool(condition), "detail": detail})

def norm_num(s):
    s = s.replace("\u2212", "-").replace("\u2013", " ").replace("\u2014", " ")
    s = s.replace(",", "")
    return s

def floats(s):
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:e[+-]?\d+)?", norm_num(s), re.I)]

def word_count(s):
    return len(re.findall(r"[A-Za-z0-9]+(?:[.'-][A-Za-z0-9]+)*", s))

def read_csv(name):
    with open(TABLES / name, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def parse_md_tables(text):
    blocks = []
    cur = []
    for line in text.splitlines():
        if line.strip().startswith("|"):
            cur.append(line.rstrip())
        elif cur:
            blocks.append(cur)
            cur = []
    if cur:
        blocks.append(cur)
    out = []
    for b in blocks:
        rows = []
        for line in b:
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if all(re.fullmatch(r":?-+:?", c.replace(" ", "")) for c in cells):
                continue
            rows.append(cells)
        out.append(rows)
    return out

def csv_expected(rows, code_key, code_col=0):
    return {r[code_key]: r for r in rows}

def close(a, b, tol):
    return abs(float(a) - float(b)) <= tol

def compare_series(label, got, want, tol):
    if len(got) != len(want):
        ok(label + " (column count)", False, f"got {len(got)} values, expected {len(want)}")
        return
    bad = [(i, g, w) for i, (g, w) in enumerate(zip(got, want)) if not close(g, w, tol)]
    ok(label, not bad, "" if not bad else f"mismatches={bad[:4]}")

md_text = MD.read_text(encoding="utf-8")
body_md, refs_md = md_text.split("## REFERENCES", 1)
blocks = parse_md_tables(body_md)
ok("Jumlah blok tabel markdown = 7", len(blocks) == 7, f"found={len(blocks)}")

# ---------- text/front matter ----------
title = md_text.splitlines()[0].lstrip("# ").strip()
ok("Judul 0 akronim", not re.search(r"\b[A-Z]{2,}\b", title), title)
ok("Judul 12-22 kata", 12 <= word_count(title) <= 22, f"{word_count(title)} kata: {title}")

abstract = body_md.split("### ABSTRACT", 1)[1].split("---", 1)[0].strip()
aw = word_count(abstract)
ok("Abstract 100-200 kata", 100 <= aw <= 200, f"{aw} kata")
ok("Abstract tanpa sitasi", not re.search(r"\[\d+\]", abstract), "citation found" if re.search(r"\[\d+\]", abstract) else "")
kw = body_md.split("- **Keywords:**", 1)[1].splitlines()[0].strip()
kw_n = len([x for x in kw.split(",") if x.strip()])
ok("Keywords 3-5", 3 <= kw_n <= 5, f"{kw_n}: {kw}")

secs = re.findall(r"^##\s+(.+)$", body_md, re.M)
ok("Bagian utama lengkap", all(any(s.lower() in x.lower() for x in secs) for s in ["INTRODUCTION", "METHOD", "RESULTS AND DISCUSSION", "CONCLUSION", "ACKNOWLEDGEMENTS", "DECLARATION OF AI USE"]), str(secs))
ok("Subbagian DECLARATION OF AI USE ada", "DECLARATION OF AI USE" in body_md.upper(), "")

# citations in body
cites = [int(x) for x in re.findall(r"\[(\d+)\]", body_md)]
ok("Semua referensi 1..29 disitasi", set(cites) == set(range(1, 30)), f"missing={sorted(set(range(1,30))-set(cites))}")
first = []
for c in cites:
    if c not in first:
        first.append(c)
viol = [(i, first[i-1], first[i]) for i in range(1, len(first)) if first[i] < first[i-1]]
ok("Urutan kemunculan sitasi naik", not viol, f"violations={viol[:10]}")

# references
ref_lines = [l.strip() for l in refs_md.splitlines() if re.match(r"^\[\d+\]", l.strip())]
ok("Jumlah referensi 29", len(ref_lines) == 29, f"found={len(ref_lines)}")
ref_nums = [int(re.match(r"\[(\d+)\]", l).group(1)) for l in ref_lines]
ok("Nomor referensi 1..29 urut", ref_nums == list(range(1, 30)), str(ref_nums))
ref_dois = []
for l in ref_lines:
    m = re.search(r"doi:\s*(10\.[^\s]+)", l, re.I)
    ref_dois.append(m.group(1).rstrip(".") if m else None)
ok("Semua referensi punya DOI", all(ref_dois), f"missing={[i+1 for i,d in enumerate(ref_dois) if not d]}")

# Crossref verification
def crossref(doi):
    import time
    for attempt in range(4):
        try:
            r = requests.get("https://api.crossref.org/works/" + doi, timeout=25, headers={"User-Agent": "OpenBot-QA/1.0 (mailto:adi.muhamad@uniku.ac.id)"})
            if r.status_code == 429:
                time.sleep(1.5 * (attempt + 1))
                continue
            if r.status_code != 200:
                return doi, None, f"HTTP {r.status_code}"
            m = r.json()["message"]
            return doi, {
                "title": (m.get("title") or [""])[0],
                "container": (m.get("container-title") or [""])[0],
                "type": m.get("type"),
                "year": (m.get("issued", {}).get("date-parts") or [[None]])[0][0],
                "authors": [(a.get("given", "") + " " + a.get("family", "")).strip() for a in m.get("author", [])],
            }, None
        except Exception as e:
            if attempt == 3:
                return doi, None, repr(e)
            time.sleep(1.0)
    return doi, None, "HTTP 429 after retries"

stop = set("a an the of and in on for with to from using based via through comprehensive study new method analysis approach".split())
def tokens(s):
    s = re.sub(r"<[^>]+>", " ", s.lower())
    return {w for w in re.findall(r"[a-z0-9]+", s) if len(w) > 2 and w not in stop}
def jacc(a, b):
    A, B = tokens(a), tokens(b)
    return len(A & B) / max(1, len(A | B))

cross = {}
for i, d in enumerate(ref_dois):
    doi, meta, err = crossref(d)
    cross[i] = (meta, err)
    import time
    time.sleep(0.35)
ok("Semua DOI merespons Crossref", all(cross[i][0] is not None for i in range(29)), str([(i+1, cross[i][1]) for i in range(29) if cross[i][0] is None]))
titles_md = []
for l in ref_lines:
    m = re.search(r'"([^"]+)"', l)
    titles_md.append(m.group(1) if m else "")
low = []
for i, t in enumerate(titles_md):
    meta = cross[i][0]
    if meta:
        s = jacc(t, meta["title"])
        if s < 0.55:
            low.append((i+1, round(s,2), t, meta["title"]))
ok("Judul referensi cocok denganCrossref (Jaccard>=0.55)", not low, str(low))
journal_n = sum(1 for i in range(29) if cross[i][0] and cross[i][0]["type"] == "journal-article")
ok("Proporsi artikel jurnal >=85%", journal_n / 29 >= 0.85, f"{journal_n}/29={journal_n/29:.1%}")

# ---------- values in markdown tables vs CSV ----------
# Table 1
t1 = read_csv("table1_criteria_descriptives.csv")
by_code = {r["Code"]: r for r in t1}
bad = []
for row in blocks[0][1:]:
    code = re.sub(r"[^A-Za-z0-9]", "", row[0])
    if code not in by_code:
        bad.append((code, "missing code")); continue
    r = by_code[code]
    # medians, p, auc
    got = [floats(x)[0] for x in row[4:8]] + [floats(row[8])[0]]
    want = [float(r["Win_Median"]), float(r["Healthy_Median"]), float(r["Bankrupt_Median"])]
    for g, w in zip(got[:3], want):
        if not close(g, w, 6e-5): bad.append((code, g, w))
    pm = re.search(r"10\^\{?-(\d+)\}?", row[7])
    if pm:
        bound = 10 ** (-int(pm.group(1)))
        if not (float(r["MWU_p_value"]) <= bound * 1.0001):
            bad.append((code, "p", r["MWU_p_value"], bound))
    if not close(got[4], float(r["Single_Criterion_ROC_AUC"]), 6e-5):
        bad.append((code, "auc", got[4], r["Single_Criterion_ROC_AUC"]))
ok("Tabel 1 vs CSV", not bad, str(bad[:8]))

# Table 2
t2 = read_csv("table2_objective_weights.csv")
by_code2 = {r["Code"]: r for r in t2}
bad = []
fields = ["Full_Entropy", "Full_CRITIC", "Full_MEREC", "Full_Hybrid_Geo", "Full_Hybrid_Lin", "Panel50_Hybrid_Geo"]
for row in blocks[1][1:]:
    code = row[0].replace("*", "").strip()
    if not code.startswith("C"): continue
    r = by_code2[code]
    got = [floats(x)[0] for x in row[3:9]]
    for g, f in zip(got, fields):
        if not close(g, float(r[f]), 6e-5): bad.append((code, f, g, r[f]))
ok("Tabel 2 vs CSV", not bad, str(bad[:8]))

# Table 3A
t4a = {r["Pair"]: r for r in read_csv("table4a_rank_agreement_summary.csv")}
bad = []
for row in blocks[2][1:]:
    pair = row[0].replace("**", "").replace("*", "").replace("vs.", "vs").strip()
    key = "ALL 16 HYBRIDS (Mean Off-Diagonal)" if pair.lower().startswith("all 16") else pair
    if key not in t4a:
        bad.append((key, "missing")); continue
    r = t4a[key]
    want = [r["Panel50_Spearman"], r["Panel50_Kendall"], r["Panel50_WS_Sym"], r["Full6819_Spearman"], r["Full6819_Kendall"], r["Full6819_WS_Sym"]]
    compare_series("Tabel 3A " + pair, [floats(x)[0] for x in row[1:7]], [float(x) for x in want], 6e-5)
ok("Tabel 3A mapping", not bad, str(bad))

# Table 3B
t4b = read_csv("table4b_normalization_sensitivity.csv")
bad = []
for row in blocks[3][1:]:
    ranker = row[0].replace("*", "").strip()
    rr = [r for r in t4b if r["Ranker"] == ranker]
    # first tested norm varies by ranker; match values in order to cells
    metric_cells = [floats(row[3]), floats(row[4]), floats(row[5]), floats(row[6])]
    # rr order: canonical first then alternatives; manuscript rows show first two tested norms (excluding canonical)
    alts = [r for r in rr if r["Tested_Norm"] != r["Canonical_Norm"]]
    # Each metric cell holds the two alternatives separated by "/", in CSV order.
    for j, r in enumerate(alts[:2]):
        got = [m[j] for m in metric_cells if len(m) > j]
        want = [r["Panel50_Spearman"], r["Panel50_WS"], r["Panel50_Top10_Overlap_Pct"], r["Full6819_Spearman"]]
        if len(got) != 4:
            bad.append((ranker, j, got)); continue
        for g, w in zip(got, want):
            if not close(g, float(w), 0.051): bad.append((ranker, r["Tested_Norm"], g, w))
ok("Tabel 3B vs CSV", not bad, str(bad[:8]))

# Table 4
t5b = read_csv("table5b_montecarlo_dirichlet.csv")
idx = {(r["Dirichlet_Alpha"], r["Ranker"]): r for r in t5b}
bad = []
for row in blocks[4][1:]:
    alpha = row[0].split()[0]
    ranker = row[1].replace("*", "").strip()
    r = idx.get((alpha, ranker))
    if not r: bad.append((alpha, ranker, "missing")); continue
    got = floats(row[2]) + floats(row[3]) + floats(row[4]) + floats(row[5]) + floats(row[6])
    want = [r["Mean_Spearman"], r["SD_Spearman"], r["P05_Spearman"], r["Mean_WS"], r["SD_WS"], r["P05_WS"], r["Mean_Top10_RAI_Pct"]]
    for g, w in zip(got, want):
        if not close(g, float(w), 0.011): bad.append((alpha, ranker, g, w))
ok("Tabel 4 vs CSV", not bad, str(bad[:8]))

# Table 5
t6 = read_csv("table6_rank_reversal.csv")
def level_code(s):
    m = re.search(r"\d+\.\.\d+|\d+%", s)
    return m.group(0) if m else s
idx6 = {}
for r in t6:
    idx6[(r["Protocol"].split("_")[0], level_code(r["Deletion_Level"]), r["Ranker"])] = r
bad = []
for row in blocks[5][1:]:
    protocol = "Sequential" if row[0].startswith("Sequential") else "Stochastic"
    level = level_code(row[1])
    for j, ranker in enumerate(["MOORA", "MABAC", "MARCOS", "TOPSIS"]):
        r = idx6.get((protocol, level, ranker))
        if not r: bad.append((protocol, level, ranker, "missing")); continue
        got = floats(row[2+j])
        want = [r["Mean_Pairwise_RR_Rate_Pct"], r["Top10_Exact_Order_Preserved_Pct"]]
        for g, w in zip(got, want):
            if not close(g, float(w), 0.011): bad.append((protocol, level, ranker, g, w))
ok("Tabel 5 vs CSV", not bad, str(bad[:8]))

# Table 6 external
t7 = read_csv("table7_external_ground_truth.csv")
idx7 = {(r["Weight_Scheme"], r["Ranker"]): r for r in t7}
bad = []
for row in blocks[6][1:]:
    scheme = row[1].replace("*", "").strip()
    ranker = row[2].replace("*", "").strip()
    if scheme == "Supervised":
        key = ("Supervised", "LogisticRegression" if "Logistic" in ranker else "RandomForest")
    else:
        key = (scheme, ranker)
    r = idx7.get(key)
    if not r: bad.append((scheme, ranker, "missing")); continue
    got = floats(" ".join(row[3:]))
    want = [r["ROC_AUC"], r["ROC_AUC_CI95"].split(",")[0].strip(" []"), r["ROC_AUC_CI95"].split(",")[1].strip(" []"), r["PR_AUC"],
            r["Bottom5_Capture_Pct"], r["Bottom5_Lift"], r["Bottom10_Capture_Pct"], r["Bottom10_Lift"], r["Bottom20_Capture_Pct"], r["Bottom20_Lift"]]
    for g, w in zip(got, want):
        if not close(g, float(w), 0.011): bad.append((scheme, ranker, g, w))
ok("Tabel 6 vs CSV", not bad, str(bad[:8]))

# ---------- DOCX / PDF structural audit ----------
doc = Document(DOCX)
doc_text = "\n".join(p.text for p in doc.paragraphs)
for tbl in doc.tables:
    for row in tbl.rows:
        doc_text += "\n" + " | ".join(c.text for c in row.cells)
xml = zipfile.ZipFile(DOCX).read("word/document.xml").decode("utf-8")
omath = len(re.findall(r"<m:oMath[ >]", xml))
ok("14 persamaan OMML", omath == 14, f"found={omath}")
data_tables = [t for t in doc.tables if len(t.rows) >= 5 and len(t.columns) >= 6]
ok("6-7 tabel data DOCX + tabel layout OMML", 6 <= len(data_tables) <= 7, f"tables={len(doc.tables)}, data_tables={len(data_tables)}")
ok("Tidak ada placeholder template selain article history [TBD]", not re.search(r"Lorem|Author Name|Insert |\[insert", doc_text, re.I), "placeholder found")
ok("Article history [TBD] hanya 3", doc_text.count("[TBD]") == 3, f"count={doc_text.count('[TBD]')}")
raw = [p for p in [r"\$\$", r"\\tag\{", r"\\begin\{", r"\\frac", r"\\text\{", r"\*\*", r"\| :-"] if re.search(p, doc_text)]
ok("Tidak ada sisa LaTeX/Markdown mentah", not raw, str(raw))

# figure hashes
media = [n for n in zipfile.ZipFile(DOCX).namelist() if n.startswith("word/media/")]
fig_hashes = {hashlib.sha256(p.read_bytes()).hexdigest(): p.name for p in FIGURES.glob("*.png")}
matched = []
for n in media:
    h = hashlib.sha256(zipfile.ZipFile(DOCX).read(n)).hexdigest()
    if h in fig_hashes:
        matched.append(fig_hashes[h])
ok("7 figur 300 DPI tertanam byte-identik", len(set(matched)) == 7 and len(fig_hashes) == 7, f"media={len(media)}, matched={sorted(set(matched))}")

reader = PdfReader(PDF)
pdf_pages = len(reader.pages)
ok("PDF 10-16 halaman", 10 <= pdf_pages <= 16, f"{pdf_pages} halaman")
pdf_text = "\n".join((p.extract_text() or "") for p in reader.pages)
ok("PDF memuat judul", title.split(":")[0][:40].lower() in pdf_text.lower(), "")
ok("PDF memuat DECLARATION OF AI USE", "DECLARATION OF AI USE" in pdf_text.upper(), "")

# body font / spacing
style = doc.styles["Normal"]
ok("Style Normal Times New Roman", (style.font.name or "").lower().replace(" ", "") in ("timesnewroman", ""), str(style.font.name))
ok("Style Normal 12 pt", style.font.size is None or abs(style.font.size.pt - 12) < 0.01, str(style.font.size))
ok("Spasi baris 1.15", style.paragraph_format.line_spacing is None or abs(float(style.paragraph_format.line_spacing) - 1.15) < 0.01, str(style.paragraph_format.line_spacing))

# Check table values from md are present in docx table cell text
def canon(s):
    s = norm_num(s).replace("−", "-")
    s = s.replace("*", "").replace("$", "").replace("{", "").replace("}", "").replace("\\", "")
    s = s.replace(" ", "").replace("%", "").replace("x", "").replace("X", "")
    return s.lower()

doc_cells = [canon(c.text) for tbl in doc.tables for row in tbl.rows for c in row.cells]
missing_vals = []
for bi, b in enumerate(blocks):
    for row in b[1:]:
        for ci, cell in enumerate(row):
            if bi == 0 and ci == 7:
                continue  # p-value bounds are checked against CSV above
            for f in floats(cell):
                s = canon(f"{f:g}")
                # allow trailing zeros formatting
                if not any(s in c or canon(f"{f:.5f}") in c for c in doc_cells):
                    missing_vals.append((bi+1, f))
ok("Nilai tabel markdown ada di DOCX", not missing_vals, str(missing_vals[:12]))

# ---------- substantive consistency checks ----------
# top18/bottom20 panel
rows_panel = read_csv("table3_panel50_rankings.csv")
for key in ["Mean_Rank", "MOORA_Rank", "MABAC_Rank", "MARCOS_Rank", "TOPSIS_Rank"]:
    s = sorted(rows_panel, key=lambda r: float(r[key]))
    if key == "Mean_Rank":
        top18_bad = sum(1 for r in s[:18] if r["Bankrupt"] == "1")
        ok("Panel Mean_Rank: Top-18 consensus sehat semua", top18_bad == 0, f"{top18_bad} bangkrut")
    bottom20_bad = sum(1 for r in s[-20:] if r["Bankrupt"] == "1")
    ok(f"Panel {key}: Bottom-20 bangkrut = 18", bottom20_bad == 18, f"{bottom20_bad}/20")

# Claim text vs actual
claim = "19 of the Bottom-20 firms"
ok("Klaim 19/20 bottom-20 konsisten dengan data", claim not in md_text, "teks masih mengklaim 19/20; data 18/20")
ok("Tabel 1 klaim p<1e-11 konsisten", not ("p < 10^{-11}" in md_text), "C9 p=1.40e-11 sehingga klaim p<1e-11 salah")
ok("Istilah 'two replaced candidates' untuk C9/C10", "two replaced candidates" not in md_text, "C9/C10 adalah kriteria pengganti, bukan kandidat yang diganti")
concl = body_md.split("## CONCLUSION", 1)[1].replace("*", "")
concl_claim = ("achieved the highest discrimination" in concl and
               re.search(r"Hybrid_Geo[–-]MABAC.{0,80}significantly outperformed", concl, re.S) is not None)
ok("Conclusion memisahkan klaim diskriminasi CRITIC dari uji signifikansi Hybrid_Geo", concl_claim,
   "CRITIC harus disebut sebagai diskriminasi tertinggi; uji signifikansi hanya untuk Hybrid_Geo-MABAC")

# Revisions added after the independent QA pass
ok("Disclosure label-informed criterion screen ada", "criterion screen was label-informed" in md_text, "")
ok("Sensitivity original criteria dilaporkan", "0.7304–0.8743" in md_text, "")
ok("Klaim factorial dikoreksi menjadi full-crossing", "full-crossing" in md_text and "4×4 factorial" not in abstract, "")
ok("Catatan bahwa grid bukan eksperimen faktorial ada", "rather than a factorial experiment" in md_text, "")
ok("Batas bawah 'zero-training' diganti label-free", "zero-training" not in md_text.lower(), "")
ok("Tabel 6 memakai label Label-Free", "| Label-Free |" in body_md and "| Zero-Training |" not in body_md, "")
ok("AI declaration tidak lagi menyebut vendor tunggal Gemini", "Google Gemini" not in md_text, "")
ok("Limitasi post-hoc selection dilaporkan", "post-hoc descriptive estimates" in md_text, "")

# report
passed = sum(1 for r in results if r["pass"])
print(f"PASS {passed}/{len(results)}")
for r in results:
    if not r["pass"]:
        print("FAIL |", r["check"], "|", r["detail"])
print("\nCROSSREF SUMMARY")
for i in range(29):
    meta, err = cross[i]
    print(f"[{i+1}] {ref_dois[i]} | {meta['type'] if meta else 'ERR'} | {meta['year'] if meta else err} | {jacc(titles_md[i], meta['title']) if meta else 0:.2f} | {meta['title'][:80] if meta else ''}")

(ROOT / "qa" / "qa_audit_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
