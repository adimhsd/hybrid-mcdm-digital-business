from pathlib import Path

from docx import Document

ROOT = Path(r"C:\Users\adimhsd\OpenBot\Shared\riset-bkd\semester-2-hybrid-dss")
DOCX = ROOT / "manuscript" / "manuscript_misro_ready.docx"
MD = ROOT / "manuscript" / "full_manuscript_misro.md"
COVER = ROOT / "manuscript" / "cover_letter_misro.md"


def replace_in_paragraph(par, old, new):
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


doc = Document(DOCX)
abstract_par = doc.tables[0].rows[1].cells[2].paragraphs[0]
assert "4×4 factorial" in abstract_par.text
assert replace_in_paragraph(abstract_par, "4×4 factorial", "4 × 4 full-crossing")

for p in doc.paragraphs:
    if "counterparts (p ≤ 0.040) while matching" in p.text:
        assert replace_in_paragraph(p, "counterparts (p ≤ 0.040) while matching", "counterparts (p ≤ 0.040) and matched")
doc.save(DOCX)
print("docx patched")

t = MD.read_text(encoding="utf-8")
old = "counterparts ($p \\le 0.040$) while matching"
new = "counterparts ($p \\le 0.040$) and matched"
assert t.count(old) == 1, t.count(old)
t = t.replace(old, new)
MD.write_text(t, encoding="utf-8")

c = COVER.read_text(encoding="utf-8")
repls = [
    ("full $4 \\times 4$ factorial mathematical evaluation", "full $4 \\times 4$ crossed mathematical evaluation"),
    ("for zero-training creditworthiness and partner screening", "for label-free-at-scoring creditworthiness and partner screening"),
    ("**Zero-Training External Ground-Truth Parity with Supervised ML:**", "**Label-Free External Ground-Truth Parity with Supervised ML:**"),
    ("zero-training **CRITIC–MABAC**", "label-free **CRITIC–MABAC**"),
]
for old, new in repls:
    assert c.count(old) == 1, (old, c.count(old))
    c = c.replace(old, new)
COVER.write_text(c, encoding="utf-8")
print("md and cover patched")
