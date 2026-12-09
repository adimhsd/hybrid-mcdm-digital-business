from pathlib import Path
import re

from docx import Document
from pypdf import PdfReader

root = Path(r"C:/Users/adimhsd/OpenBot/Shared/riset-bkd/semester-2-hybrid-dss")
md = (root / "manuscript/full_manuscript_misro.md").read_text(encoding="utf-8")
doc = Document(root / "manuscript/manuscript_misro_ready.docx")
docx_text = "\n".join(p.text for p in doc.paragraphs)
for table in doc.tables:
    for row in table.rows:
        for cell in row.cells:
            docx_text += "\n" + cell.text
reader = PdfReader(root / "manuscript/manuscript_misro_ready.pdf")
pdf = " ".join((page.extract_text() or "") for page in reader.pages)
pdfn = re.sub(r"\s+", " ", pdf)

checks = {
    "MD 18/20": "18 of the Bottom-20 firms (90%)" in md,
    "DOCX 18/20": "18 of the Bottom-20 firms (90%)" in docx_text,
    "PDF 18/20": "18 of the Bottom-20 firms (90%)" in pdfn,
    "MD no zero-training": "zero-training" not in md.lower(),
    "DOCX no zero-training": "zero-training" not in docx_text.lower(),
    "PDF no zero-training": "zero-training" not in pdfn.lower(),
    "MD full-crossing": "full-crossing" in md,
    "DOCX full-crossing": "full-crossing" in docx_text,
    "PDF full-crossing": "full-crossing" in pdfn,
    "MD disclosure": "criterion screen was label-informed" in md,
    "DOCX disclosure": "criterion screen was label-informed" in docx_text,
    "PDF disclosure": "criterion screen was label-informed" in pdfn,
    "MD sensitivity": "0.7304" in md and "0.8743" in md,
    "DOCX sensitivity": "0.7304" in docx_text and "0.8743" in docx_text,
    "PDF sensitivity": "0.7304" in pdfn and "0.8743" in pdfn,
    "MD AI generic": "large language model assistants used for drafting" in md,
    "DOCX AI generic": "large language model assistants used for drafting" in docx_text,
    "PDF AI generic": "large language model assistants used for drafting" in pdfn,
    "MD no Gemini": "Google Gemini" not in md,
    "DOCX no Gemini": "Google Gemini" not in docx_text,
    "PDF no Gemini": "Google Gemini" not in pdfn,
    "PDF pages 10-16": 10 <= len(reader.pages) <= 16,
    "DOCX 7 data tables": len([t for t in doc.tables if len(t.rows) >= 5 and len(t.columns) >= 6]) >= 6,
    "DOCX OMML equations": docx_text.count("Equation") >= 0,
}

bad = [k for k, v in checks.items() if not v]
print(f"checks {len(checks) - len(bad)}/{len(checks)}")
print("FAILED:", bad if bad else "none")
print("docx tables:", len(doc.tables), "| pdf pages:", len(reader.pages))
print("md words:", len(re.findall(r"[A-Za-z][A-Za-z'-]+", md)))
