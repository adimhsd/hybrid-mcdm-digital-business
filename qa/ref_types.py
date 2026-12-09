import json
import re
import time
from pathlib import Path

import requests

ROOT = Path(r"C:\Users\adimhsd\OpenBot\Shared\riset-bkd\semester-2-hybrid-dss")
text = (ROOT / "manuscript" / "full_manuscript_misro.md").read_text(encoding="utf-8")
refs = text.split("## REFERENCES", 1)[1]
dois = re.findall(r"doi:\s*(10\.[^\s]+)", refs, re.I)
out = []
for i, doi in enumerate(dois, 1):
    doi = doi.rstrip(".")
    meta = None
    err = None
    for attempt in range(4):
        try:
            r = requests.get(
                "https://api.crossref.org/works/" + doi,
                timeout=30,
                headers={"User-Agent": "OpenBot-QA/1.0 (mailto:adi.muhamad@uniku.ac.id)"},
            )
            if r.status_code == 429:
                time.sleep(2 * (attempt + 1))
                continue
            if r.status_code != 200:
                err = f"HTTP {r.status_code}"
                break
            m = r.json()["message"]
            meta = {
                "type": m.get("type"),
                "title": (m.get("title") or [""])[0],
                "container": (m.get("container-title") or [""])[0],
                "year": (m.get("issued", {}).get("date-parts") or [[None]])[0][0],
            }
            break
        except Exception as exc:
            err = repr(exc)
            time.sleep(1.5 * (attempt + 1))
    out.append({"n": i, "doi": doi, **(meta or {}), "error": err})
    print(f"[{i}] {meta.get('type') if meta else 'ERR'} | {doi} | {meta.get('title','')[:70] if meta else err}")
    time.sleep(0.5)

(ROOT / "qa" / "ref_types.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
types = {}
for r in out:
    types[r.get("type")] = types.get(r.get("type"), 0) + 1
print(types)
