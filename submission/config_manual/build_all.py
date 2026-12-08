# -*- coding: utf-8 -*-
"""Two-pass build: build, render with LibreOffice, read the page of each heading from the PDF, rebuild with the contents list filled in."""
import subprocess, sys, os, json, re, shutil
import fitz
HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable; SOFFICE = r"C:\Program Files\LibreOffice\program\soffice.exe"
OUT = os.path.join(HERE, "Configuration_Manual_24318116.docx")
def build(toc=None):
    cmd = [PY, os.path.join(HERE, "build_manual.py"), OUT] + (["--toc=" + toc] if toc else [])
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8"); print(r.stdout, r.stderr[-2000:] if r.returncode else "")
    assert r.returncode == 0
def render():
    subprocess.run([SOFFICE, "--headless", "--convert-to", "pdf", "--outdir", HERE, OUT], capture_output=True, timeout=240)
    return os.path.join(HERE, "Configuration_Manual_24318116.pdf")
def pages(pdf):
    doc = fitz.open(pdf); heads = json.load(open(os.path.join(HERE, "heads.json")))["heads"]
    texts = [pg.get_text() for pg in doc]; found = {}
    start = 0
    for lvl, num, text, key in heads:
        pat = re.compile(r"^%s\s+%s\s*$" % (re.escape(num), re.escape(text)) if num else r"^%s\s*$" % re.escape(text), re.M)
        for pi in range(start, len(texts)):
            if pi < 2 and num: continue   # skip cover and contents page
            if pat.search(texts[pi]): found[key] = pi; start = pi; break
        else: print("NOT FOUND", num, text)
    # page labels: the body section restarts numbering at 1 on the first page after the cover
    return {k: str(v) for k, v in found.items()}, len(doc)
build(); pdf = render(); pg, n = pages(pdf); print("pass 1 pages", n, pg)
toc = ",".join("%s:%s" % kv for kv in pg.items()); build(toc); pdf = render(); pg2, n2 = pages(pdf)
print("pass 2 pages", n2, "stable:", pg == pg2)
if pg != pg2:
    toc = ",".join("%s:%s" % kv for kv in pg2.items()); build(toc); pdf = render(); pg3, n3 = pages(pdf); print("pass 3 stable:", pg2 == pg3, n3)
