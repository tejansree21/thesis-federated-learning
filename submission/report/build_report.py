# -*- coding: utf-8 -*-
"""Build the NCI-template research report from content.py.  Usage: python build_report.py [out.docx]"""
import copy, re, sys, os
import docx
from docx.shared import Pt, Cm, Twips, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
sys.path.insert(0, os.path.dirname(__file__))
import content as C

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = os.path.join(HERE, "..", "nci_templates",
    "Research_Report_Template__MSc Research Project Report Template_MSWord_New_June26.docx")
THESIS = r"D:\from desktop\thesis-federated-learning\writing\Thesis_Draft_ExplainableFL_v2.docx"
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "Research_Report_24318116.docx")

STUDENT, SID, PROG, SUP, DATE = "Tejan Sree Chowdary Challa", "24318116", "Masters in Artificial Intelligence", "Anderson Simiscuka", "10 December 2026"

# ------------------------------------------------------------------ numbering / cross-references
nums, c1, c2, nf, nt = {}, 0, 0, 0, 0
for it in C.BODY:
    k = it[0]
    if k == "h1": c1 += 1; c2 = 0; nums[("S", it[1])] = str(c1)
    elif k == "h2": c2 += 1; nums[("S", it[1])] = "%d.%d" % (c1, c2)
    elif k == "fig": nf += 1; nums[("F", it[1])] = "Figure %d" % nf
    elif k == "tab": nt += 1; nums[("T", it[1])] = "Table %d" % nt
# file-level overlap numbers come from data/client_overlap_check.json (written by data/check_client_overlap.py)
import json as _jo
_ov = _jo.load(open("D:/from desktop/thesis-federated-learning/data/client_overlap_check.json"))["pairs"]
_nm = _ov["kaggle_nickparvar vs kaggle_sartaj_br35h"]
assert _nm["n_a"] == 5600
OVV = {"nm_sb_exact": "{:,}".format(_nm["a_with_exact_duplicate_in_b"]), "nm_sb_pct": "%.0f" % (100.0 * _nm["a_with_exact_duplicate_in_b"] / _nm["n_a"]),
       "ev_m": _ov["eval_meningioma vs kaggle_sartaj_br35h"]["a_with_exact_duplicate_in_b"], "ev_p": _ov["eval_pituitary vs kaggle_sartaj_br35h"]["a_with_exact_duplicate_in_b"]}
OVV["ev_exact"] = OVV["ev_m"] + OVV["ev_p"]
assert _ov["eval_meningioma vs kaggle_nickparvar"]["a_with_exact_duplicate_in_b"] == 0 and _ov["cheng_figshare vs kaggle_nickparvar"]["a_with_exact_duplicate_in_b"] == 0 and _ov["cheng_figshare vs kaggle_sartaj_br35h"]["a_with_exact_duplicate_in_b"] == 0
def resolve(t):
    def f(m):
        key = (m.group(1), m.group(2))
        assert key in nums, "unresolved ref %s" % (key,)
        return nums[key]
    t = re.sub(r"\{([SFT]):(\w+)\}", f, t)
    return re.sub(r"\{OV:(\w+)\}", lambda m: str(OVV[m.group(1)]), t)

# ------------------------------------------------------------------ checks against the thesis numbers
def thesis_text():
    d = docx.Document(THESIS); parts = [p.text for p in d.paragraphs]
    for t in d.tables:
        for r in t.rows: parts += [c.text for c in r.cells]
    return "\n".join(parts)
TT = thesis_text()
MUST = ["93.45", "93.35", "92.96", "89.27", "25.08", "0.0577", "0.0024", "85.31%", "28.03%", "41.83%", "34.40%", "0.561", "2.205", "5.917",
        "0.9980 ± 0.0008", "0.9959 ± 0.0046", "0.9943 ± 0.0034", "0.9942 ± 0.0022", "0.9975 ± 0.0008", "0.999983", "29,099", "89.3%", "88.7%", "81.0%",
        "256 of the 300", "44 BraTS-Africa", "23.3%", "66.7%", "84.0%", "14.3%", "0.53", "0.42", "0.64", "0.47", "0.58", "0.36", "6.405", "0.8102", "0.642", "0.685",
        "22.0%", "41.7%", "75.6%", "32.1%", "0.863", "144 checks", "5,600", "5,824", "313", "1.09", "0.90", "0.35", "1.44", "0.14"]
miss = [m for m in MUST if m not in TT.replace("\u2212", "-")]
assert not miss, "numbers not found in thesis: %s" % miss


# ------------------------------------------------------------------ CMS numbers must appear in the CMS analysis files
CMSR = "D:/from desktop/thesis-federated-learning/cms"
cms_txt = "".join(open(CMSR + f, encoding="utf-8").read() for f in ("/results/analysis.md", "/results_budget/analysis_budget.md", "/PREREGISTRATION.md", "/DEVIATIONS.md"))
def _norm(t): return t.replace(chr(0x2212), "-").replace(chr(0xb1), "+-")
CMS_MUST = ["146,427", "2,945", "145,879", "2,906", "0.2690 / 0.2692 / 0.2694", "+0.0390 [+0.0222, +0.0562]", "+0.0098 [-0.0039, +0.0239]", "-0.0338 [-0.0686, -0.0079]",
            "rho = -0.83", "+0.1438", "+0.1499", "-0.0008 [-0.0046, +0.0033]", "0.3003 +- 0.0053", "0.2995 +- 0.0058", "-0.0004 [-0.0029, +0.0024]", "-0.0572 [-0.0705, -0.0432]",
            "+0.0004 [-0.0018, +0.0024]", "+0.0015 [-0.0037, +0.0069]", "-0.0391 [-0.0513, -0.0280]", "-0.0590 [-0.0843, -0.0408]", "+0.0306", "+0.0370", "~2,700", "~120,000"]
bad = [m for m in CMS_MUST if m not in cms_txt]
assert not bad, "CMS numbers not in analysis files: %s" % bad
for t_ in C.BODY:
    if t_[0] == "tab" and t_[1] in ("cms", "budget"):
        for row in t_[4]:
            for cell in row[1:]:
                if cell in ("—", "same"): continue
                assert _norm(cell) in cms_txt, "table cell %r not found in CMS analysis files" % cell

# ------------------------------------------------------------------ statistics quoted in the text must match stats_results.json
import json as _j
ST = _j.load(open(os.path.join(HERE, "stats_results.json")))
def _chk(name, val, expect, tol):
    assert abs(val - expect) <= tol, "%s: file %.6g vs text %.6g" % (name, val, expect)
_chk("anova F", ST["anova_tied4"]["F"], 0.26, 0.005); _chk("anova p", ST["anova_tied4"]["p"], 0.85, 0.005)
_chk("tied min p", ST["tied_min_p"], 0.19, 0.005)
cv = ST["confound_vs"]; _chk("raw min", min(v["p_raw"] for v in cv.values()), 0.018, 0.0005); _chk("raw max", max(v["p_raw"] for v in cv.values()), 0.046, 0.0005)
_chk("holm", cv["FedAvg"]["p_holm"], 0.074, 0.0005); _chk("pooled p", ST["confound_vs_pooled4"]["p"], 0.035, 0.0005)
_chk("pooled diff", ST["confound_vs_pooled4"]["diff_points"], 4.0, 0.05); _chk("MW p", ST["mannwhitney_exact_confound_vs_pooled4"]["p"], 0.0044, 0.00005)
r2 = ST["rq2"]; _chk("wilcoxon", r2["wilcoxon_p"], 1.2e-5, 0.05e-5); _chk("sign", r2["sign_test_p"], 2.6e-6, 0.05e-6)
_chk("ci lo", r2["ci95_bootstrap"][0], 0.030, 0.0005); _chk("ci hi", r2["ci95_bootstrap"][1], 0.085, 0.0005); _chk("mean diff", r2["mean_diff"], 0.055, 0.0005)
assert (r2["n_nonzero_pairs"], r2["fed_gt"], r2["fed_lt"], r2["ties"]) == (32, 29, 3, 19)
_chk("auc F", ST["auc_anova5"]["F"], 1.15, 0.005); _chk("auc p", ST["auc_anova5"]["p"], 0.39, 0.005)

# ------------------------------------------------------------------ document
d = docx.Document(TEMPLATE)
body = d.element.body
sect = body.find(qn("w:sectPr"))

def ptext(p): return "".join(t.text or "" for t in p.iter(qn("w:t")))
def set_text(p, text, keep_first_run=True):
    runs = p.findall(qn("w:r"))
    assert runs, "no runs in %r" % ptext(p)
    runs[0].find(qn("w:t")).text = text
    runs[0].find(qn("w:t")).set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    for r in runs[1:]: p.remove(r)
    for e in list(p):  # drop proofErr leftovers
        if e.tag in (qn("w:proofErr"),): p.remove(e)

paras = [e for e in body if e.tag == qn("w:p")]
# --- capture heading prototypes and cut point
h1_proto = h2_proto = cut = None
for e in paras:
    sty = e.find(qn("w:pPr") + "/" + qn("w:pStyle"))
    sid = sty.get(qn("w:val")) if sty is not None else None
    if sid == "Heading1" and h1_proto is None:
        h1_proto = copy.deepcopy(e); cut = e
    if sid == "Heading2" and h2_proto is None: h2_proto = copy.deepcopy(e)
assert h1_proto is not None and h2_proto is not None
for pr in (h1_proto, h2_proto):  # remove bookmarks / extra runs
    for b in pr.findall(qn("w:bookmarkStart")) + pr.findall(qn("w:bookmarkEnd")): pr.remove(b)
# remove everything from the first Heading1 up to the final sectPr
rm, started = [], False
for e in list(body):
    if e is cut: started = True
    if started and e is not sect: rm.append(e)
for e in rm: body.remove(e)

# --- cover + title block + abstract
txt = {ptext(p): p for p in paras if p not in rm}
cover_title = [p for p in paras if ptext(p).strip() == "Title"]
assert len(cover_title) == 2
set_text(cover_title[0], C.TITLE); set_text(cover_title[1], C.TITLE)
# long title: reduce cover font a little so it wraps in 2-3 lines
for r in cover_title[0].iter(qn("w:sz")): r.set(qn("w:val"), "40")
for p in paras:
    t = ptext(p).strip()
    if t == "Programme Name": set_text(p, PROG)
    elif t == "Forename Surname": set_text(p, STUDENT)
    elif t == "Student ID: XXX" or t == "Student ID": set_text(p, "Student ID: " + SID)
    elif t.startswith("Date: XXX"): set_text(p, "Date: " + DATE)
    elif t.startswith("Supervisor:"):
        for r in p.findall(qn("w:r")):
            tt = r.find(qn("w:t"))
            if tt is not None and "XXX" in (tt.text or ""): tt.text = tt.text.replace("XXX", SUP)
    elif t.startswith("Abstract goes here"): set_text(p, C.ABSTRACT)
assert not [p for p in body.iter(qn("w:p")) if "XXX" in ptext(p)], "XXX placeholder left"
# the abstract paragraph is the last kept paragraph; abstract font is 11pt in template - keep

FONT = "Times New Roman"
def fmt_run(r, size=12, bold=False, italic=False):
    r.font.name = FONT; r.font.size = Pt(size); r.font.bold = bold; r.font.italic = italic
    rpr = r._r.get_or_add_rPr(); rf = rpr.find(qn("w:rFonts"))
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"): rf.set(qn(a), FONT)
    lang = OxmlElement("w:lang"); lang.set(qn("w:val"), "en-GB"); rpr.append(lang)

def para(text, first=False, size=12, align=WD_ALIGN_PARAGRAPH.JUSTIFY, indent=True, keep_next=False, space_after=0):
    p = d.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing = 1.15; pf.alignment = align; pf.space_after = Pt(space_after); pf.space_before = Pt(0)
    pf.right_indent = Twips(6)
    if indent and not first: pf.first_line_indent = Twips(580)
    pf.keep_with_next = keep_next
    r = p.add_run(resolve(text)); fmt_run(r, size)
    return p

def heading(level, text, numbered=True):
    proto = h1_proto if level == 1 else h2_proto
    e = copy.deepcopy(proto)
    if not numbered:
        ppr = e.find(qn('w:pPr')); old = ppr.find(qn('w:numPr'))
        if old is not None: ppr.remove(old)
        npr = OxmlElement('w:numPr'); il = OxmlElement('w:ilvl'); il.set(qn('w:val'), '0'); ni = OxmlElement('w:numId'); ni.set(qn('w:val'), '0'); npr.append(il); npr.append(ni)
        ps = ppr.find(qn('w:pStyle')); ps.addnext(npr)
    _ppr = e.find(qn('w:pPr'))
    if _ppr.find(qn('w:keepNext')) is None: _ppr.find(qn('w:pStyle')).addnext(OxmlElement('w:keepNext'))
    for r in e.findall(qn("w:r")): e.remove(r)
    r = OxmlElement("w:r"); t = OxmlElement("w:t"); t.text = text; r.append(t); e.append(r)
    sect.addprevious(e)

def caption(text, keep_next):
    p = d.add_paragraph(style="Caption")
    p.paragraph_format.keep_with_next = keep_next
    r = p.add_run(resolve(text)); fmt_run(r, 11, bold=True)
    return p

def figure(key, fname, cap, width, base=None):
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True; p.paragraph_format.space_before = Pt(6); p.paragraph_format.space_after = Pt(0)
    p.add_run().add_picture(os.path.join(getattr(C, base) if base else C.FIG, fname), width=Cm(width))
    caption("%s: %s" % (nums[("F", key)], cap), False)

LINKS_MISSING = []
def add_hyperlink(par, url, text, size):
    from docx.opc.constants import RELATIONSHIP_TYPE as RT
    rid = par.part.relate_to(url, RT.HYPERLINK, is_external=True)
    h = OxmlElement("w:hyperlink"); h.set(qn("r:id"), rid)
    r = OxmlElement("w:r"); rpr = OxmlElement("w:rPr")
    rf = OxmlElement("w:rFonts")
    for a in ("w:ascii", "w:hAnsi", "w:cs"): rf.set(qn(a), FONT)
    col = OxmlElement("w:color"); col.set(qn("w:val"), "0563C1")
    u = OxmlElement("w:u"); u.set(qn("w:val"), "single")
    sz = OxmlElement("w:sz"); sz.set(qn("w:val"), str(int(size * 2)))
    for e in (rf, col, sz, u): rpr.append(e)
    r.append(rpr); t = OxmlElement("w:t"); t.text = text; r.append(t); h.append(r); par._p.append(h)

def set_borders(tbl):
    tblPr = tbl._tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for edge in ("top", "bottom"):
        e = OxmlElement("w:" + edge); e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "8"); e.set(qn("w:space"), "0"); e.set(qn("w:color"), "000000"); b.append(e)
    e = OxmlElement("w:insideH"); e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "2"); e.set(qn("w:space"), "0"); e.set(qn("w:color"), "BFBFBF"); b.append(e)
    tblPr.append(b)
    lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); tblPr.append(lay)
    mar = OxmlElement("w:tblCellMar")
    for side, w in (("top", 30), ("left", 70), ("bottom", 30), ("right", 70)):
        e = OxmlElement("w:" + side); e.set(qn("w:w"), str(w)); e.set(qn("w:type"), "dxa"); mar.append(e)
    tblPr.append(mar)
    order = ['tblStyle','tblpPr','tblOverlap','bidiVisual','tblStyleRowBandSize','tblStyleColBandSize','tblW','jc','tblCellSpacing','tblInd','tblBorders','shd','tblLayout','tblCellMar','tblLook']
    kids = list(tblPr); [tblPr.remove(k) for k in kids]
    for k in sorted(kids, key=lambda e: order.index(e.tag.split('}')[1])): tblPr.append(k)

def table(key, cap, header, rows, widths, fs):
    caption("%s: %s" % (nums[("T", key)], cap), True)
    t = d.add_table(rows=1 + len(rows), cols=len(header))
    t.alignment = 1  # centre
    set_borders(t)
    assert abs(sum(widths) - 15.9) < 0.3, (key, sum(widths))
    for ri, row in enumerate([header] + rows):
        tr = t.rows[ri]._tr
        trPr = tr.get_or_add_trPr(); cs = OxmlElement("w:cantSplit"); trPr.append(cs)
        for ci, val in enumerate(row):
            cell = t.cell(ri, ci); cell.width = Cm(widths[ci])
            p = cell.paragraphs[0]; p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.space_after = Pt(0); p.paragraph_format.space_before = Pt(0)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.keep_with_next = ri < len(rows)
            if isinstance(val, tuple) and val[0] == "link":
                url = getattr(C, val[1])
                if url: add_hyperlink(p, url, url, fs)
                else:
                    r = p.add_run("[LINK TO BE ADDED]"); fmt_run(r, fs, bold=True); r.font.color.rgb = RGBColor(0xC0, 0x00, 0x00)
                    LINKS_MISSING.append(val[1])
                continue
            r = p.add_run(resolve(val)); fmt_run(r, fs, bold=(ri == 0))
            if ri == 0:
                tcPr = cell._tc.get_or_add_tcPr(); b = OxmlElement("w:tcBorders"); bt = OxmlElement("w:bottom")
                bt.set(qn("w:val"), "single"); bt.set(qn("w:sz"), "6"); bt.set(qn("w:color"), "000000"); b.append(bt); tcPr.append(b)
    # spacer after table
    sp = d.add_paragraph(); sp.paragraph_format.space_after = Pt(0); sp.paragraph_format.line_spacing = 0.5
    r = sp.add_run(""); fmt_run(r, 6)

def ref_segments(r):
    m = re.search(r"', (?:in )?(.*?)(?:, (?=\d)|\. |\.$)", r)
    if not m:
        m = re.search(r"\(\d{4}\) (.*?)\. (?:arXiv|Brussels)", r)
    if not m: return [(r, False)]
    a, b = m.span(1)
    return [(r[:a], False), (r[a:b], True), (r[b:], False)]

body_words = 0
first_after_heading = False
for it in C.BODY:
    k = it[0]
    if k == "h1": heading(1, it[2]); first_after_heading = True
    elif k == "h2": heading(2, it[2]); first_after_heading = True
    elif k == "p":
        para(it[1], first=first_after_heading); first_after_heading = False
        body_words += len(resolve(it[1]).split())
    elif k == "fig": figure(*it[1:])
    elif k == "tab": table(*it[1:])
    elif k == "ref":
        heading(1, "References", numbered=False)
        for rtxt in C.REFS:
            p = d.add_paragraph(); pf = p.paragraph_format
            pf.line_spacing = 1.0; pf.space_after = Pt(2); pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
            pf.left_indent = Cm(0.9); pf.first_line_indent = Cm(-0.9)
            for seg, it_ in ref_segments(rtxt): fmt_run(p.add_run(seg), 10, italic=it_)

# ------------------------------------------------------------------ citation consistency
alltext = " ".join(resolve(i[1]) for i in C.BODY if i[0] == "p")
unc = []
for r in C.REFS:
    m = re.match(r"([^,(]+?)[,(]", r); sur = m.group(1).strip()
    ym = re.search(r"\((\d{4}|n\.d\.)\)", r); yr = ym.group(1)
    first = sur.split()[-1] if sur.startswith("European") is False else "European Parliament"
    if sur.startswith("Centers"): first, yr = "CMS", r"n\.d\."
    if not re.search(re.escape(first) + r".{0,90}" + yr, alltext): unc.append(r[:60])
cited = set(re.findall(r"([A-Z][A-Za-z\-\u00c0-\u017f]+)(?: et al\.| and [A-Z][A-Za-z\-]+(?: [A-Z][A-Za-z\-]+)?)?,? \((\d{4})\)", alltext))
print("uncited references:", unc)

d.core_properties.title = C.TITLE; d.core_properties.author = STUDENT
d.save(OUT)
print("LINKS MISSING:", sorted(set(LINKS_MISSING)))
print("saved", OUT, "| body words (paragraphs only):", body_words + len(C.ABSTRACT.split()), "| refs:", len(C.REFS), "| figs:", nf, "| tables:", nt)
