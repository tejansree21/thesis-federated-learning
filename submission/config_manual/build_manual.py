# -*- coding: utf-8 -*-
"""Build the NCI Configuration Manual from manual_content.py.
usage: python build_manual.py [out.docx] [--toc 3:1,4:2,...]   (page numbers for the contents list; build_all.py runs two passes)"""
import copy, re, sys, os, json
import docx
from docx.shared import Pt, Cm, Twips, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "report"))
import manual_content as M
import content as C   # report content: link constants and title are shared
TEMPLATE = os.path.join(HERE, "..", "nci_templates", "Config_Manual_Template__MSc Research Project Config Man Template_MSWord_New_June26.docx")
args = [a for a in sys.argv[1:] if not a.startswith("--")]
OUT = args[0] if args else os.path.join(HERE, "Configuration_Manual_24318116.docx")
PAGES = {}
for a in sys.argv[1:]:
    if a.startswith("--toc="):
        for kv in a[6:].split(","):
            k, v = kv.split(":"); PAGES[k] = v
STUDENT, SID, PROG, SUP, DATE = "Tejan Sree Chowdary Challa", "24318116", "Masters in Artificial Intelligence", "Anderson Simiscuka", "10 December 2026"
FONT = "Times New Roman"; CODEFONT = "Courier New"
LINK_REPO = getattr(M, "LINK_REPO", None) or getattr(C, "LINK_REPO", None)
LINKS = {"LINK_REPO": LINK_REPO, "LINK_REPLAY": C.LINK_REPLAY, "LINK_CMS": C.LINK_CMS}

# ------------------------------------------------------------------ overlap numbers come straight from the JSON written by data/check_client_overlap.py
OV = json.load(open(os.path.join(M.R, "data", "client_overlap_check.json")))["pairs"]
def ov(k): return OV[k]
nm_sb = ov("kaggle_nickparvar vs kaggle_sartaj_br35h")
assert nm_sb["n_a"] == 5600 and nm_sb["a_with_exact_duplicate_in_b"] > 0
OVERLAP_ROWS = [
    ["Nickparvar client (5,600) against Sartaj+Br35H client", nm_sb["a_with_exact_duplicate_in_b"], nm_sb["a_with_near_duplicate_in_b"]],
    ["Cheng client (3,064) against Nickparvar client", ov("cheng_figshare vs kaggle_nickparvar")["a_with_exact_duplicate_in_b"], ov("cheng_figshare vs kaggle_nickparvar")["a_with_near_duplicate_in_b"]],
    ["Cheng client (3,064) against Sartaj+Br35H client", ov("cheng_figshare vs kaggle_sartaj_br35h")["a_with_exact_duplicate_in_b"], ov("cheng_figshare vs kaggle_sartaj_br35h")["a_with_near_duplicate_in_b"]],
]
for cls, n in (("meningioma", 75), ("pituitary", 45)):
    for cl, lab in (("kaggle_nickparvar", "Nickparvar"), ("kaggle_sartaj_br35h", "Sartaj+Br35H"), ("cheng_figshare", "Cheng")):
        r = ov("eval_%s vs %s" % (cls, cl)); assert r["n_a"] == n
        OVERLAP_ROWS.append(["Evaluation %s images (%d) against %s client" % (cls, n, lab), r["a_with_exact_duplicate_in_b"], r["a_with_near_duplicate_in_b"]])
OVERLAP_ROWS = [[a, "{:,}".format(b), "{:,}".format(c)] for a, b, c in OVERLAP_ROWS]
ex_m = ov("eval_meningioma vs kaggle_sartaj_br35h")["a_with_exact_duplicate_in_b"]; ex_p = ov("eval_pituitary vs kaggle_sartaj_br35h")["a_with_exact_duplicate_in_b"]
assert ov("eval_meningioma vs kaggle_nickparvar")["a_with_exact_duplicate_in_b"] == 0 and ov("eval_pituitary vs kaggle_nickparvar")["a_with_exact_duplicate_in_b"] == 0
pct = 100.0 * nm_sb["a_with_exact_duplicate_in_b"] / nm_sb["n_a"]
OVERLAP_TEXT = [
    "{T:overlap} gives three findings. First, %s of the 5,600 Nickparvar images (%.0f%%) are byte-identical to images of the Sartaj+Br35H client, so those two clients are not independent samples and the federation sees some images twice. The near-duplicate count (%s) is higher because the same slices were saved again at other sizes. "
    "Second, no exact duplicates exist between the Cheng client and the other two, but %d and %d Cheng images have a near duplicate in them; these may be re-saved copies of the same figshare slices, and they were not checked by eye. "
    "Third, the 300-scan evaluation set contains 120 two-dimensional images taken from the Nickparvar test folder (75 meningioma, 45 pituitary). %d of them (%d meningioma and %d pituitary) are byte-identical to training images of the Sartaj+Br35H client, and many have near duplicates in the training clients."
    % ("{:,}".format(nm_sb["a_with_exact_duplicate_in_b"]), pct, "{:,}".format(nm_sb["a_with_near_duplicate_in_b"]), ov("cheng_figshare vs kaggle_nickparvar")["a_with_near_duplicate_in_b"],
       ov("cheng_figshare vs kaggle_sartaj_br35h")["a_with_near_duplicate_in_b"], ex_m + ex_p, ex_m, ex_p),
    "The Kaggle images carry no patient identifier, so patient-level separation cannot be verified for them; the statements of patient-level disjointness in the thesis rest on the collections that do carry identifiers (the 3D-derived collections and Cheng). "
    "Two consequences follow. The effective weight of the Kaggle material in every mechanism is larger than the image counts of the partition table suggest, and accuracy on the two-dimensional evaluation images is probably optimistic. "
    "Neither the training runs nor the evaluation were repeated after this check, so none of the reported numbers was changed by it; the check is reported so that a reader can weigh the results accordingly."]

# ------------------------------------------------------------------ numbering
nums, c1, c2, nf, nt = {}, 0, 0, 0, 0
for it in M.BODY:
    k = it[0]
    if k == "h1": c1 += 1; c2 = 0; nums[("S", it[1])] = "Section %d" % c1
    elif k == "h2": c2 += 1; nums[("S", it[1])] = "Section %d.%d" % (c1, c2)
    elif k == "fig": nf += 1; nums[("F", it[1])] = "Figure %d" % nf
    elif k == "tab": nt += 1; nums[("T", it[1])] = "Table %d" % nt
    elif k == "OVERLAP_TABLE": nt += 1; nums[("T", "overlap")] = "Table %d" % nt
def resolve(t):
    def f(m):
        key = (m.group(1), m.group(2)); assert key in nums, "unresolved %s" % (key,); return nums[key]
    return re.sub(r"\{([SFT]):(\w+)\}", f, t)

# ------------------------------------------------------------------ template
d = docx.Document(TEMPLATE)
body = d.element.body
sect = body.find(qn("w:sectPr"))
def ptext(p): return "".join(t.text or "" for t in p.iter(qn("w:t")))
def set_text(p, text):
    runs = p.findall(qn("w:r")); assert runs, ptext(p)
    runs[0].find(qn("w:t")).text = text; runs[0].find(qn("w:t")).set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    for r in runs[1:]: p.remove(r)
    for e in list(p):
        if e.tag == qn("w:proofErr"): p.remove(e)
paras = [e for e in body if e.tag == qn("w:p")]
cut = None
for e in paras:
    sty = e.find(qn("w:pPr") + "/" + qn("w:pStyle"))
    if sty is not None and sty.get(qn("w:val")) == "Heading1": cut = e; break
rm, started = [], False
for e in list(body):
    if e is cut: started = True
    if started and e is not sect: rm.append(e)
for e in rm: body.remove(e)
for p in [p for p in paras if p not in rm]:
    t = ptext(p).strip()
    if t == "Title": set_text(p, C.TITLE)
    elif t == "Programme Name": set_text(p, PROG)
    elif t == "Forename Surname": set_text(p, STUDENT)
    elif t.startswith("Student ID"): set_text(p, "Student ID: " + SID)
    elif t.startswith("Date: XXX"): set_text(p, "Date: " + DATE)
    elif t.startswith("Supervisor:"):
        for r in p.findall(qn("w:r")):
            tt = r.find(qn("w:t"))
            if tt is not None and "XXX" in (tt.text or ""): tt.text = tt.text.replace("XXX", SUP)
for r in body.iter(qn("w:sz")):  # long title on the cover: smaller so it wraps in 2 to 3 lines
    pass
cov = [p for p in paras if p not in rm and ptext(p).strip() == C.TITLE][0]
for r in cov.iter(qn("w:sz")): r.set(qn("w:val"), "40")
assert not [p for p in body.iter(qn("w:p")) if "XXX" in ptext(p)], "placeholder left"
cover_empty = [p for p in paras if p not in rm and ptext(p).strip() == ""]
sup_idx = [i for i, p in enumerate(paras) if ptext(p).startswith("Supervisor:")][0]
removed = 0
for p in reversed(paras[:sup_idx]):
    if ptext(p).strip() == "" and removed < 4: body.remove(p); removed += 1


def fmt_run(r, size=12, bold=False, italic=False, font=FONT):
    r.font.name = font; r.font.size = Pt(size); r.font.bold = bold; r.font.italic = italic
    rpr = r._r.get_or_add_rPr(); rf = rpr.find(qn("w:rFonts"))
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"): rf.set(qn(a), font)
    lang = OxmlElement("w:lang"); lang.set(qn("w:val"), "en-GB"); rpr.append(lang)

def para(text, first=False, size=12):
    p = d.add_paragraph(); pf = p.paragraph_format
    pf.line_spacing = 1.15; pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY; pf.space_after = Pt(4); pf.space_before = Pt(0)
    if not first: pf.first_line_indent = Twips(580)
    fmt_run(p.add_run(resolve(text)), size); return p

def heading(level, text, numbered=True, keep=True):
    p = d.add_paragraph(style="Heading %d" % level)
    r = p.add_run(text); r.font.name = FONT
    if not numbered:
        ppr = p._p.get_or_add_pPr(); npr = OxmlElement("w:numPr"); il = OxmlElement("w:ilvl"); il.set(qn("w:val"), "0"); ni = OxmlElement("w:numId"); ni.set(qn("w:val"), "0"); npr.append(il); npr.append(ni)
        ppr.append(npr)
    p.paragraph_format.keep_with_next = True
    if level == 1: p.paragraph_format.space_before = Pt(14); p.paragraph_format.space_after = Pt(4)
    return p

def caption(text, keep_next):
    p = d.add_paragraph(style="Caption"); p.paragraph_format.keep_with_next = keep_next
    fmt_run(p.add_run(resolve(text)), 11, bold=True); return p

def figure(key, path, cap, width):
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True; p.paragraph_format.space_before = Pt(6); p.paragraph_format.space_after = Pt(0)
    p.add_run().add_picture(path, width=Cm(width)); caption("%s: %s" % (nums[("F", key)], cap), False)

def code(text):
    lines = text.split("\n")
    for i, ln in enumerate(lines):
        p = d.add_paragraph(); pf = p.paragraph_format
        pf.line_spacing = 1.0; pf.space_after = Pt(0); pf.space_before = Pt(0); pf.left_indent = Cm(0.3); pf.right_indent = Cm(0.2); pf.keep_together = True
        pf.keep_with_next = i < len(lines) - 1; pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
        ppr = p._p.get_or_add_pPr(); shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), "F2F2F2"); ppr.append(shd)
        fmt_run(p.add_run(ln if ln else " "), 8.5, font=CODEFONT)
    sp = d.add_paragraph(); sp.paragraph_format.space_after = Pt(0); sp.paragraph_format.line_spacing = 0.6; fmt_run(sp.add_run(""), 6)

LINKS_MISSING = []
def add_hyperlink(par, url, text, size):
    from docx.opc.constants import RELATIONSHIP_TYPE as RT
    rid = par.part.relate_to(url, RT.HYPERLINK, is_external=True)
    h = OxmlElement("w:hyperlink"); h.set(qn("r:id"), rid)
    r = OxmlElement("w:r"); rpr = OxmlElement("w:rPr"); rf = OxmlElement("w:rFonts")
    for a in ("w:ascii", "w:hAnsi", "w:cs"): rf.set(qn(a), FONT)
    col = OxmlElement("w:color"); col.set(qn("w:val"), "0563C1"); u = OxmlElement("w:u"); u.set(qn("w:val"), "single"); sz = OxmlElement("w:sz"); sz.set(qn("w:val"), str(int(size * 2)))
    for e in (rf, col, sz, u): rpr.append(e)
    r.append(rpr); t = OxmlElement("w:t"); t.text = text; r.append(t); h.append(r); par._p.append(h)

def set_borders(tbl):
    tblPr = tbl._tbl.tblPr; b = OxmlElement("w:tblBorders")
    for edge in ("top", "bottom"):
        e = OxmlElement("w:" + edge); e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "8"); e.set(qn("w:space"), "0"); e.set(qn("w:color"), "000000"); b.append(e)
    e = OxmlElement("w:insideH"); e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "2"); e.set(qn("w:space"), "0"); e.set(qn("w:color"), "BFBFBF"); b.append(e)
    tblPr.append(b); lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); tblPr.append(lay)
    mar = OxmlElement("w:tblCellMar")
    for side, w in (("top", 30), ("left", 70), ("bottom", 30), ("right", 70)):
        e = OxmlElement("w:" + side); e.set(qn("w:w"), str(w)); e.set(qn("w:type"), "dxa"); mar.append(e)
    tblPr.append(mar)
    order = ['tblStyle','tblpPr','tblOverlap','bidiVisual','tblStyleRowBandSize','tblStyleColBandSize','tblW','jc','tblCellSpacing','tblInd','tblBorders','shd','tblLayout','tblCellMar','tblLook']
    kids = list(tblPr); [tblPr.remove(k) for k in kids]
    for k in sorted(kids, key=lambda e: order.index(e.tag.split('}')[1])): tblPr.append(k)

def table(key, cap, header, rows, widths, fs):
    caption("%s: %s" % (nums[("T", key)], cap), True)
    t = d.add_table(rows=1 + len(rows), cols=len(header)); t.alignment = 1; set_borders(t)
    assert abs(sum(widths) - 15.9) < 0.3, (key, sum(widths))
    for ci_, w_ in enumerate(widths): t.columns[ci_].width = Cm(w_)
    for ri, row in enumerate([header] + rows):
        tr = t.rows[ri]._tr; trPr = tr.get_or_add_trPr(); trPr.append(OxmlElement("w:cantSplit"))
        for ci, val in enumerate(row):
            cell = t.cell(ri, ci); cell.width = Cm(widths[ci]); p = cell.paragraphs[0]
            p.paragraph_format.line_spacing = 1.0; p.paragraph_format.space_after = Pt(0); p.paragraph_format.space_before = Pt(0); p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.keep_with_next = ri < len(rows)
            if isinstance(val, tuple) and val[0] == "link":
                url = LINKS[val[1]]
                if url: add_hyperlink(p, url, url, fs)
                else:
                    r = p.add_run("[LINK TO BE ADDED]"); fmt_run(r, fs, bold=True); r.font.color.rgb = RGBColor(0xC0, 0, 0); LINKS_MISSING.append(val[1])
                continue
            r = p.add_run(resolve(val)); fmt_run(r, fs, bold=(ri == 0))
            if ri == 0:
                tcPr = cell._tc.get_or_add_tcPr(); b = OxmlElement("w:tcBorders"); bt = OxmlElement("w:bottom")
                bt.set(qn("w:val"), "single"); bt.set(qn("w:sz"), "6"); bt.set(qn("w:color"), "000000"); b.append(bt); tcPr.append(b)
    sp = d.add_paragraph(); sp.paragraph_format.space_after = Pt(0); sp.paragraph_format.line_spacing = 0.5; fmt_run(sp.add_run(""), 6)

# ------------------------------------------------------------------ contents list (a real TOC field whose stored result is filled from the rendered PDF)
heads = []  # (level, number, text, key)
c1 = c2 = 0
for it in M.BODY:
    if it[0] == "h1": c1 += 1; c2 = 0; heads.append((1, str(c1), it[2], it[1]))
    elif it[0] == "h2": c2 += 1; heads.append((2, "%d.%d" % (c1, c2), it[2], it[1]))
heads.append((1, "", "References", "refs"))

def toc_block():
    p = d.add_paragraph(); p.paragraph_format.space_before = Pt(10); p.paragraph_format.space_after = Pt(4)
    fmt_run(p.add_run("Contents"), 14, bold=True); p.paragraph_format.keep_with_next = True
    entries = []
    for i, (lvl, num, text, key) in enumerate(heads):
        p = d.add_paragraph(); pf = p.paragraph_format; pf.space_after = Pt(1); pf.line_spacing = 1.0; pf.left_indent = Cm(0.0 if lvl == 1 else 0.8)
        pf.tab_stops.add_tab_stop(Cm(1.6 if lvl == 1 else 2.6)); pf.tab_stops.add_tab_stop(Cm(15.9), alignment=2, leader=1)
        entries.append(p)
        if i == 0:
            r = p.add_run(); fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), "begin"); r._r.append(fc)
            r = p.add_run(); it_ = OxmlElement("w:instrText"); it_.set(qn("xml:space"), "preserve"); it_.text = ' TOC \\o "1-2" \\h \\z \\u '; r._r.append(it_)
            r = p.add_run(); fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), "separate"); r._r.append(fc)
        label = ("%s\t%s" % (num, text)) if num else text
        fmt_run(p.add_run(label + "\t" + PAGES.get(key, "0")), 11, bold=(lvl == 1))
        if i == len(heads) - 1:
            r = p.add_run(); fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), "end"); r._r.append(fc)
    pb = d.add_paragraph(); pb.add_run().add_break(docx.enum.text.WD_BREAK.PAGE)

toc_block()

# ------------------------------------------------------------------ body
def ref_italics(r):
    m = re.search(r"\(\d{4}\) (.*?)(?: \[Data set\]|, (?=[A-Z]?[a-z]*,? ?\d)|\. (?:Available|DOI|arXiv)|$)", r)
    return m
first_after = False; words = 0; sources_text = []
for it in M.BODY:
    k = it[0]
    if k == "h1": heading(1, it[2]); first_after = True
    elif k == "h2": heading(2, it[2]); first_after = True
    elif k == "p": para(it[1], first=first_after); first_after = False; words += len(resolve(it[1]).split()); sources_text.append(it[1])
    elif k == "code": code(it[1]); first_after = True
    elif k == "fig": figure(*it[1:])
    elif k == "tab": table(*it[1:]); sources_text += [c if isinstance(c, str) else "" for r_ in it[4] for c in r_]
    elif k == "OVERLAP_TABLE":
        table("overlap", "Exact and near-duplicate images between the 2D clients, and between the 2D evaluation images and the clients (data/client_overlap_check.json; near duplicate = difference-hash distance of at most 4).",
              ["Comparison", "Exact duplicates", "Near duplicates"], OVERLAP_ROWS, [10.4, 2.7, 2.8], 9)
    elif k == "OVERLAP_TEXT":
        for i_, t_ in enumerate(OVERLAP_TEXT): para(t_, first=(i_ == 0 and False)); words += len(resolve(t_).split()); sources_text.append(t_)
        first_after = False
    elif k == "ref":
        heading(1, "References", numbered=False)
        for rt in M.REFS:
            p = d.add_paragraph(); pf = p.paragraph_format
            pf.line_spacing = 1.0; pf.space_after = Pt(3); pf.alignment = WD_ALIGN_PARAGRAPH.LEFT; pf.left_indent = Cm(0.9); pf.first_line_indent = Cm(-0.9)
            fmt_run(p.add_run(rt), 10.5)

# ------------------------------------------------------------------ citation consistency: every reference is cited, every author-year citation has an entry
alltext = " ".join(resolve(s) for s in sources_text)
unc = []
for r in M.REFS:
    sur = re.match(r"([^,(]+?)[,(]", r).group(1).strip(); yr = re.search(r"\((\d{4}|n\.d\.)\)", r).group(1)
    first = "CMS" if sur.startswith("Centers") else sur.split()[-1]
    yr = r"n\.d\." if yr == "n.d." else yr
    if not re.search(re.escape(first) + r".{0,40}" + yr, alltext): unc.append(r[:50])
print("uncited references:", unc)
cites = set(re.findall(r"\(([A-Z][A-Za-z]+)(?: and [A-Z][A-Za-z]+| et al\.)?,? (\d{4}|n\.d\.)\)", alltext))
refs_key = {(re.match(r"([^,(]+?)[,(]", r).group(1).strip().split()[-1], re.search(r"\((\d{4}|n\.d\.)\)", r).group(1)) for r in M.REFS}
print("citations without a reference entry:", sorted(c for c in cites if c not in refs_key and not (c[0] == "CMS")))
d.core_properties.title = "Configuration Manual: " + C.TITLE; d.core_properties.author = STUDENT
d.save(OUT)
json.dump({"heads": heads}, open(os.path.join(HERE, "heads.json"), "w"))
print("LINKS MISSING:", sorted(set(LINKS_MISSING)), "| saved", OUT, "| words:", words, "| figs:", nf, "| tables:", nt)
