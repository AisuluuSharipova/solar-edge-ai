"""build_report.py - FINAL report (Word) generated from results/ and figures/."""
import os, json, pickle
import numpy as np
import pandas as pd
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")
M = pd.read_csv(os.path.join(ROOT, "results", "metrics.csv"))
E = json.load(open(os.path.join(ROOT, "results", "energy.json")))
UNC = json.load(open(os.path.join(ROOT, "results", "uncertainty.json")))
SUM = json.load(open(os.path.join(ROOT, "results", "summary.json")))
PRED = pickle.load(open(os.path.join(ROOT, "results", "predictions.pkl"), "rb"))
TG = ["N", "P", "K", "moisture"]


def r(split, fs, model, t="mean", k="R2"):
    row = M[(M.split == split) & (M.features == fs) & (M.model == model)].iloc[0]
    return row[f"{k}_{t}"]


doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
for s in ("left_margin", "right_margin"):
    setattr(sec, s, Cm(2.3))
sec.top_margin = sec.bottom_margin = Cm(2.2)

st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(11)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
st.paragraph_format.space_after = Pt(6); st.paragraph_format.line_spacing = 1.15
for lvl, size in [(1, 15), (2, 12.5)]:
    h = doc.styles[f"Heading {lvl}"]
    h.font.name = "Calibri"; h.font.size = Pt(size); h.font.bold = True
    h.font.color.rgb = RGBColor(0x2C, 0x5F, 0x2D)
    h.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    h.paragraph_format.space_before = Pt(14 if lvl == 1 else 10)
    h.paragraph_format.space_after = Pt(6); h.paragraph_format.keep_with_next = True

fig_no = [0]; tab_no = [0]


def P(text, bold_lead=None, italic=False, align=None):
    p = doc.add_paragraph()
    if bold_lead:
        p.add_run(bold_lead).bold = True
    run = p.add_run(text); run.italic = italic
    if align: p.alignment = align
    return p


def B(items):
    for it in items:
        p = doc.add_paragraph(style="List Bullet")
        if isinstance(it, tuple):
            p.add_run(it[0]).bold = True; p.add_run(it[1])
        else:
            p.add_run(it)


def F(name, caption, width=16):
    doc.add_picture(os.path.join(FIG, name), width=Cm(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    fig_no[0] += 1
    c = doc.add_paragraph(); c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    c.add_run(f"Figure {fig_no[0]}. ").bold = True
    c.add_run(caption).italic = True
    c.runs[-1].font.size = Pt(9.5)


def shade(cell, hexcol):
    tcPr = cell._tc.get_or_add_tcPr(); sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), hexcol)
    tcPr.append(sh)


def T(header, rows, caption, widths=None, bold_row=None):
    tab_no[0] += 1
    c = doc.add_paragraph(); c.add_run(f"Table {tab_no[0]}. ").bold = True; c.add_run(caption).italic = True
    c.paragraph_format.keep_with_next = True
    t = doc.add_table(rows=1, cols=len(header)); t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        cell = t.rows[0].cells[i]; cell.text = ""
        run = cell.paragraphs[0].add_run(h); run.bold = True; run.font.size = Pt(9.5)
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF); shade(cell, "2C5F2D")
    for ri, row in enumerate(rows):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            run = cells[i].paragraphs[0].add_run(str(v)); run.font.size = Pt(9.5)
            if bold_row is not None and ri == bold_row: run.bold = True
            if ri % 2: shade(cells[i], "EEF4EA")
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths): row.cells[i].width = Cm(w)
    doc.add_paragraph()


def code(text):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.5)
    run = p.add_run(text); run.font.name = "Consolas"; run.font.size = Pt(8.5)
    pPr = p._p.get_or_add_pPr(); sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), "F2F2F2"); pPr.append(sh)

