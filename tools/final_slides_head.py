"""build_slides.py - FINAL presentation (PowerPoint) generated from results/ and figures/."""
import os, json, pickle
import numpy as np
import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")
M = pd.read_csv(os.path.join(ROOT, "results", "metrics.csv"))
E = json.load(open(os.path.join(ROOT, "results", "energy.json")))
UNC = json.load(open(os.path.join(ROOT, "results", "uncertainty.json")))
SUM = json.load(open(os.path.join(ROOT, "results", "summary.json")))
PRED = pickle.load(open(os.path.join(ROOT, "results", "predictions.pkl"), "rb"))
def cover(sp):
    d = PRED[f"{sp}|Z+T|DKL-GP"]
    return (np.abs(d["y"][:, 0] - d["p"][:, 0]) <= 2 * d["std"][:, 0]).mean() * 100


def r(split, fs, model, t="mean", k="R2"):
    return M[(M.split == split) & (M.features == fs) & (M.model == model)].iloc[0][f"{k}_{t}"]


FOREST = RGBColor(0x1F, 0x3B, 0x2C); MOSS = RGBColor(0x6E, 0x9B, 0x3A); LEAF = RGBColor(0xE6, 0xF0, 0xDA)
SOIL = RGBColor(0x8B, 0x5E, 0x3C); INK = RGBColor(0x22, 0x2B, 0x26); GREY = RGBColor(0x5F, 0x6B, 0x64)
WHITE = RGBColor(0xFF, 0xFF, 0xFF); PALE = RGBColor(0xF4, 0xF7, 0xF1)
HEAD, BODY = "Cambria", "Calibri"

prs = Presentation(); prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
SW, SH = 13.333, 7.5
n_slide = [0]


def bg(s, col):
    f = s.background.fill; f.solid(); f.fore_color.rgb = col


def text(s, x, y, w, h, t, size=16, col=INK, bold=False, font=BODY, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, italic=False):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame
    tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05); tf.margin_top = tf.margin_bottom = Inches(0.03)
    lines = t if isinstance(t, list) else [t]
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        runs = ln if isinstance(ln, list) else [(ln, bold)]
        for rt, rb in runs:
            rn = p.add_run(); rn.text = rt
            rn.font.size = Pt(size); rn.font.color.rgb = col; rn.font.bold = rb
            rn.font.name = font; rn.font.italic = italic
        p.space_after = Pt(6)
    return tb


def bullets(s, x, y, w, h, items, size=16, col=INK):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame
    tf.word_wrap = True
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        lead, rest = it if isinstance(it, tuple) else ("", it)
        rn = p.add_run(); rn.text = "▸  " ; rn.font.color.rgb = MOSS; rn.font.size = Pt(size); rn.font.bold = True
        if lead:
            a = p.add_run(); a.text = lead; a.font.bold = True; a.font.size = Pt(size); a.font.color.rgb = col; a.font.name = BODY
        b = p.add_run(); b.text = rest; b.font.size = Pt(size); b.font.color.rgb = col; b.font.name = BODY
        p.space_after = Pt(10)
    return tb


def rect(s, x, y, w, h, fill, shape=MSO_SHAPE.ROUNDED_RECTANGLE, line=None):
    sh = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = fill
    if line: sh.line.color.rgb = line; sh.line.width = Pt(1)
    else: sh.line.fill.background()
    sh.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE: sh.adjustments[0] = 0.08
    return sh


def circle_num(s, x, y, d, label, fill=MOSS, size=16):
    c = rect(s, x, y, d, d, fill, MSO_SHAPE.OVAL)
    tf = c.text_frame; tf.margin_left = tf.margin_right = 0
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER; rn = p.add_run(); rn.text = label
    rn.font.size = Pt(size); rn.font.bold = True; rn.font.color.rgb = WHITE; rn.font.name = BODY
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE


def pic(s, name, x, y, w=None, h=None):
    path = os.path.join(FIG, name)
    iw, ih = Image.open(path).size
    if w and h:   # fit inside box, keep aspect
        if iw / ih > w / h: h2 = w * ih / iw; y += (h - h2) / 2; h = h2
        else: w2 = h * iw / ih; x += (w - w2) / 2; w = w2
        return s.shapes.add_picture(path, Inches(x), Inches(y), Inches(w), Inches(h))
    return s.shapes.add_picture(path, Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)


def content(title, notes=""):
    s = prs.slides.add_slide(BLANK); bg(s, WHITE); n_slide[0] += 1
    text(s, 0.6, 0.35, 12.1, 0.9, title, 32, FOREST, True, HEAD)
    text(s, 12.2, 7.0, 0.8, 0.35, str(n_slide[0]), 11, GREY, align=PP_ALIGN.RIGHT)
    text(s, 0.6, 7.0, 8, 0.35, "A. Sharipova · Solar Edge-AI Soil NPK · Final", 11, GREY)
    if notes: s.notes_slide.notes_text_frame.text = notes
    return s


def stat(s, x, y, w, big, small, col=FOREST, bigsize=40):
    rect(s, x, y, w, 1.65, PALE)
    text(s, x + 0.15, y + 0.12, w - 0.3, 0.85, big, bigsize, col, True, HEAD)
    text(s, x + 0.15, y + 0.98, w - 0.3, 0.6, small, 13, GREY)

