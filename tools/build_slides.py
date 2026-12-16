"""build_slides.py - Mid-term presentation (PowerPoint) generated from results/ and figures/."""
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
    text(s, 0.6, 7.0, 8, 0.35, "A. Sharipova · Solar Edge-AI Soil NPK · Mid-Term", 11, GREY)
    if notes: s.notes_slide.notes_text_frame.text = notes
    return s


def stat(s, x, y, w, big, small, col=FOREST, bigsize=40):
    rect(s, x, y, w, 1.65, PALE)
    text(s, x + 0.15, y + 0.12, w - 0.3, 0.85, big, bigsize, col, True, HEAD)
    text(s, x + 0.15, y + 0.98, w - 0.3, 0.6, small, 13, GREY)


# ===================================================================== 1 Title
s = prs.slides.add_slide(BLANK); bg(s, FOREST); n_slide[0] += 1
rect(s, 8.9, 0, 4.433, 7.5, RGBColor(0x2A, 0x4E, 0x3A), MSO_SHAPE.RECTANGLE)
text(s, 0.7, 0.8, 7.9, 0.5, "MID-TERM PROJECT · PRECISION AGRICULTURE & ENVIRONMENTAL SENSING", 13, RGBColor(0xB9, 0xD8, 0x8F), True)
text(s, 0.7, 1.5, 7.9, 3.0, "Solar-Powered Edge-AI Soil Nutrient and Moisture Prediction", 40, WHITE, True, HEAD)
text(s, 0.7, 3.95, 7.9, 0.9, "using Multi-Depth Impedance Spectroscopy", 22, RGBColor(0xDD, 0xE8, 0xD2), False, HEAD, italic=True)
text(s, 0.7, 5.5, 7.9, 1.2, ["Aisuluu Sharipova", "November 2026"], 18, WHITE)
for i, (big, lab) in enumerate([("3", "depths: 10 · 30 · 60 cm"), ("16", "frequencies, 100 Hz–100 kHz"),
                                ("8.7 kB", "INT8 model on ESP32-C3")]):
    text(s, 9.4, 1.3 + i * 1.85, 3.6, 0.8, big, 40, RGBColor(0xB9, 0xD8, 0x8F), True, HEAD)
    text(s, 9.4, 2.1 + i * 1.85, 3.6, 0.5, lab, 14, WHITE)
s.notes_slide.notes_text_frame.text = ("Topic: predicting N, P, K and moisture with a cheap solar sensor node "
    "instead of costly laboratory tests. Mid-term: complete software pipeline, about 80 % of the project.")

# ===================================================================== 2 Problem
s = content("Problem: soil nutrients are measured too rarely",
            "Laboratory tests are accurate but slow and expensive, so farmers test once a season. Cheap EC "
            "sensors exist, but temperature and salts distort the signal.")
bullets(s, 0.6, 1.5, 6.6, 4.5, [
    ("Wet chemistry ", "(Kjeldahl, Olsen, NH₄OAc) is accurate but slow, and is usually done once per season."),
    ("Nitrate moves fast ", "after rain, irrigation or fertilising, so a single snapshot misses these changes."),
    ("Cheap NPK probes ", "only measure bulk EC and give poor N-P-K accuracy in independent tests."),
    ("Confounders: ", "temperature (+2 %/°C), background salts and moisture shift the same signal.")], 17)
stat(s, 7.6, 1.5, 2.55, "$15–40", "per lab sample", bigsize=32)
stat(s, 10.35, 1.5, 2.4, "3–10 d", "to get a result", bigsize=32)
stat(s, 7.6, 3.4, 2.55, "+2 %/°C", "EC drift with temperature", SOIL, bigsize=32)
stat(s, 10.35, 3.4, 2.4, "1×/season", "typical test frequency", SOIL, bigsize=28)
rect(s, 7.6, 5.35, 5.15, 1.3, LEAF)
text(s, 7.8, 5.45, 4.8, 1.1, [[("Goal: ", True), ("predict N, P, K and moisture continuously, on-site, "
                                                  "without wet chemistry.", False)]], 16, FOREST)

# ===================================================================== 3 Objectives & RQ
s = content("Objectives and research question",
            "Six objectives. The research question focuses on compensation: can the model separate the "
            "nutrient signal from temperature and salinity?")
objs = ["Design a multi-depth impedance probe and an ESP32-C3 solar node",
        "Build a calibration dataset linking spectra to N, P, K and moisture",
        "Train a Deep Kernel GP with uncertainty",
        "Compress it to an INT8 MLP for MicroPython",
        "Evaluate R², MAE and energy (mJ per cycle)",
        "Test compensation under temperature and salinity shift"]
for i, o in enumerate(objs):
    col, row = i % 2, i // 2
    x, y = 0.6 + col * 4.1, 1.55 + row * 1.25
    circle_num(s, x, y + 0.1, 0.6, f"O{i+1}", MOSS if i < 4 else SOIL, 14)
    text(s, x + 0.75, y, 3.25, 1.05, o, 15, INK, anchor=MSO_ANCHOR.MIDDLE)
rect(s, 8.95, 1.55, 3.8, 3.6, FOREST)
text(s, 9.2, 1.7, 3.35, 0.5, "RESEARCH QUESTION", 13, RGBColor(0xB9, 0xD8, 0x8F), True)
text(s, 9.2, 2.2, 3.35, 2.9, "Can deep kernel regression compensate for soil temperature and salinity "
     "variations in impedance spectrum analysis?", 19, WHITE, False, HEAD, italic=True)
rect(s, 0.6, 5.5, 12.15, 1.15, PALE)
text(s, 0.85, 5.6, 11.7, 1.0, [[("Scope (mid-term): ", True), ("complete software simulation in Python: dataset, models, "
     "quantisation, firmware logic and energy model. Hardware and field calibration come in the final stage.", False)]], 15)

# ===================================================================== 4 System model
s = content("System model: solar edge-AI soil node",
            "Probe with 3 electrode pairs and temperature sensors; the AD5940 measures impedance; the "
            "ESP32-C3 runs the INT8 network; ESP-NOW sends 32 bytes to a gateway that runs the full DKL-GP.")
pic(s, "fig11_architecture.png", 0.6, 1.35, 12.15, 3.95)
for i, (h, t) in enumerate([("Sense", "AD5940 sweep 100 Hz–100 kHz, CD4051 depth mux, 3× DS18B20"),
                            ("Infer", "ESP32-C3 RISC-V 160 MHz, MicroPython, INT8 MLP 99-64-32-4"),
                            ("Power", "0.5 W panel + 18650 cell, deep sleep 8 µA, 15-min cycle")]):
    x = 0.6 + i * 4.1
    rect(s, x, 5.45, 3.95, 1.3, PALE)
    text(s, x + 0.2, 5.5, 3.6, 0.4, h, 17, FOREST, True, HEAD)
    text(s, x + 0.2, 5.92, 3.6, 0.8, t, 13, GREY)

# ===================================================================== 5 Dataset
s = content("Data: real NPK anchor + physics-based impedance",
            "No public dataset pairs impedance spectra with NPK. I used 2 200 real NPK soil records "
            "(Kaggle Crop Recommendation) and simulated the probe spectra with soil physics.")
stat(s, 0.6, 1.5, 2.85, "2 200", "real soil samples (N, P, K, T, humidity, pH)")
stat(s, 3.65, 1.5, 2.85, "4 400", "samples after ×2 field conditions")
stat(s, 0.6, 3.35, 2.85, "96", "spectral features: 3 depths × 16 f × (|Z|, φ)")
stat(s, 3.65, 3.35, 2.85, "0–0.5", "S/m salinity confounder, independent of NPK", SOIL)
rect(s, 0.6, 5.2, 5.9, 1.5, LEAF)
text(s, 0.8, 5.28, 5.5, 1.4, [[("Why semi-synthetic? ", True), ("Open data covers either NPK + optical spectra or "
     "impedance + moisture, never both. Real field calibration comes in the final stage.", False)]], 14, FOREST)
pic(s, "fig2_dataset_hist.png", 6.8, 1.5, 6.0, 1.9)
pic(s, "fig3_correlation.png", 7.9, 3.55, 3.9, 3.3)

# ===================================================================== 6 Physics
s = content("Physical model of the impedance spectrum",
            "Archie gives conductivity from moisture and pore water; temperature correction 1.91 %/°C; "
            "Cole-Cole relaxation plus electrode CPE. Different ions change the shape, not only the magnitude.")
eqs = [("1 · Pore water", "N, P, K ions + background salt; +2 % per °C"),
       ("2 · Archie's law", "wetter soil conducts better (σ ∝ θ^1.8)"),
       ("3 · Cole–Cole", "soil stores charge → phase depends on frequency"),
       ("4 · Sensor", "electrode layer, 1 % noise, 12-bit ADC")]
for i, (h, e) in enumerate(eqs):
    y = 1.5 + i * 1.3
    rect(s, 0.6, y, 4.9, 1.15, PALE)
    text(s, 0.8, y + 0.06, 4.5, 0.4, h, 15, MOSS, True)
    text(s, 0.8, y + 0.47, 4.6, 0.65, e, 14, INK)
pic(s, "fig1_spectra.png", 5.8, 1.45, 7.0, 3.6)
rect(s, 5.8, 5.4, 6.95, 1.25, LEAF)
text(s, 6.0, 5.47, 6.6, 1.15, [[("Key insight: ", True), ("N, temperature and salinity all shift |Z|, but they "
     "change the phase curve differently. A single-frequency probe cannot tell them apart; a spectrum can.", False)]], 14, FOREST)

# ===================================================================== 7 Methodology
s = content("Methodology: Deep Kernel GP + quantised MLP",
            "DKL: a neural network learns a representation; the GP kernel works in that space. Trained "
            "together by marginal likelihood. The MLP is the small edge version.")
cards = [("Deep Kernel GP  (gateway)", MOSS,
          ["k(x,x') = k_RBF( g_w(x), g_w(x') )",
           "g_w: MLP 99 → 64 → 32 → 8 (SiLU)",
           "Joint training: exact marginal likelihood",
           "Gives a mean and an uncertainty σ",
           "GPyTorch, Adam lr 0.01"]),
         ("Quantised MLP  (ESP32-C3)", SOIL,
          ["MLP 99 → 64 → 32 → 4 (ReLU), 8 548 params",
           "Post-training INT8, symmetric per-tensor",
           "INT8 × INT8 → INT32 accumulate",
           "8.7 kB weights, pure-MicroPython inference",
           "PyTorch → MicroPython / Edge Impulse"])]
for i, (h, colr, items) in enumerate(cards):
    x = 0.6 + i * 4.25
    rect(s, x, 1.5, 4.05, 0.7, colr)
    text(s, x + 0.2, 1.55, 3.7, 0.6, h, 17, WHITE, True, HEAD, anchor=MSO_ANCHOR.MIDDLE)
    rect(s, x, 2.2, 4.05, 3.3, PALE)
    bullets(s, x + 0.15, 2.35, 3.8, 3.1, items, 14)
rect(s, 9.1, 1.5, 3.65, 4.0, FOREST)
text(s, 9.3, 1.6, 3.3, 0.5, "EXPERIMENTS", 13, RGBColor(0xB9, 0xD8, 0x8F), True)
text(s, 9.3, 2.1, 3.3, 3.3, [[("E1 ", True), ("random group split 80/20", False)],
                            [("E2 ", True), ("train mild → test hot (>30 °C) or saline (>0.12 S/m)", False)],
                            [("Features: ", True), ("EC-1 kHz · Z · Z+T", False)],
                            [("Baselines: ", True), ("Ridge, Random Forest", False)]], 15, WHITE)
rect(s, 0.6, 5.75, 12.15, 0.95, LEAF)
text(s, 0.85, 5.82, 11.7, 0.85, [[("Metrics: ", True), ("R² and MAE for N, P, K, θ  ·  energy per measurement cycle (mJ)  ·  model size", False)]], 15, FOREST, anchor=MSO_ANCHOR.MIDDLE)

# ===================================================================== 8 Implementation
s = content("Implementation: one Google Colab notebook",
            "Everything runs in one Colab notebook top to bottom (Run all, ~10-15 min). The MicroPython inference is checked against NumPy.")
steps = [("1", "Real data", "2 200 NPK samples"), ("2", "Physics", "3-depth spectra"), ("3", "Train", "Ridge · RF · DKL · MLP"),
         ("4", "Results", "R², MAE, RQ"), ("5", "Energy", "mJ per cycle"), ("6", "Export", "INT8 → ESP32-C3")]
for i, (n, h, f) in enumerate(steps):
    x = 0.6 + i * 2.05
    circle_num(s, x + 0.6, 1.45, 0.65, n, MOSS if i < 5 else SOIL)
    text(s, x, 2.2, 1.85, 0.4, h, 16, FOREST, True, align=PP_ALIGN.CENTER)
    text(s, x, 2.6, 1.85, 0.4, f, 11, GREY, align=PP_ALIGN.CENTER)
codebox = rect(s, 0.6, 3.25, 6.9, 3.45, RGBColor(0x1E, 0x24, 0x21))
text(s, 0.8, 3.35, 6.6, 3.3, ["class DKLGP(gpytorch.models.ExactGP):",
     "  def forward(self, x):",
     "    z = self.scale(self.fe(x))   # 99→8 NN",
     "    return MultivariateNormal(",
     "        self.mean(z), self.cov(z))",
     "",
     "mll = ExactMarginalLogLikelihood(lik, model)",
     "loss = -mll(model(x), y); loss.backward()"], 12, RGBColor(0xD8, 0xF0, 0xC0), font="Consolas")
codebox2 = rect(s, 7.75, 3.25, 5.0, 3.45, RGBColor(0x1E, 0x24, 0x21))
text(s, 7.95, 3.35, 4.7, 3.3, ["# ESP32-C3, MicroPython",
     "wake()",
     "for d in (10, 30, 60):",
     "    mux(d); AD5940.sweep(16)",
     "T = ds18b20.read()        # x3",
     "N,P,K,θ = int8_mlp(feat)",
     "espnow.send(32 bytes)",
     "deepsleep(15 min)"], 12, RGBColor(0xF5, 0xD9, 0xB8), font="Consolas")

# ===================================================================== 9 Results E1
s = content("Results 1: accuracy on unseen samples",
            "On the random split the full spectrum gives high accuracy. DKL-GP and MLP are on par for N, K and moisture; "
            "DKL used only 1000 training samples. P is hardest because phosphate barely changes conductivity.")
pic(s, "fig4_model_comparison.png", 0.5, 1.35, 8.6, 2.75)
pic(s, "fig6_pred_vs_true_dkl.png", 0.5, 4.2, 8.6, 2.6)
x0 = 9.4
for i, (t, lab) in enumerate([("N", "Nitrogen"), ("K", "Potassium"), ("moisture", "Moisture θ"), ("P", "Phosphorus")]):
    y = 1.4 + i * 1.38
    rect(s, x0, y, 3.35, 1.25, PALE)
    text(s, x0 + 0.15, y + 0.05, 1.9, 0.7, f"{r('random','Z+T','DKL-GP',t):.2f}", 34,
         FOREST if t != "P" else SOIL, True, HEAD)
    text(s, x0 + 0.15, y + 0.75, 3.1, 0.45, f"R², {lab}, DKL-GP", 13, GREY)
    mae = r('random', 'Z+T', 'DKL-GP', t, 'MAE')
    text(s, x0 + 1.95, y + 0.2, 1.35, 0.5, f"MAE {mae:.1f}" if t != "moisture" else f"MAE {mae:.3f}", 12, GREY, align=PP_ALIGN.RIGHT)

# ===================================================================== 10 RQ
s = content("Results 2: answering the research question",
            "Test set is hot or saline soils never seen in training. Single-frequency EC fails completely. "
            "Models that learn features from the full spectrum (DKL-GP, MLP) keep most of their accuracy; "
            "trees extrapolate worse. Phosphorus is the weak point.")
pic(s, "fig5_rq_compensation.png", 0.5, 1.35, 7.0, 3.35)
pic(s, "fig7_error_vs_conditions.png", 0.5, 4.75, 7.0, 2.2)
stat(s, 7.9, 1.4, 2.35, f"{r('shift','EC-1k','DKL-GP'):.2f}", "mean R², 1 kHz EC only", SOIL)
stat(s, 10.4, 1.4, 2.35, f"{r('shift','Z+T','DKL-GP','N'):.2f}", "R² for N, DKL-GP, spectrum + T")
rect(s, 7.9, 3.3, 4.85, 3.4, FOREST)
text(s, 8.1, 3.4, 4.5, 0.45, "PRELIMINARY ANSWER", 13, RGBColor(0xB9, 0xD8, 0x8F), True)
text(s, 8.1, 3.85, 4.5, 2.8, [
    [("Mostly yes (in simulation). ", True), ("Learned features from multi-depth spectra largely remove "
     "temperature and salinity effects for N and moisture.", False)],
    [(f"N: DKL {r('shift','Z+T','DKL-GP','N'):.2f} · MLP {r('shift','Z+T','MLP-FP32','N'):.2f} · Ridge "
      f"{r('shift','Z+T','Ridge','N'):.2f} · RF {r('shift','Z+T','RF','N'):.2f}", False)],
    [("To improve: ", True), ("K with DKL-GP, and P.", False)]], 15, WHITE)

# ===================================================================== 11 Uncertainty + INT8
s = content("Uncertainty and edge quantisation",
            "The DKL-GP uncertainty is well calibrated on new samples and slightly over-confident on hot and saline soils. INT8 keeps accuracy at a quarter of the size.")
pic(s, "fig10_uncertainty.png", 0.5, 1.4, 7.3, 2.6)
pic(s, "fig8_quantization.png", 0.6, 4.1, 5.2, 2.8)
dq = max(abs(r('random', 'Z+T', 'MLP-FP32', t) - r('random', 'Z+T', 'MLP-INT8', t)) for t in ["N", "P", "K", "moisture"])
stat(s, 8.2, 1.4, 2.2, "34→8.7", "kB, FP32 → INT8", bigsize=32)
stat(s, 10.55, 1.4, 2.2, f"<{max(dq, 0.001):.3f}", "max R² loss from INT8", MOSS, bigsize=32)
bullets(s, 6.2, 3.5, 6.55, 3.3, [
    ("Calibrated σ: ", f"±2σ covers {cover('random'):.0f} % of N errors (ideal 95 %); {cover('shift'):.0f} % on hot/saline soils."),
    ("Lab only when needed: ", "a high σ flags a doubtful reading, and only that sample goes to the lab."),
    ("Split design: ", "INT8 MLP on the node for real-time values, DKL-GP at the gateway for calibrated σ.")], 15)

# ===================================================================== 12 Energy
s = content("Energy consumption per measurement cycle",
            "Radio dominates. Edge inference with ESP-NOW cuts energy per cycle by about 85 % compared "
            "with cloud streaming over Wi-Fi. A 0.5 W panel covers the budget many times over.")
pic(s, "fig9_energy.png", 0.5, 1.4, 8.4, 2.7)
for i, (sname, lab, colr) in enumerate([("Cloud", "Cloud: raw data over Wi-Fi", SOIL),
                                       ("Edge", "Edge: INT8 on ESP32-C3 + ESP-NOW", FOREST)]):
    stat(s, 0.6 + i * 4.25, 4.4, 4.1, f"{E[sname]['total_mJ']:.0f} mJ", lab, colr, 34)
rect(s, 9.2, 1.4, 3.55, 5.3, PALE)
text(s, 9.4, 1.5, 3.2, 0.45, "DAILY BUDGET (EDGE)", 13, MOSS, True)
b = E["Edge"]["budget"]
text(s, 9.4, 1.95, 3.2, 4.7, [
    [(f"{b['avg_power_mW']:.2f} mW", True), (" average power", False)],
    [(f"{b['E_day_J']:.0f} J/day", True), (" used", False)],
    [(f"{b['harvest_J']:.0f} J/day", True), (" harvested (0.5 W, 3 PSH)", False)],
    [(f"{b['autonomy_days_no_sun']:.0f} days", True), (" on battery without sun", False)],
    [("Next: ", True), ("measure with an INA219; cut 16 → 6 frequencies", False)]], 15, INK)
text(s, 0.6, 6.2, 8.3, 0.5, "Datasheet-based estimate (ESP32-C3, AD5940, DS18B20); 15-minute cycle.", 12, GREY, italic=True)

# ===================================================================== 13 Real-time application
s = content("Real-time application in the field",
            "How the farmer uses it: each node reports every 15 minutes, the dashboard shows N-P-K maps and "
            "alerts, and the data drives variable-rate fertilisation and irrigation.")
flow = [("Measure", "every 15 min,\n3 depths"), ("Predict on node", "N, P, K, θ\nin ~10 ms"),
        ("Gateway", "DKL-GP σ,\nquality flag"), ("Dashboard", "maps, trends,\nalerts"), ("Action", "variable-rate\nfertiliser / water")]
for i, (h, t) in enumerate(flow):
    x = 0.6 + i * 2.5
    rect(s, x, 1.55, 2.2, 1.9, FOREST if i % 2 == 0 else MOSS)
    text(s, x + 0.1, 1.65, 2.0, 0.5, h, 16, WHITE, True, align=PP_ALIGN.CENTER)
    text(s, x + 0.1, 2.2, 2.0, 1.2, t.split("\n"), 13, WHITE, align=PP_ALIGN.CENTER)
    if i < 4:
        a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 2.22), Inches(2.35), Inches(0.26), Inches(0.3))
        a.fill.solid(); a.fill.fore_color.rgb = SOIL; a.line.fill.background()
uses = [("Nitrate leaching alert", "N drops at 10 cm while it rises at 60 cm after heavy rain, so the farmer can split the fertiliser dose."),
        ("Fertigation control", "Close the loop: dose only when predicted N or K falls below the crop target."),
        ("Irrigation scheduling", "Moisture profile at 3 depths shows root-zone water, not only surface wetness."),
        ("Smart lab sampling", "Only samples with high σ are sent to the lab, which cuts wet-chemistry costs.")]
for i, (h, t) in enumerate(uses):
    col, row = i % 2, i // 2
    x, y = 0.6 + col * 6.15, 3.8 + row * 1.5
    rect(s, x, y, 6.0, 1.35, PALE)
    text(s, x + 0.2, y + 0.08, 5.6, 0.4, h, 16, FOREST, True)
    text(s, x + 0.2, y + 0.5, 5.6, 0.8, t, 13, GREY)

# ===================================================================== 14 Progress
s = content("Mid-term progress (≈ 80 %) and plan to final",
            "Everything in software is done. Remaining: hardware, real calibration data, SVGP, distillation, "
            "measured energy.")
rows = [("Literature review & system model", 100), ("Dataset (real anchor + physics)", 100),
        ("DKL-GP + baselines, RQ experiment", 100), ("INT8 quantisation + MicroPython", 90),
        ("Energy model (analytical)", 80), ("Hardware probe + AD5940 driver", 20),
        ("Field / lab NPK calibration", 0)]
for i, (lab, pct) in enumerate(rows):
    y = 1.5 + i * 0.72
    text(s, 0.6, y, 4.4, 0.5, lab, 14, INK, anchor=MSO_ANCHOR.MIDDLE)
    rect(s, 5.05, y + 0.12, 2.6, 0.3, RGBColor(0xE3, 0xE8, 0xE0), MSO_SHAPE.RECTANGLE)
    if pct: rect(s, 5.05, y + 0.12, 2.6 * pct / 100, 0.3, MOSS if pct == 100 else SOIL, MSO_SHAPE.RECTANGLE)
    text(s, 7.75, y, 0.8, 0.5, f"{pct}%", 13, GREY, anchor=MSO_ANCHOR.MIDDLE)
rect(s, 8.75, 1.5, 4.0, 5.2, FOREST)
text(s, 8.95, 1.6, 3.6, 0.45, "UNTIL FINAL EXAM", 13, RGBColor(0xB9, 0xD8, 0x8F), True)
bullets(s, 8.95, 2.1, 3.65, 4.5, ["Build probe, field test", "Lab NPK for 40–60 samples → fine-tune DKL-GP",
                                  "Sparse variational DKL-GP", "Distil DKL → MLP; Edge Impulse",
                                  "INA219 energy measurement", "Frequency selection 16 → 6"], 14, WHITE)

# ===================================================================== 15 Conclusion
s = prs.slides.add_slide(BLANK); bg(s, FOREST); n_slide[0] += 1
text(s, 0.7, 0.6, 12, 0.9, "Conclusions", 36, WHITE, True, HEAD)
items = [(f"{r('random','Z+T','DKL-GP','N'):.2f} / {r('random','Z+T','DKL-GP','K'):.2f}", "R² for N / K with DKL-GP on multi-depth spectra"),
         (f"{r('shift','Z+T','DKL-GP','N'):.2f}", "R² for N on unseen hot / saline soils (1 kHz EC: " + f"{r('shift','EC-1k','DKL-GP','N'):.2f})"),
         ("8.7 kB", "INT8 edge model with negligible accuracy loss"),
         (f"{E['Edge']['total_mJ']:.0f} mJ", "per cycle at the edge vs " + f"{E['Cloud']['total_mJ']:.0f} mJ for cloud streaming")]
for i, (big, t) in enumerate(items):
    x = 0.7 + (i % 2) * 6.1; y = 1.8 + (i // 2) * 2.0
    text(s, x, y, 5.8, 0.8, big, 36, RGBColor(0xB9, 0xD8, 0x8F), True, HEAD)
    text(s, x, y + 0.85, 5.6, 0.9, t, 15, WHITE)
text(s, 0.7, 6.0, 12, 0.9, [[("Limitation: ", True), ("spectra are simulated; real-field validation is the main goal of the final stage.", False)]], 15,
     RGBColor(0xDD, 0xE8, 0xD2))
s.notes_slide.notes_text_frame.text = "Summary of findings and what remains for the final evaluation."

# ===================================================================== 16 References
s = content("References")
refs = ["Wilson A.G. et al., Deep Kernel Learning, AISTATS 2016",
        "Gardner J. et al., GPyTorch, NeurIPS 2018",
        "Archie G.E., Trans. AIME 146, 1942  ·  Rhoades J.D. et al., SSSAJ 53, 1989",
        "Cole K.S., Cole R.H., J. Chem. Phys. 9, 1941",
        "Topp G.C. et al., Water Resour. Res. 16(3), 1980",
        "Jacob B. et al., Integer-arithmetic-only inference, CVPR 2018",
        "Ingle A., Crop Recommendation Dataset, Kaggle 2020",
        "CGIAR, Evaluation of low-cost NPK soil sensors, CGSpace",
        "NASA FIFE Soil Impedance Data, data.gov  ·  Mendeley Data ny6ks93bnp (soil NPK spectroscopy)",
        "Analog Devices AD5940 and Espressif ESP32-C3 datasheets"]
text(s, 0.6, 1.4, 12.1, 5.4, [f"[{i+1}]  {t}" for i, t in enumerate(refs)], 15, INK)

out = os.path.join(ROOT, "presentation", "MidTerm_Presentation_Sharipova_SoilEdgeAI_v2.pptx")
os.makedirs(os.path.dirname(out), exist_ok=True)
prs.save(out); print("saved", out, n_slide[0], "slides")
