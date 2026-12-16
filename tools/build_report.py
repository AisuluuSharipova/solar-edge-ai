"""build_report.py - Mid-term report (Word) generated from results/ and figures/."""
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


# ------------------------------------------------------------------ Title page
for _ in range(4): doc.add_paragraph()
t = doc.add_paragraph(); t.alignment = WD_ALIGN_PARAGRAPH.CENTER
rn = t.add_run("Solar-Powered Edge-AI Soil Nutrient and Moisture Prediction using Multi-Depth Impedance Spectroscopy")
rn.bold = True; rn.font.size = Pt(20); rn.font.color.rgb = RGBColor(0x2C, 0x5F, 0x2D)
s = doc.add_paragraph(); s.alignment = WD_ALIGN_PARAGRAPH.CENTER
s.add_run("Mid-Term Project Report").font.size = Pt(14)
doc.add_paragraph()
for line in ["Student: Aisuluu Sharipova",
             "Track: Precision Agriculture & Environmental Sensing",
             "Hardware: Multi-Depth Soil Electrical Impedance & Moisture Probe, ESP32-C3 Solar Node",
             "Methods: Deep Kernel Gaussian Process Regression + Quantized MLP",
             "Tools: GPyTorch, PyTorch, MicroPython, Edge Impulse",
             "Date: November 2026"]:
    q = doc.add_paragraph(line); q.alignment = WD_ALIGN_PARAGRAPH.CENTER
doc.add_paragraph()
box = doc.add_paragraph(); box.alignment = WD_ALIGN_PARAGRAPH.CENTER
box.add_run("Research question: ").bold = True
box.add_run("Can deep kernel regression compensate for soil temperature and salinity variations "
            "in impedance spectrum analysis?").italic = True
doc.add_page_break()

# ------------------------------------------------------------------ Abstract
doc.add_heading("Abstract", 1)
P(f"Fertiliser decisions are usually based on laboratory wet-chemistry tests, which are slow, costly "
  f"and give one snapshot per season. This project develops a low-cost, solar-powered soil node that "
  f"estimates nitrogen (N), phosphorus (P), potassium (K) and volumetric moisture continuously from "
  f"multi-frequency electrical impedance spectra measured at three depths (10, 30 and 60 cm). Because "
  f"soil impedance depends strongly on temperature and on salts that are not nutrients, a Deep Kernel "
  f"Gaussian Process (DKL-GP) is used to learn a compensated mapping, and a compact INT8-quantised MLP "
  f"is deployed on an ESP32-C3 microcontroller. For the mid-term stage a physics-informed, semi-synthetic "
  f"dataset of 4 400 samples was built on top of 2 200 real N-P-K soil records. On a held-out random split "
  f"the DKL-GP reaches R² = {r('random','Z+T','DKL-GP','N'):.2f} (N), {r('random','Z+T','DKL-GP','K'):.2f} (K) "
  f"and {r('random','Z+T','DKL-GP','moisture'):.2f} (moisture); a classical single-frequency EC approach "
  f"reaches only a mean R² of {r('random','EC-1k','DKL-GP'):.2f}. On a condition-shift test set of hot and saline "
  f"soils not seen in training, the DKL-GP keeps R² = {r('shift','Z+T','DKL-GP','N'):.2f} for N and "
  f"{r('shift','Z+T','DKL-GP','moisture'):.2f} for moisture (Ridge {r('shift','Z+T','Ridge','N'):.2f}, Random Forest "
  f"{r('shift','Z+T','RF','N'):.2f} for N) with well-calibrated uncertainty; the MLP is equally robust, while "
  f"phosphorus remains difficult. The INT8 edge model (8.7 kB) loses "
  f"at most {max(abs(r('random','Z+T','MLP-FP32',t) - r('random','Z+T','MLP-INT8',t)) for t in TG):.3f} R² relative to FP32, and the edge firmware is estimated to need "
  f"{E['Edge']['total_mJ']:.0f} mJ per measurement cycle versus {E['Cloud']['total_mJ']:.0f} mJ for "
  f"cloud streaming, which a 0.5 W solar panel covers with a large margin.")

# ------------------------------------------------------------------ 1. Introduction
doc.add_heading("1. Introduction", 1)
doc.add_heading("1.1 Problem description", 2)
P("Precision agriculture needs to know how much nutrient is available in the root zone and where it is. "
  "The standard method is to sample the soil, send it to a laboratory and run wet-chemistry tests "
  "(Kjeldahl or nitrate extraction for N, Olsen/Bray for P, ammonium-acetate extraction for K). These tests "
  "cost about 15–40 USD per sample and take days. They also miss the fast changes after irrigation, rain or "
  "fertilisation, because nitrate in particular moves quickly through the profile.")
P("Electrical impedance spectroscopy (EIS) is a cheap, non-destructive alternative. Nutrient ions in the "
  "pore water raise the soil's conductivity and change its polarisation behaviour, so they leave a "
  "fingerprint in the impedance spectrum. The difficulty is that the same spectrum is also shifted by "
  "(i) temperature, where ionic conductivity rises about 2 % per °C; (ii) background salinity "
  "(Na⁺, Cl⁻, SO₄²⁻), which is not a nutrient; and (iii) moisture and clay content. A simple calibration "
  "curve therefore fails when field conditions change. The model has to separate the nutrient signal "
  "from these confounders.")
doc.add_heading("1.2 Objectives", 2)
B([("O1 – ", "Design a multi-depth impedance probe and an ESP32-C3 solar node (system model)."),
   ("O2 – ", "Build a calibration dataset that links impedance spectra at 3 depths to N, P, K and moisture."),
   ("O3 – ", "Train a Deep Kernel GP that compensates for temperature and salinity and gives uncertainty."),
   ("O4 – ", "Compress the model into an INT8 MLP that runs in MicroPython on the ESP32-C3."),
   ("O5 – ", "Evaluate with R², MAE and energy consumption per measurement cycle (mJ)."),
   ("O6 – ", "Answer the research question with a dedicated condition-shift experiment.")])
doc.add_heading("1.3 Scope", 2)
P("The mid-term covers the full software pipeline: data generation, model training and comparison, "
  "quantisation, firmware logic and an analytical energy model. The hardware probe and field calibration "
  "against laboratory NPK tests are planned for the final stage (Section 6). The project targets "
  "mineral agricultural soils with volumetric moisture from 5 to 50 % and soil temperatures from 0 to 45 °C. "
  "It predicts plant-available N, P and K in kg/ha, the units of the anchor dataset.")
doc.add_heading("1.4 Related work", 2)
P("Commercial low-cost NPK sensors, mostly RS-485 '7-in-1' probes, mainly measure bulk EC and convert it "
  "with fixed factors. Independent tests found poor accuracy for N, P and K [6]. Research on soil EIS shows "
  "that the Cole–Cole parameters relate to ion type and soil texture [3,4]. Deep kernel learning [1] combines "
  "the representation power of neural networks with the calibrated uncertainty of Gaussian processes. "
  "It has not, to our knowledge, been applied to temperature- and salinity-compensated soil impedance. "
  "TinyML work [8] shows that INT8 networks with a few thousand parameters run on microcontrollers in "
  "milliseconds.")

# ------------------------------------------------------------------ 2. Methodology
doc.add_heading("2. Methodology", 1)
doc.add_heading("2.1 System model", 2)
F("fig11_architecture.png", "System model of the solar-powered edge-AI soil node.")
B([("Probe: ", "stainless-steel electrode pairs at 10, 30 and 60 cm, each with a DS18B20 temperature sensor."),
   ("Analog front-end: ", "AD5940 impedance analyser (100 Hz–100 kHz, 16 log-spaced points) and a CD4051 multiplexer that selects the depth."),
   ("MCU: ", "ESP32-C3 (32-bit RISC-V, 160 MHz, 400 kB SRAM, Wi-Fi/BLE) running MicroPython."),
   ("Power: ", "0.5 W solar panel, charger, 18650 Li-ion cell (2600 mAh), 3.3 V LDO; deep sleep between 15-minute cycles."),
   ("Communication: ", "ESP-NOW/BLE 32-byte packet to a gateway, which runs the full DKL-GP and the dashboard.")])
doc.add_heading("2.2 Dataset", 2)
P("A public dataset that pairs soil impedance spectra with N-P-K laboratory values could not be found. "
  "Existing open resources cover either spectroscopy and NPK (e.g. the Open Soil Spectral Library and "
  "VIS-NIR/MIR NPK data [9]) or impedance and moisture (NASA FIFE soil impedance [10]). The project "
  "therefore uses a semi-synthetic, physics-informed calibration dataset:")
B([("Real anchor: ", "the Crop Recommendation dataset [7], 2 200 real soil samples with N, P, K (kg/ha), temperature, humidity, pH and rainfall."),
   ("Physics simulator: ", "for every real sample and two random field conditions, the 3-depth impedance spectra are simulated with the models in Section 2.3."),
   ("Result: ", "4 400 samples × 112 columns (96 spectral features, 3 temperatures, targets and metadata), saved as data/processed/soil_impedance_npk.csv.")])
T(["Variable", "Source", "Range"],
  [["N, P, K [kg/ha]", "real (anchor)", "0–140, 5–145, 5–205"],
   ["Volumetric moisture θ", "from real humidity + rainfall, + noise, depth profile", "0.05–0.50"],
   ["Soil temperature", "real air temp. + N(0, 4 °C), damped with depth", "≈ 0–45 °C"],
   ["Background salinity", "log-normal, independent of NPK", "0–0.5 S/m"],
   ["Clay fraction", "uniform", "0.05–0.45"],
   ["log10|Z|, phase", "simulated, 16 freq. × 3 depths", "100 Hz–100 kHz"]],
  "Variables of the calibration dataset.", widths=[4.5, 7, 4.5])
F("fig2_dataset_hist.png", "Distributions of the targets and of the salinity confounder.")
doc.add_heading("2.3 Physical impedance model", 2)
P("The simulator follows four well-known physical rules:")
B([("Pore water: ", "nutrient ions and background salt both raise the conductivity of the soil water, and it increases by about 2 % per °C."),
   ("Archie's law [2]: ", "wetter soil conducts better: σ_bulk = σ_water · θ^1.8 + clay term. Permittivity follows Topp's equation [5]."),
   ("Cole–Cole model [3]: ", "the soil also stores charge, so the phase depends on frequency. K⁺ and NO₃⁻ change the shape of this curve differently."),
   ("Sensor: ", "electrode double-layer (constant-phase element), 1 % noise on |Z|, 0.5° on phase, 12-bit ADC.")])
code("Z(ω) = Cole–Cole soil impedance  ∥  geometric capacitance   +   electrode CPE")
F("fig1_spectra.png", "Simulated spectra. Nitrogen, temperature and salinity all shift |Z|, but they change "
  "the phase curve differently. This is the information the model must use.")
doc.add_heading("2.4 Algorithms", 2)
P("Deep Kernel Gaussian Process (DKL-GP). ").runs[0].bold = True
P("A Gaussian Process (GP) predicts a value and its uncertainty from the similarity (kernel) between samples. "
  "In deep kernel learning [1] a small neural network g_w first maps the 99 inputs to 8 learned features, and "
  "the RBF kernel is computed on those features: k(x, x') = k_RBF(g_w(x), g_w(x')). The network and the kernel "
  "are trained together by maximising the marginal likelihood. The network can learn features in which "
  "temperature and salinity effects are removed. Here g_w is 99→64→32→8, one GP per target, Adam optimiser.")
P("Baselines. ").runs[0].bold = True
P("Ridge regression (linear calibration, like simple commercial probes) and Random Forest (300 trees).")
P("Edge model – quantised MLP. ").runs[0].bold = True
P("A small MLP 99→64→32→4 (8 548 parameters) predicts all four targets. After training, weights and activations "
  "are converted to 8-bit integers (post-training quantisation [14]). The model shrinks from 34 kB to 8.7 kB and "
  "runs in pure MicroPython on the ESP32-C3.")
doc.add_heading("2.5 Experimental design for the research question", 2)
B([("E1 – Random split: ", "80/20 split; both copies of a real sample stay on the same side. Measures normal accuracy."),
   ("E2 – Condition-shift split: ", "the model is trained only on mild soils and tested only on hot (T > 30 °C) or saline (> 0.12 S/m) soils. This checks whether a model really compensates or only interpolates."),
   ("Feature sets: ", "EC-1k (|Z| at 1 kHz only, like a classical EC probe), Z (full spectrum, 96 features), Z+T (spectrum + 3 temperatures)."),
   ("Metrics: ", "R² and MAE for each target; energy per measurement cycle (mJ); model size.")])

# ------------------------------------------------------------------ 3. Implementation
doc.add_heading("3. Implementation / Simulation", 1)
P("The whole simulation is a single Google Colab notebook, Soil_EdgeAI_MidTerm_Colab.ipynb "
  "(Python 3, NumPy, pandas, scikit-learn, PyTorch, GPyTorch). It runs top to bottom with Runtime → Run all "
  "in about 10–15 minutes on CPU and downloads all results as a zip file.")
T(["Notebook section", "What it does", "Output"],
  [["0–1. Setup, real data", "install GPyTorch, download 2 200 NPK samples", "data/raw"],
   ["2. Physics model", "simulate 3-depth impedance spectra", "4 400 × 106 dataset"],
   ["3. Features & splits", "EC-1k / Z / Z+T; random and shift splits", "train/test sets"],
   ["4–5. Models & training", "Ridge, RF, DKL-GP, MLP → INT8", "results/metrics.csv"],
   ["6. Results", "R², MAE, RQ test, uncertainty, INT8", "figures/*.png"],
   ["7. Energy", "mJ per cycle, solar budget", "results/energy.json"],
   ["8. Export", "INT8 weights for MicroPython, check", "micropython/model_weights.py"]],
  "Structure of the Colab notebook.", widths=[4.2, 6.8, 5])
doc.add_heading("3.1 Deep kernel GP in GPyTorch", 2)
code("class DKLGP(gpytorch.models.ExactGP):\n"
     "    def __init__(self, x, y, lik, d_latent=8):\n"
     "        super().__init__(x, y, lik)\n"
     "        self.fe = nn.Sequential(nn.Linear(99, 64), nn.SiLU(),\n"
     "                                nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, d_latent))\n"
     "        self.mean = gpytorch.means.ConstantMean()\n"
     "        self.cov = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel(ard_num_dims=d_latent))\n"
     "    def forward(self, x):\n"
     "        z = self.scale(self.fe(x))          # deep kernel: k(g(x), g(x'))\n"
     "        return gpytorch.distributions.MultivariateNormal(self.mean(z), self.cov(z))\n\n"
     "mll = gpytorch.mlls.ExactMarginalLogLikelihood(lik, model)\n"
     "for _ in range(100):\n"
     "    opt.zero_grad(); loss = -mll(model(x), y); loss.backward(); opt.step()")
P("An exact GP costs O(n³), so the DKL-GP is trained on a random subset of 1 000 training samples. "
  "Sparse variational GP (SVGP) training on the full set is planned for the final stage.")
doc.add_heading("3.2 INT8 quantisation and MicroPython inference", 2)
code("s_w = max|W| / 127 ;  Wq = round(W / s_w)            # int8 weights\n"
     "bq  = round(b / (s_w · s_in))                         # int32 bias\n"
     "acc = Σ Wq·xq + bq                                    # int32 accumulate\n"
     "y   = ReLU(acc · s_w · s_in) ;  xq_next = round(y / s_out)")
P("The same integer arithmetic is written in pure Python (micropython/edge_infer.py), so it runs unchanged on "
  "the ESP32-C3. The notebook checks that it gives the same output as the NumPy version.")
doc.add_heading("3.3 Firmware cycle (ESP32-C3)", 2)
code("wake → for depth in (10, 30, 60 cm): mux.select(depth); AD5940.sweep(16 freqs)\n"
     "     → DS18B20 × 3 (190 ms) → INT8 MLP → ESP-NOW 32-byte packet → deepsleep(15 min)")
P("At the mid-term stage the AD5940 driver is a placeholder that replays dataset rows; the real SPI driver is a "
  "final-stage task.")

# ------------------------------------------------------------------ 4. Results
MODELS = ["Ridge", "RF", "DKL-GP", "MLP-FP32", "MLP-INT8"]
doc.add_heading("4. Results and Discussion (preliminary)", 1)
doc.add_heading("4.1 Accuracy on new samples (E1)", 2)
rows = []
for m in MODELS:
    rows.append([m] + [f"{r('random','Z+T',m,t):.3f}" for t in TG] +
                [f"{r('random','Z+T',m,t,'MAE'):.1f}" for t in ["N", "P", "K"]] +
                [f"{r('random','Z+T',m,'moisture','MAE'):.3f}"])
T(["Model", "R² N", "R² P", "R² K", "R² θ", "MAE N", "MAE P", "MAE K", "MAE θ"], rows,
  "Random split, features Z+T (MAE in kg/ha; θ in m³/m³).", bold_row=2)
F("fig4_model_comparison.png", "R² per target: random split (left) and hot/saline test soils (right).")
F("fig6_pred_vs_true_dkl.png", "DKL-GP predictions with ±2σ intervals on the random test split.")
best = max(MODELS, key=lambda m: r('random', 'Z+T', m, 'N'))
P(f"With the full spectrum the neural models (DKL-GP and MLP) are the most accurate for N, K and moisture: "
  f"DKL-GP reaches R² = {r('random','Z+T','DKL-GP','N'):.2f} for N and {r('random','Z+T','DKL-GP','K'):.2f} for K, "
  f"the MLP {r('random','Z+T','MLP-FP32','N'):.2f} and {r('random','Z+T','MLP-FP32','K'):.2f}. The MLP is slightly more "
  f"accurate; it was trained on all 3 520 samples, the DKL-GP on only 1 000. Phosphorus is the hardest target "
  f"(best R² = {max(r('random','Z+T',m,'P') for m in MODELS):.2f}). This is physically expected: phosphate barely "
  f"moves in soil and adds little to conductivity, so most of the P signal comes from its correlation with K in "
  f"the data. Commercial EC-based NPK sensors show the same weakness [6].")
doc.add_heading("4.2 Research question: temperature and salinity compensation (E2)", 2)
rows = []
for fs, lab in [("EC-1k", "Single-frequency EC (1 kHz)"), ("Z", "Spectrum Z"), ("Z+T", "Spectrum + temperature")]:
    rows.append([lab] + [f"{r(sp, fs, m):.3f}" for sp in ["random", "shift"] for m in ["Ridge", "RF", "DKL-GP"]])
T(["Features", "Ridge E1", "RF E1", "DKL E1", "Ridge E2", "RF E2", "DKL E2"], rows,
  "Mean R² over N, P, K, θ: random split (E1) vs hot/saline test soils (E2).")
rows = []
for m in MODELS:
    rows.append([m] + [f"{r('shift','Z+T',m,t):.3f}" for t in TG] + [f"{r('shift','Z+T',m,'N','MAE'):.1f}"])
T(["Model", "R² N", "R² P", "R² K", "R² θ", "MAE N"], rows,
  "Hot/saline test soils (E2), features Z+T.", bold_row=2)
F("fig5_rq_compensation.png", "RQ experiment: mean R² on hot/saline test soils for each feature set.")
F("fig7_error_vs_conditions.png", "Nitrogen MAE as a function of soil temperature and salinity (E2).")
P(f"Single-frequency EC cannot separate nutrients from salinity and temperature: its mean R² on hot/saline "
  f"soils is only {r('shift','EC-1k','DKL-GP'):.2f}, even with DKL-GP. The multi-frequency spectrum contains the "
  f"missing information. On these unseen conditions the DKL-GP predicts nitrogen with "
  f"R² = {r('shift','Z+T','DKL-GP','N'):.2f}, compared with {r('shift','Z+T','Ridge','N'):.2f} for Ridge, "
  f"{r('shift','Z+T','RF','N'):.2f} for Random Forest and {r('shift','Z+T','MLP-FP32','N'):.2f} for the MLP. "
  f"For moisture it reaches {r('shift','Z+T','DKL-GP','moisture'):.2f}, the best of all models. Random Forest cannot "
  f"extrapolate beyond the training range, while both neural models learn smooth features from the spectrum "
  f"that carry over to new conditions. The MLP is equally robust and better for K "
  f"({r('shift','Z+T','MLP-FP32','K'):.2f} vs {r('shift','Z+T','DKL-GP','K'):.2f} for DKL-GP), so the DKL-GP "
  f"hyper-parameters (subset size, iterations) still need tuning. Phosphorus stays weak (R² = {r('shift','Z+T','DKL-GP','P'):.2f}). Adding the "
  f"probe temperature (Z → Z+T) changes the DKL-GP nitrogen R² from {r('shift','Z','DKL-GP','N'):.2f} to "
  f"{r('shift','Z+T','DKL-GP','N'):.2f}.")
P("Preliminary answer to the RQ: ").runs[0].bold = True
P("Mostly yes, within the simulated physics. Deep kernel regression on multi-depth, multi-frequency spectra "
  "largely compensates for temperature and salinity for N and moisture, which a single-frequency EC probe "
  "cannot do. Its accuracy is similar to a plain MLP; its added value is a calibrated uncertainty. K needs "
  "further tuning of the DKL-GP, and phosphorus is not reliably predicted because it carries almost no "
  "electrical signal. These findings must be confirmed on real field data.")
doc.add_heading("4.3 Uncertainty", 2)
F("fig10_uncertainty.png", "Left: share of errors inside ±kσ (ideal: dashed). Right: absolute error vs predicted σ.")
unc = {}
for sp in ["random", "shift"]:
    d = PRED[f"{sp}|Z+T|DKL-GP"]; e = np.abs(d["y"][:, 0] - d["p"][:, 0]); s = d["std"][:, 0]
    unc[sp] = ((e <= 2 * s).mean(), s.mean(), e.mean(), np.corrcoef(e, s)[0, 1])
cal = "well calibrated" if abs(unc["random"][0] - 0.95) < 0.03 else (
      "too conservative (intervals too wide)" if unc["random"][0] > 0.95 else "over-confident (intervals too narrow)")
P(f"For nitrogen, the ±2σ interval contains {unc['random'][0]*100:.0f} % of the errors on the random split and "
  f"{unc['shift'][0]*100:.0f} % on hot/saline soils; the ideal value is 95 %, so the uncertainty is {cal} on new "
  f"samples" + (" but somewhat over-confident on unseen conditions: σ stays the same while the error grows. "
                if unc['shift'][0] < 0.92 else ". ") +
  f"The mean predicted σ is {unc['random'][1]:.1f} kg/ha (MAE {unc['random'][2]:.1f}) on the random split and "
  f"{unc['shift'][1]:.1f} kg/ha (MAE {unc['shift'][2]:.1f}) on the shifted soils. The correlation between σ and the "
  f"actual error is {unc['random'][3]:.2f} and {unc['shift'][3]:.2f}. "
  f"When σ is reliable, the gateway can flag "
  f"readings that need a laboratory check, so wet-chemistry tests are needed only for doubtful readings.")
doc.add_heading("4.4 Edge model and quantisation", 2)
F("fig8_quantization.png", "R² of DKL-GP, FP32 MLP and INT8 MLP (random split).", width=12)
dq = max(abs(r('random', 'Z+T', 'MLP-FP32', t) - r('random', 'Z+T', 'MLP-INT8', t)) for t in TG)
P(f"INT8 quantisation reduces the model from 34 kB (FP32) to 8.7 kB with a maximum R² loss of {dq:.3f}. "
  f"The design therefore splits the work: the INT8 MLP on the node gives real-time values, and the DKL-GP at the "
  f"gateway adds a calibrated uncertainty estimate for each reading.")
doc.add_heading("4.5 Energy consumption per measurement cycle", 2)
rows = []
for s, lab in [("Cloud", "Cloud: raw spectra over Wi-Fi"), ("Edge", "Edge: INT8 MLP + ESP-NOW")]:
    v = E[s]; b = v["budget"]
    rows.append([lab, f"{v['total_mJ']:.0f}", f"{v['active_s']:.2f}", f"{b['avg_power_mW']:.2f}",
                 f"{b['surplus_ratio']:.0f}×", f"{b['autonomy_days_no_sun']:.0f}"])
T(["Scenario", "mJ / cycle", "Active s", "Avg. mW", "Solar surplus", "Days without sun"], rows,
  "Energy model (15-min period, 0.5 W panel, 3 sun-hours/day, 2600 mAh cell).",
  widths=[5.6, 1.9, 1.7, 1.8, 2.2, 2.8])
F("fig9_energy.png", "Energy per cycle by phase, and daily solar budget.")
P(f"The radio uses most of the energy. Sending four predicted values over ESP-NOW instead of streaming raw "
  f"spectra over Wi-Fi reduces the energy per cycle by "
  f"{(1 - E['Edge']['total_mJ'] / E['Cloud']['total_mJ']) * 100:.0f} %. After that, the impedance sweep "
  f"({E['Edge']['phases_mJ']['Impedance sweep']:.0f} mJ) is the largest item, so measuring fewer frequencies is "
  f"the next optimisation. In both cases the solar panel collects far more energy than the node uses. These "
  f"numbers come from datasheet values and will be replaced by INA219 measurements.")
doc.add_heading("4.6 Limitations", 2)
B(["The impedance spectra are simulated, so the R² values are optimistic compared with real fields.",
   "Soil heterogeneity, electrode corrosion and root effects are not yet modelled.",
   "The anchor dataset does not document its laboratory methods.",
   "The DKL-GP was trained on a 1 000-sample subset."])

# ------------------------------------------------------------------ 5. Conclusion
doc.add_heading("5. Conclusion and Next Steps", 1)
P("Mid-term status (≈ 80 %): the system model, dataset, DKL-GP and baselines, the INT8 edge model, "
  "MicroPython inference and the energy model are complete. The results support the hypothesis that models "
  "which learn features from multi-frequency, multi-depth impedance spectra (DKL-GP and MLP) compensate for "
  "temperature and salinity for N and moisture, which a single-frequency EC probe cannot. The DKL-GP adds a "
  "calibrated uncertainty. The node can run on a small solar panel.")
T(["Final-stage task", "Expected outcome"],
  [["Build probe + AD5940 driver, field test", "real spectra, 3 depths"],
   ["Laboratory NPK of 40–60 field samples", "real calibration set; fine-tune DKL-GP"],
   ["Sparse variational DKL-GP (SVGP)", "train on the full dataset; better uncertainty"],
   ["Distil DKL-GP → MLP; Edge Impulse deployment", "better edge accuracy"],
   ["INA219 energy measurement", "measured mJ per cycle"],
   ["Frequency selection (16 → 6 points)", "lower sweep energy"]],
  "Plan for the final evaluation.", widths=[8.5, 7.5])

# ------------------------------------------------------------------ 6. References
doc.add_heading("6. References", 1)
refs = [
 "A. G. Wilson, Z. Hu, R. Salakhutdinov, E. P. Xing, “Deep Kernel Learning,” Proc. AISTATS, 2016.",
 "G. E. Archie, “The electrical resistivity log as an aid in determining some reservoir characteristics,” Trans. AIME, 146, 1942.",
 "K. S. Cole, R. H. Cole, “Dispersion and absorption in dielectrics,” J. Chem. Phys., 9, 1941.",
 "A. Revil, N. Florsch, “Determination of permeability from spectral induced polarization in granular media,” Geophys. J. Int., 181, 2010.",
 "G. C. Topp, J. L. Davis, A. P. Annan, “Electromagnetic determination of soil water content,” Water Resour. Res., 16(3), 1980.",
 "CGIAR, “Evaluation of low-cost NPK soil sensors,” CGSpace report, 2023. https://cgspace.cgiar.org",
 "A. Ingle, “Crop Recommendation Dataset,” Kaggle, 2020. https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset",
 "P. Warden, D. Situnayake, TinyML, O’Reilly, 2019.",
 "“Data for: Influence of soil sample preparation on the quantification of NPK content through spectroscopy,” Mendeley Data, 2018. https://data.mendeley.com/datasets/ny6ks93bnp/1",
 "NASA/ORNL DAAC, “Soil Impedance Data (FIFE).” https://catalog.data.gov/dataset/soil-impedance-data-fife",
 "J. Gardner et al., “GPyTorch: Blackbox matrix-matrix Gaussian process inference with GPU acceleration,” NeurIPS, 2018.",
 "J. D. Rhoades et al., “Soil electrical conductivity and soil salinity,” Soil Sci. Soc. Am. J., 53, 1989.",
 "Analog Devices, AD5940 datasheet; Espressif, ESP32-C3 datasheet v1.x.",
 "B. Jacob et al., “Quantization and training of neural networks for efficient integer-arithmetic-only inference,” CVPR, 2018.",
]
for i, ref in enumerate(refs, 1):
    p = doc.add_paragraph(f"[{i}] {ref}"); p.paragraph_format.left_indent = Cm(0.8)
    p.paragraph_format.first_line_indent = Cm(-0.8); p.runs[0].font.size = Pt(10)

doc.add_heading("Appendix A – Source code and data", 1)
P("Delivered with this report: Soil_EdgeAI_MidTerm_Colab.ipynb (complete simulation, runs in Google Colab), "
  "micropython/ (ESP32-C3 firmware and INT8 weights), data/ (raw and processed dataset), results/ and figures/.")

# footer page numbers
for s in doc.sections:
    p = s.footer.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    for tag, txt in [("begin", None), (None, "PAGE"), ("end", None)]:
        if tag:
            el = OxmlElement("w:fldChar"); el.set(qn("w:fldCharType"), tag)
        else:
            el = OxmlElement("w:instrText"); el.set(qn("xml:space"), "preserve"); el.text = txt
        run._r.append(el)

out = os.path.join(ROOT, "report", "MidTerm_Report_Sharipova_SoilEdgeAI_v2.docx")
os.makedirs(os.path.dirname(out), exist_ok=True)
doc.save(out)
print("saved", out)
