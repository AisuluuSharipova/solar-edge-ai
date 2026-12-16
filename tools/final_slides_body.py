# ---- appended to final_slides_head.py by build_final_slides.py ----
from sklearn.metrics import r2_score
LIME = RGBColor(0xB9, 0xD8, 0x8F)
TG = ["N", "P", "K", "moisture"]
MODELS = ["Ridge", "RF", "DKL-GP", "MLP-FP32", "MLP-INT8"]
SC = [k for k in E if not k.startswith("_")]
EC, EE, E6 = (E[k] for k in SC)
N_PROF, N_SAMP = [int(v) for v in SUM["data"].replace("->", " ").split() if v.isdigit()][:3:2]


def sub_r2(model, mask_fn, t=0):
    d = PRED[f"shift|Z+T|{model}"]; m = mask_fn(d)
    return r2_score(d["y"][m, t], d["p"][m, t])


HOT = {m: sub_r2(m, lambda d: (d['T'] > 25) & (d['ece'] <= 8)) for m in MODELS[:4]}
SAL = {m: sub_r2(m, lambda d: d['ece'] > 8) for m in MODELS[:4]}
dq = max(abs(r('random', 'Z+T', 'MLP-FP32', t) - r('random', 'Z+T', 'MLP-INT8', t)) for t in TG)

# ===================================================================== 1 Title
s = prs.slides.add_slide(BLANK); bg(s, FOREST); n_slide[0] += 1
rect(s, 8.9, 0, 4.433, 7.5, RGBColor(0x2A, 0x4E, 0x3A), MSO_SHAPE.RECTANGLE)
text(s, 0.7, 0.8, 7.9, 0.5, "FINAL PROJECT · PRECISION AGRICULTURE & ENVIRONMENTAL SENSING", 13, LIME, True)
text(s, 0.7, 1.5, 7.9, 3.0, "Solar-Powered Edge-AI Soil Nutrient and Moisture Prediction", 40, WHITE, True, HEAD)
text(s, 0.7, 3.95, 7.9, 0.9, "using Multi-Depth Impedance Spectroscopy", 22, RGBColor(0xDD, 0xE8, 0xD2), False, HEAD, italic=True)
text(s, 0.7, 5.5, 7.9, 1.2, ["Aisuluu Sharipova", "December 2026 · Bishkek"], 18, WHITE)
for i, (big, lab) in enumerate([(f"{N_PROF}", "real soil profiles, CIS (WoSIS)"), ("8 760 h", "of Bishkek weather & sun (PVGIS)"),
                                ("8.7 kB", "INT8 model on ESP32-C3 (Wokwi)")]):
    text(s, 9.4, 1.3 + i * 1.85, 3.6, 0.8, big, 40, LIME, True, HEAD)
    text(s, 9.4, 2.1 + i * 1.85, 3.6, 0.5, lab, 14, WHITE)
s.notes_slide.notes_text_frame.text = ("Final version: the system was rebuilt on CIS soil data, Bishkek weather and "
    "three simulators: impedance.py, pvlib and Wokwi.")

# ===================================================================== 2 Problem
s = content("Problem: soil nutrients are measured too rarely",
            "In Kyrgyzstan soil is tested in agrochemical labs (Machigin method). Irrigated and often saline "
            "soils make cheap EC sensors unreliable.")
bullets(s, 0.6, 1.5, 6.6, 4.5, [
    ("Lab analysis ", "(Kjeldahl N, Machigin P₂O₅ / K₂O, GOST 26205-91) is accurate but slow, usually once per season."),
    ("Nitrate moves fast ", "after irrigation and fertilising, so a single snapshot misses these changes."),
    ("Cheap NPK probes ", "only measure bulk EC and give poor N-P-K accuracy in independent tests."),
    ("Confounders: ", "temperature (+2 %/°C), salinity (common in Central Asia) and moisture shift the same signal.")], 17)
stat(s, 7.6, 1.5, 2.55, "1×/season", "typical test frequency", bigsize=28)
stat(s, 10.35, 1.5, 2.4, "3–10 d", "to get a lab result", bigsize=32)
stat(s, 7.6, 3.4, 2.55, "+2 %/°C", "EC drift with temperature", SOIL, bigsize=32)
stat(s, 10.35, 3.4, 2.4, "> 8 dS/m", "strongly saline soils occur", SOIL, bigsize=30)
rect(s, 7.6, 5.35, 5.15, 1.3, LEAF)
text(s, 7.8, 5.45, 4.8, 1.1, [[("Goal: ", True), ("predict N, P, K and moisture continuously, on-site, "
                                                  "on solar power, without wet chemistry.", False)]], 16, FOREST)

# ===================================================================== 3 Objectives & RQ
s = content("Objectives and research question")
objs = ["Design a 3-depth impedance probe and an ESP32-C3 solar node",
        "Build a dataset from real CIS soils + Bishkek weather",
        "Train a deep kernel GP with uncertainty",
        "Compress to INT8 and run it on ESP32-C3 in Wokwi",
        "Evaluate R², MAE, mJ per cycle, a solar year",
        "Test temperature / salinity shift and regional transfer"]
for i, o in enumerate(objs):
    col, row = i % 2, i // 2
    x, y = 0.6 + col * 4.1, 1.55 + row * 1.25
    circle_num(s, x, y + 0.1, 0.6, f"O{i+1}", MOSS if i < 4 else SOIL, 14)
    text(s, x + 0.75, y, 3.25, 1.05, o, 15, INK, anchor=MSO_ANCHOR.MIDDLE)
rect(s, 8.95, 1.55, 3.8, 3.6, FOREST)
text(s, 9.2, 1.7, 3.35, 0.5, "RESEARCH QUESTION", 13, LIME, True)
text(s, 9.2, 2.2, 3.35, 2.9, "Can deep kernel regression compensate for soil temperature and salinity "
     "variations in impedance spectrum analysis?", 19, WHITE, False, HEAD, italic=True)
rect(s, 0.6, 5.5, 12.15, 1.15, PALE)
text(s, 0.85, 5.6, 11.7, 1.0, [[("Final stage: ", True), ("regional data (WoSIS, PVGIS) instead of the Indian Kaggle set, "
     "and simulators for every hardware part: impedance.py (probe), pvlib (solar), Wokwi (ESP32-C3).", False)]], 15)

# ===================================================================== 4 What changed
s = content("From mid-term to final",
            "Changes recommended by the instructor: use CIS data and simulators.")
rows = [("Soil data", "Kaggle, India (2 200 rows)", f"ISRIC WoSIS, {N_PROF} CIS profiles"),
        ("Climate", "random temperatures", "PVGIS hourly weather, Bishkek"),
        ("Spectra", "own Cole–Cole code", "impedance.py circuit simulator"),
        ("Deep kernel GP", "exact GP, 1 000 samples", "sparse variational GP, all data"),
        ("Experiments", "random + hot/saline", "+ regional transfer, 16→6 frequencies"),
        ("Energy", "daily budget", "pvlib hourly battery, full year"),
        ("Edge device", "code only", "firmware runs in Wokwi ESP32-C3")]
text(s, 0.6, 1.45, 3.0, 0.4, "", 14)
for j, (h, colr) in enumerate([("Aspect", FOREST), ("Mid-term", SOIL), ("Final", MOSS)]):
    x = [0.6, 3.6, 7.75][j]; w = [2.9, 4.05, 5.0][j]
    rect(s, x, 1.4, w, 0.55, colr, MSO_SHAPE.RECTANGLE)
    text(s, x + 0.1, 1.42, w - 0.2, 0.5, h, 16, WHITE, True, anchor=MSO_ANCHOR.MIDDLE)
for i, row in enumerate(rows):
    y = 2.0 + i * 0.68
    for j, v in enumerate(row):
        x = [0.6, 3.6, 7.75][j]; w = [2.9, 4.05, 5.0][j]
        if i % 2 == 0: rect(s, x, y, w, 0.64, PALE, MSO_SHAPE.RECTANGLE)
        text(s, x + 0.1, y + 0.02, w - 0.2, 0.6, v, 15, INK if j != 1 else GREY, j == 0, anchor=MSO_ANCHOR.MIDDLE)

# ===================================================================== 5 System model
s = content("System model: solar edge-AI soil node",
            "Probe with 3 electrode pairs and DS18B20 sensors; AD5940 measures impedance; ESP32-C3 runs the "
            "INT8 network; ESP-NOW sends 32 bytes to a gateway that runs the DKL-SVGP.")
pic(s, "fig01_architecture.png", 0.6, 1.35, 12.15, 3.95)
for i, (h, t) in enumerate([("Sense", "AD5940 sweep 100 Hz–100 kHz, CD4051 depth mux, 3× DS18B20"),
                            ("Infer", "ESP32-C3 RISC-V 160 MHz, MicroPython, INT8 MLP 99-64-32-4"),
                            ("Power", "small solar panel + 18650 cell, sleep ≈ 25 µA, 15-min cycle")]):
    x = 0.6 + i * 4.1
    rect(s, x, 5.45, 3.95, 1.3, PALE)
    text(s, x + 0.2, 5.5, 3.6, 0.4, h, 17, FOREST, True, HEAD)
    text(s, x + 0.2, 5.92, 3.6, 0.8, t, 13, GREY)

# ===================================================================== 6 Data
s = content("Data: real CIS soil profiles (ISRIC WoSIS)",
            "WoSIS gives standardised lab data by horizon: total N, pH, clay, organic C, CEC, salinity. "
            "No Kyrgyz profiles exist, so Central Asia and the Caucasus are used as a regional test set.")
pic(s, "fig05_map.png", 6.9, 1.35, 5.9, 3.9)
stat(s, 0.6, 1.5, 3.0, f"{N_PROF}", "real profiles, 8 CIS countries")
stat(s, 3.8, 1.5, 2.85, f"{N_SAMP}", "samples (8 field situations each)")
stat(s, 0.6, 3.35, 3.0, "10·30·60", "cm: profiles interpolated to probe depths", bigsize=32)
stat(s, 3.8, 3.35, 2.85, "real ECe", "salinity from measured CIS soils", SOIL, bigsize=32)
rect(s, 0.6, 5.2, 12.15, 1.5, LEAF)
text(s, 0.8, 5.27, 11.8, 1.4, [[("Targets: ", True), ("N = real total N (g/kg) · moisture between wilting point and field capacity · ", False)],
     [("P₂O₅ and K₂O (mg/kg) are semi-synthetic: ", True), ("WoSIS has almost no available P/K for the CIS, so they come from "
      "pedotransfer rules calibrated to the GOST 26205-91 (Machigin) classes.", False)]], 14, FOREST)

# ===================================================================== 7 Simulators
s = content("Simulators: Bishkek weather and impedance.py",
            "PVGIS hourly weather → soil temperature by heat-conduction damping. impedance.py circuit "
            "CPE-p(R-p(R,CPE),C) = Cole–Cole soil + electrode layer.")
pic(s, "fig02_bishkek_climate.png", 0.5, 1.35, 6.2, 2.0)
pic(s, "fig03_spectra.png", 6.9, 1.35, 5.9, 3.0)
eqs = [("Soil temperature", "air T damped by e^(−z/D): D = 12 cm (day), 2 m (year)"),
       ("Pore water", "NO₃⁻, K⁺, P + real salinity; +1.91 %/°C"),
       ("Archie + Topp", "σ = σ_w·θ^1.8 + CEC term; ε from θ"),
       ("impedance.py", "CPE_e – p(R∞ – p(R₁, CPE₁), C_g), 12-bit ADC noise")]
for i, (h, e) in enumerate(eqs):
    y = 3.55 + i * 0.82
    rect(s, 0.6, y, 6.1, 0.74, PALE)
    text(s, 0.75, y + 0.06, 1.9, 0.62, h, 14, MOSS, True, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 2.7, y + 0.06, 3.95, 0.62, e, 13, INK, anchor=MSO_ANCHOR.MIDDLE)
rect(s, 6.9, 4.6, 5.85, 2.05, LEAF)
text(s, 7.1, 4.68, 5.5, 1.9, [[("Key insight: ", True), ("mineral N, temperature and salinity all shift |Z|, but they "
     "change the phase curve differently. One frequency cannot separate them; a spectrum can.", False)]], 15, FOREST)

# ===================================================================== 8 Methodology
s = content("Methodology: DKL-SVGP + quantised MLP",
            "Deep kernel: NN features + GP. Sparse variational version trains on all data with mini-batches.")
cards = [("Deep kernel GP (gateway)", MOSS,
          ["k(x,x') = k_RBF(g_w(x), g_w(x'))",
           "g_w: 99 → 64 → 32 → 8 (SiLU, tanh)",
           "SVGP: 256 inducing points, 4 tasks",
           "Variational ELBO, mini-batches",
           "Mean + uncertainty σ"]),
         ("Quantised MLP (ESP32-C3)", SOIL,
          ["MLP 99 → 64 → 32 → 4, 8 548 params",
           "Post-training INT8, per-tensor",
           "INT8 × INT8 → INT32 accumulate",
           "34 kB → 8.7 kB",
           "Pure-MicroPython inference"])]
for i, (h, colr, items) in enumerate(cards):
    x = 0.6 + i * 4.25
    rect(s, x, 1.5, 4.05, 0.7, colr)
    text(s, x + 0.2, 1.55, 3.7, 0.6, h, 17, WHITE, True, HEAD, anchor=MSO_ANCHOR.MIDDLE)
    rect(s, x, 2.2, 4.05, 3.3, PALE)
    bullets(s, x + 0.15, 2.35, 3.8, 3.1, items, 14)
rect(s, 9.1, 1.5, 3.65, 4.0, FOREST)
text(s, 9.3, 1.6, 3.3, 0.5, "EXPERIMENTS", 13, LIME, True)
text(s, 9.3, 2.05, 3.3, 3.4, [[("E1 ", True), ("random split by profile", False)],
                             [("E2 ", True), ("mild → hot (>25 °C) or saline (>8 dS/m)", False)],
                             [("E3 ", True), ("Russia/Ukraine/Belarus → Central Asia & Caucasus", False)],
                             [("Features: ", True), ("EC-1 kHz · Z · Z+T · 6 freq.", False)],
                             [("Baselines: ", True), ("Ridge, Random Forest", False)]], 14, WHITE)
rect(s, 0.6, 5.75, 12.15, 0.95, LEAF)
text(s, 0.85, 5.82, 11.7, 0.85, [[("Metrics: ", True), ("R² and MAE for N, P, K, θ  ·  uncertainty coverage  ·  energy per cycle (mJ)  ·  minimum solar panel", False)]], 15, FOREST, anchor=MSO_ANCHOR.MIDDLE)

# ===================================================================== 9 Implementation
s = content("Implementation: one Colab notebook + Wokwi",
            "Run all in Colab (~20 min). The notebook downloads WoSIS and PVGIS, builds the data, trains, simulates "
            "energy and exports the Wokwi project.")
steps = [("1", "WoSIS", "CIS soil profiles"), ("2", "PVGIS", "Bishkek weather"), ("3", "impedance.py", "3-depth spectra"),
         ("4", "Train", "Ridge·RF·DKL·MLP"), ("5", "pvlib", "solar year"), ("6", "Wokwi", "ESP32-C3 firmware")]
for i, (n, h, f) in enumerate(steps):
    x = 0.6 + i * 2.05
    circle_num(s, x + 0.6, 1.45, 0.65, n, MOSS if i < 5 else SOIL)
    text(s, x, 2.2, 1.85, 0.4, h, 16, FOREST, True, align=PP_ALIGN.CENTER)
    text(s, x, 2.6, 1.85, 0.4, f, 11, GREY, align=PP_ALIGN.CENTER)
rect(s, 0.6, 3.25, 6.9, 3.45, RGBColor(0x1E, 0x24, 0x21))
text(s, 0.8, 3.35, 6.6, 3.3, ["class DKLSVGP(gpytorch.models.ApproximateGP):",
     "  # IndependentMultitaskVariationalStrategy,",
     "  # 256 inducing points, 4 targets",
     "  def __call__(self, x, **kw):",
     "    return super().__call__(self.fe(x), **kw)",
     "",
     "mll = VariationalELBO(lik, model, num_data=n)",
     "for xb, yb in loader: (-mll(model(xb), yb)).backward()"], 12, RGBColor(0xD8, 0xF0, 0xC0), font="Consolas")
rect(s, 7.75, 3.25, 5.0, 3.45, RGBColor(0x1E, 0x24, 0x21))
text(s, 7.95, 3.35, 4.7, 3.3, ["# main.py, ESP32-C3 (Wokwi)",
     "spec  = impedance_sweep(idx)",
     "temps = read_ds18b20()    # x3",
     "N,P,K,θ = edge_infer.predict(",
     "            spec + temps)  # INT8",
     "pkt = struct.pack('<7f2H', ...)",
     "send(pkt)   # ESP-NOW, 32 B",
     "sleep(15 min)"], 12, RGBColor(0xF5, 0xD9, 0xB8), font="Consolas")

text(s, 0.6, 6.72, 12.1, 0.28, "Colab: https://colab.research.google.com/drive/1QpzpEfAZBaVQ9MpzdnCbBX75WMZyx…   ·   Wokwi: https://wokwi.com/projects/482856212907383809", 10, MOSS, True)
tb = s.shapes[-1]; tb.text_frame.paragraphs[0].runs[0].hyperlink.address = "https://colab.research.google.com/drive/1QpzpEfAZBaVQ9MpzdnCbBX75WMZyxZzM?usp=sharing"

# ===================================================================== 10 Results E1
s = content("Results 1: accuracy on unseen soil profiles",
            "N, K and moisture are predictable, P is not: phosphate barely changes conductivity.")
pic(s, "fig06_model_comparison.png", 0.5, 1.35, 8.7, 2.25)
pic(s, "fig07_pred_vs_true.png", 0.5, 3.75, 8.7, 2.2)
text(s, 0.6, 6.15, 8.6, 0.7, f"Best for N: MLP {r('random','Z+T','MLP-FP32','N'):.2f} · DKL-SVGP {r('random','Z+T','DKL-GP','N'):.2f} · "
     f"Ridge {r('random','Z+T','Ridge','N'):.2f} · RF {r('random','Z+T','RF','N'):.2f}  (1-kHz EC only: mean R² {r('random','EC-1k','DKL-GP'):.2f})", 13, GREY)
x0 = 9.4
for i, (t, lab) in enumerate([("N", "Nitrogen"), ("K", "Potassium K₂O"), ("moisture", "Moisture θ"), ("P", "Phosphorus P₂O₅")]):
    y = 1.4 + i * 1.38
    rect(s, x0, y, 3.35, 1.25, PALE)
    v = r('random', 'Z+T', 'DKL-GP', t)
    text(s, x0 + 0.15, y + 0.05, 1.9, 0.7, f"{v:.2f}" if v > 0 else "≈ 0", 34, FOREST if t != "P" else SOIL, True, HEAD)
    text(s, x0 + 0.15, y + 0.75, 3.1, 0.45, f"R², {lab}, DKL-SVGP", 13, GREY)

# ===================================================================== 11 RQ
s = content("Results 2: the research question (E2)",
            "Training only on mild soils, testing only on hot or strongly saline soils of other profiles.")
pic(s, "fig08_rq_compensation.png", 0.5, 1.35, 6.9, 3.1)
pic(s, "fig09_error_vs_conditions.png", 0.5, 4.55, 6.9, 2.3)
stat(s, 7.8, 1.4, 2.4, f"{max(r('shift','EC-1k',m,'N') for m in ['Ridge','RF','DKL-GP']):.2f}", "best R² for N, 1-kHz EC", SOIL)
stat(s, 10.35, 1.4, 2.4, f"{r('shift','Z','DKL-GP','N'):.2f}", "R² for N, DKL-SVGP on spectrum")
rect(s, 7.8, 3.25, 4.95, 3.45, FOREST)
text(s, 8.0, 3.33, 4.6, 0.45, "WHAT WE SEE", 13, LIME, True)
text(s, 8.0, 3.75, 4.6, 2.9, [
    [("Single frequency fails ", True), ("for all targets.", False)],
    [("DKL best for N: ", True), (f"{r('shift','Z','DKL-GP','N'):.2f} vs Ridge {r('shift','Z','Ridge','N'):.2f}, RF {r('shift','Z','RF','N'):.2f} (spectrum Z)", False)],
    [("Hot soils: compensated. ", True), (f"N: DKL {HOT['DKL-GP']:.2f} · Ridge {HOT['Ridge']:.2f}", False)],
    [("Strong salinity: not. ", True), (f"N R² {min(SAL.values()):.2f}–{max(SAL.values()):.2f} for all models.", False)],
    [("K and moisture ", True), (f"stay good (K up to {max(r('shift','Z+T',m,'K') for m in MODELS[:4]):.2f}).", False)]], 14, WHITE)

# ===================================================================== 12 E3 + uncertainty
s = content("Results 3: regional transfer and uncertainty",
            "Models trained on East-European soils, tested on Central Asia & Caucasus. GP σ is over-confident.")
x = np.arange(4)
for i, m in enumerate(["Ridge", "RF", "DKL-GP", "MLP-FP32"]):
    y = 1.5 + i * 0.82
    rect(s, 0.6, y, 5.6, 0.72, PALE if m not in ("DKL-GP",) else LEAF)
    text(s, 0.75, y + 0.05, 1.8, 0.62, m.replace("DKL-GP", "DKL-SVGP"), 15, FOREST, True, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 2.55, y + 0.05, 3.6, 0.62, f"N {r('region','Z+T',m,'N'):.2f}  ·  K {r('region','Z+T',m,'K'):.2f}  ·  θ {r('region','Z+T',m,'moisture'):.2f}",
         15, INK, anchor=MSO_ANCHOR.MIDDLE)
text(s, 0.6, 4.85, 5.6, 1.9, [[("E3: ", True), ("learned spectral features transfer better to southern CIS soils than a "
     "linear calibration (N: neural ≈ 0.7 vs Ridge/RF ≈ 0.55). Local calibration in Kyrgyzstan is still needed.", False)]], 14, INK)
pic(s, "fig10_uncertainty.png", 6.5, 1.4, 6.3, 2.3)
bullets(s, 6.5, 3.9, 6.3, 2.9, [
    ("±2σ coverage for N: ", f"{UNC['random']['coverage']*100:.0f} % (E1), {UNC['shift']['coverage']*100:.0f} % (E2), {UNC['region']['coverage']*100:.0f} % (E3); ideal 95 %."),
    ("Over-confident: ", "the sparse variational GP underestimates variance; σ correlates weakly with the error."),
    ("Fix: ", "scale σ on a validation set before using it to choose lab samples.")], 14)

# ===================================================================== 13 Frequencies + INT8
s = content("Edge optimisation: 6 frequencies and INT8",
            "Greedy selection keeps accuracy with 6 of 16 frequencies; INT8 changes R² by less than 0.02.")
pic(s, "fig11_frequency_selection.png", 0.5, 1.4, 8.2, 2.6)
pic(s, "fig12_quantization.png", 0.6, 4.15, 5.0, 2.7)
stat(s, 9.0, 1.4, 3.75, " · ".join(str(f) if f < 1000 else (f"{f/1000:.1f}k" if f < 10000 else f"{f/1000:.0f}k") for f in SUM["selected frequencies Hz"]), "selected frequencies [Hz]", bigsize=22)
stat(s, 9.0, 3.2, 1.8, f"{r('random','6f+T','MLP-INT8'):.2f}", "mean R², 6 f", MOSS, bigsize=32)
stat(s, 10.95, 3.2, 1.8, f"{r('random','Z+T','MLP-INT8'):.2f}", "mean R², 16 f", GREY, bigsize=32)
bullets(s, 5.9, 5.1, 6.9, 1.8, [("−62 % ", "sweep time and energy with 6 frequencies"),
                                ("34 → 8.7 kB, ", f"max R² change from INT8 {dq:.3f}; MicroPython output = NumPy output")], 14)

# ===================================================================== 14 Energy
s = content("Energy per cycle and a solar year in Bishkek",
            "pvlib + PVGIS: hourly panel power, battery state of charge over a typical year.")
pic(s, "fig14_energy_cycle.png", 0.5, 1.35, 6.6, 2.3)
pic(s, "fig13_solar_year.png", 0.5, 3.8, 7.6, 2.9)
for i, (k, lab, colr) in enumerate([(SC[0], "Cloud: raw spectra, Wi-Fi", SOIL), (SC[1], "Edge: INT8 + ESP-NOW, 16 f", MOSS),
                                    (SC[2], "Edge: INT8 + ESP-NOW, 6 f", FOREST)]):
    stat(s, 8.5, 1.35 + i * 1.8, 4.25, f"{E[k]['total_mJ']:.0f} mJ", f"{lab} · panel ≥ {E[k]['min_panel_W']*1000:.0f} mW", colr, 34)
text(s, 8.5, 6.6, 3.6, 0.35, f"−{(1 - E6['total_mJ']/EC['total_mJ'])*100:.0f} % energy vs cloud", 14, FOREST, True)

# ===================================================================== 15 Wokwi
s = content("Edge device in the Wokwi simulator",
            "ESP32-C3 + 3 DS18B20 + potentiometer + LED. The INT8 network runs in MicroPython on the simulated chip.")
rect(s, 0.6, 1.45, 5.2, 5.3, PALE)
text(s, 0.8, 1.55, 4.9, 0.45, "WOKWI PROJECT (folder wokwi/)", 13, MOSS, True)
bullets(s, 0.8, 2.0, 4.9, 4.7, [
    ("ESP32-C3-DevKitM-1 ", "with MicroPython"),
    ("3× DS18B20 ", "on GPIO4/5/6: soil T at 10/30/60 cm"),
    ("Potentiometer ", "on GPIO2: selects 1 of 5 held-out soil samples"),
    ("LED ", "on GPIO7: node awake"),
    ("Change a temperature ", "in the simulator → the prediction reacts"),
    ("ESP-NOW works in Wokwi; ", "AD5940 spectra are replayed, deep sleep → 5-s pause")], 14)
text(s, 6.1, 6.76, 6.7, 0.25, "Live project: https://wokwi.com/projects/482856212907383809", 12, MOSS, True)
LOG = os.path.join(ROOT, "results", "wokwi_serial_log.txt")
log = open(LOG, encoding="utf-8").read().strip().splitlines() if os.path.exists(LOG) else []
rect(s, 6.1, 1.45, 6.65, 5.3, RGBColor(0x1E, 0x24, 0x21))
text(s, 6.3, 1.55, 6.3, 0.4, "Serial monitor (one cycle)", 13, LIME, True)
text(s, 6.3, 2.0, 6.3, 4.6, [ln if len(ln) < 70 else ln[:67] + "..." for ln in log[:8]], 10.5, RGBColor(0xD8, 0xF0, 0xC0), font="Consolas")

# ===================================================================== 16 Real-time application
s = content("Real-time application in the field",
            "Every 15 minutes each node reports; dashboard shows maps and alerts; data drives fertigation and irrigation.")
flow = [("Measure", "every 15 min,\n3 depths, 6 freq."), ("Predict on node", "N, P, K, θ\nINT8, < 1 mJ"),
        ("Gateway", "DKL-SVGP σ,\nquality flag"), ("Dashboard", "maps, trends,\nalerts"), ("Action", "fertigation /\nirrigation")]
for i, (h, t) in enumerate(flow):
    x = 0.6 + i * 2.5
    rect(s, x, 1.55, 2.2, 1.9, FOREST if i % 2 == 0 else MOSS)
    text(s, x + 0.1, 1.65, 2.0, 0.5, h, 16, WHITE, True, align=PP_ALIGN.CENTER)
    text(s, x + 0.1, 2.2, 2.0, 1.2, t.split("\n"), 13, WHITE, align=PP_ALIGN.CENTER)
    if i < 4:
        a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 2.22), Inches(2.35), Inches(0.26), Inches(0.3))
        a.fill.solid(); a.fill.fore_color.rgb = SOIL; a.line.fill.background()
uses = [("Nitrate leaching alert", "N falls at 10 cm and rises at 60 cm after heavy irrigation, so the fertiliser dose can be split."),
        ("Fertigation control", "Dose only when predicted N or K₂O falls below the crop target."),
        ("Irrigation scheduling", "Moisture at 3 depths shows root-zone water in Chüy valley fields."),
        ("Salinity warning", "Very low |Z| at all frequencies flags saline soil, where N readings are unreliable.")]
for i, (h, t) in enumerate(uses):
    col, row = i % 2, i // 2
    x, y = 0.6 + col * 6.15, 3.8 + row * 1.5
    rect(s, x, y, 6.0, 1.35, PALE)
    text(s, x + 0.2, y + 0.08, 5.6, 0.4, h, 16, FOREST, True)
    text(s, x + 0.2, y + 0.5, 5.6, 0.8, t, 13, GREY)

# ===================================================================== 16b Farmer dashboard
s = content("Farmer dashboard: the application in real time",
            "Open dashboard/index.html in a browser. One second = one hour of the Bishkek season. Demo: Heatwave, salinity > 8 dS/m, Irrigate.")
pic(s, "fig15_dashboard.png", 0.6, 1.45, 7.4, 5.3)
rect(s, 8.25, 1.45, 4.5, 5.3, PALE)
text(s, 8.45, 1.55, 4.2, 0.45, "HOW IT WORKS (every simulated hour)", 13, MOSS, True)
bullets(s, 8.45, 2.0, 4.2, 3.0, [
    ("Bishkek weather ", "(PVGIS) → soil T at 3 depths"),
    ("Real WoSIS soil ", "→ impedance spectrum (same model as Colab)"),
    ("Same INT8 network ", "as on the ESP32-C3 → N, P, K, θ"),
    ("Gateway rules ", "→ alerts, automatic drip irrigation")], 13)
text(s, 8.45, 4.95, 4.2, 0.4, "TRY IN THE DEMO", 13, MOSS, True)
bullets(s, 8.45, 5.3, 4.2, 1.4, [
    ("Heatwave +8 °C: ", "daily N error 0.11 → 0.37 g/kg"),
    ("Salinity > 8 dS/m: ", "N flagged as unreliable"),
    ("Irrigate: ", "moisture follows the truth")], 12)

# ===================================================================== 17 Conclusions
s = prs.slides.add_slide(BLANK); bg(s, FOREST); n_slide[0] += 1
text(s, 0.7, 0.5, 12, 0.9, "Conclusions and answer to the RQ", 36, WHITE, True, HEAD)
items = [(f"{r('random','Z+T','MLP-FP32','N'):.2f} / {r('random','Z+T','MLP-FP32','K'):.2f} / {r('random','Z+T','MLP-FP32','moisture'):.2f}", "R² for N / K / θ on unseen CIS profiles; P is not measurable"),
         (f"{HOT['DKL-GP']:.2f}", f"R² for N on hot soils (DKL-SVGP); strongly saline soils: ≤ {max(SAL.values()):.2f}"),
         ("8.7 kB", f"INT8 model on ESP32-C3 (Wokwi), {E6['total_mJ']:.0f} mJ per cycle with 6 frequencies"),
         (f"{EE['min_panel_W']*1000:.0f} mW", "panel is enough for 24/7 operation in Bishkek (edge)")]
for i, (big, t) in enumerate(items):
    x = 0.7 + (i % 2) * 6.1; y = 1.55 + (i // 2) * 1.85
    text(s, x, y, 5.8, 0.8, big, 34, LIME, True, HEAD)
    text(s, x, y + 0.8, 5.6, 0.9, t, 15, WHITE)
rect(s, 0.7, 5.3, 11.9, 1.6, RGBColor(0x2A, 0x4E, 0x3A))
text(s, 0.9, 5.38, 11.5, 1.5, [[("RQ – yes, with limits: ", True), ("DKL on the multi-frequency spectrum compensates temperature and "
     f"moderate salinity (N on unseen conditions: {r('shift','Z','DKL-GP','N'):.2f} vs ≤ {max(r('shift','Z','Ridge','N'), r('shift','Z','RF','N')):.2f} for Ridge/RF; "
     "1 frequency fails). Strong salinity (> 8 dS/m) still masks N; σ needs recalibration.", False)],
     [("Next: ", True), ("real probe + 40–60 lab-analysed soil samples near Bishkek.", False)]], 15, RGBColor(0xDD, 0xE8, 0xD2))

# ===================================================================== 18 References
s = content("References")
refs = ["Wilson A.G. et al., Deep Kernel Learning, AISTATS 2016  ·  Hensman J. et al., SVGP, AISTATS 2015",
        "Gardner J. et al., GPyTorch, NeurIPS 2018  ·  Jacob B. et al., INT8 inference, CVPR 2018",
        "Batjes N.H., Calisto E., de Sousa L.M., WoSIS snapshot 2023, ESSD 16, 2024 (ISRIC WoSIS)",
        "EC JRC, PVGIS 5.3 TMY  ·  Holmgren W.F. et al., pvlib python, JOSS 2018",
        "Murbach M.D. et al., impedance.py, JOSS 5(52), 2020",
        "Archie G.E., 1942  ·  Cole K.S., Cole R.H., 1941  ·  Topp G.C. et al., 1980",
        "GOST 26205-91: mobile P and K by the Machigin method  ·  FAO saline soils handbook, 2018",
        "CGIAR, Evaluation of low-cost NPK soil sensors, CGSpace",
        "Wokwi online simulator, wokwi.com  ·  AD5940, ESP32-C3, DS18B20 datasheets"]
text(s, 0.6, 1.4, 12.1, 5.4, [f"[{i+1}]  {t}" for i, t in enumerate(refs)], 15, INK)

out = os.path.join(ROOT, "presentation", "Final_Presentation_Sharipova_SoilEdgeAI_v2.pptx")
prs.save(out); print("saved", out, n_slide[0], "slides")
