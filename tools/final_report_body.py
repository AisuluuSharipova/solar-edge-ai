# ---- appended to final_report_head.py by build_final_report.py ----
from sklearn.metrics import r2_score
FREQ_SEL = SUM["selected frequencies Hz"]
MODELS = ["Ridge", "RF", "DKL-GP", "MLP-FP32", "MLP-INT8"]
SC = [k for k in E if not k.startswith("_")]
EC, EE, E6 = (E[k] for k in SC)
N_PROF, N_SAMP = [int(v) for v in SUM["data"].replace("->", " ").split() if v.isdigit()][:3:2]
N_CTRY = int(SUM["data"].split("from ")[1].split()[0])


def sub_r2(split, model, mask_fn, t=0):
    d = PRED[f"{split}|Z+T|{model}"]; m = mask_fn(d)
    return r2_score(d["y"][m, t], d["p"][m, t]), int(m.sum())


def best(split, t, models=MODELS[:4], fs="Z+T"):
    return max(models, key=lambda m: r(split, fs, m, t))


# ------------------------------------------------------------------ Title page
for _ in range(4): doc.add_paragraph()
t = doc.add_paragraph(); t.alignment = WD_ALIGN_PARAGRAPH.CENTER
rn = t.add_run("Solar-Powered Edge-AI Soil Nutrient and Moisture Prediction using Multi-Depth Impedance Spectroscopy")
rn.bold = True; rn.font.size = Pt(20); rn.font.color.rgb = RGBColor(0x2C, 0x5F, 0x2D)
s = doc.add_paragraph(); s.alignment = WD_ALIGN_PARAGRAPH.CENTER
s.add_run("Final Project Report").font.size = Pt(14)
doc.add_paragraph()
for line in ["Student: Aisuluu Sharipova",
             "Track: Precision Agriculture & Environmental Sensing",
             "Hardware: Multi-Depth Soil Electrical Impedance & Moisture Probe, ESP32-C3 Solar Node",
             "Methods: Deep Kernel Gaussian Process Regression + Quantized MLP",
             "Tools: GPyTorch, PyTorch, MicroPython, impedance.py, pvlib, Wokwi simulator, JavaScript (dashboard)",
             "Data: ISRIC WoSIS soil profiles (CIS countries), PVGIS weather for Bishkek",
             "Date: December 2026",
             "Source code (Google Colab): https://colab.research.google.com/drive/1QpzpEfAZBaVQ9MpzdnCbBX75WMZyxZzM?usp=sharing",
             "Wokwi simulation: https://wokwi.com/projects/482856212907383809",
             "Farmer dashboard: dashboard/index.html (opens in any web browser)"]:
    q = doc.add_paragraph(line); q.alignment = WD_ALIGN_PARAGRAPH.CENTER
doc.add_paragraph()
box = doc.add_paragraph(); box.alignment = WD_ALIGN_PARAGRAPH.CENTER
box.add_run("Research question: ").bold = True
box.add_run("Can deep kernel regression compensate for soil temperature and salinity variations "
            "in impedance spectrum analysis?").italic = True
doc.add_page_break()

# ------------------------------------------------------------------ Abstract
dq = max(abs(r('random', 'Z+T', 'MLP-FP32', t) - r('random', 'Z+T', 'MLP-INT8', t)) for t in TG)
doc.add_heading("Abstract", 1)
P(f"Farmers decide on fertiliser from laboratory soil tests. These tests are slow and expensive, so a field is "
  f"usually tested only once a season. This project builds a small solar-powered soil sensor for Kyrgyzstan. "
  f"It measures the electrical impedance of the soil at 10, 30 and 60 cm and predicts nitrogen (N), phosphorus "
  f"(P₂O₅), potassium (K₂O) and moisture. The project uses:")
B([f"{N_PROF} real soil profiles from {N_CTRY} CIS countries (ISRIC WoSIS);",
   "hourly weather for Bishkek (PVGIS), used to model soil temperature and the solar supply;",
   "an equivalent-circuit impedance simulator (impedance.py);",
   "a Wokwi simulation of the ESP32-C3 firmware;",
   "a web dashboard for the farmer that runs the same INT8 model in real time."])
P(f"Main results:").runs[0].bold = True
B([("Accuracy: ", f"on new soil profiles the deep kernel model (DKL-SVGP) reaches R² = {r('random','Z+T','DKL-GP','N'):.2f} "
    f"for N, {r('random','Z+T','DKL-GP','K'):.2f} for K and {r('random','Z+T','DKL-GP','moisture'):.2f} for moisture. "
    f"Phosphorus cannot be predicted, because it hardly changes the soil conductivity."),
   ("Research question: ", f"on hot or very salty soils that the models never saw, a sensor with one frequency fails. "
    f"The deep kernel model on the full spectrum predicts N with R² = {r('shift','Z','DKL-GP','N'):.2f}, about twice "
    f"as well as Ridge ({r('shift','Z','Ridge','N'):.2f}) and Random Forest ({r('shift','Z','RF','N'):.2f}). "
    f"The answer is: yes for temperature and moderate salinity, no for very salty soils (> 8 dS/m)."),
   ("Edge device: ", f"the compressed INT8 model has only 8.7 kB and loses at most {dq:.3f} R². It runs on the "
    f"ESP32-C3 in Wokwi."),
   ("Energy: ", f"one measurement needs {E6['total_mJ']:.0f} mJ on the node, against {EC['total_mJ']:.0f} mJ when "
    f"raw data is sent to the cloud. In Bishkek a panel of about {EE['min_panel_W']*1000:.0f} mW is enough for the whole year.")])

# ------------------------------------------------------------------ 1. Introduction
doc.add_heading("1. Introduction", 1)
doc.add_heading("1.1 Problem description", 2)
P("Precision agriculture needs to know how much nutrient is available in the root zone, and where. The standard "
  "practice in Kyrgyzstan and other CIS countries is agrochemical laboratory analysis:")
B(["N by the Kjeldahl method or as mineral N;",
   "mobile P₂O₅ and exchangeable K₂O by the Machigin method (GOST 26205-91) on carbonate soils, or the Chirikov "
   "method on non-carbonate soils."])
P("These analyses are expensive and take days. They miss fast changes after irrigation or fertilising; nitrate "
  "in particular moves quickly in the soil. Many fields in the Chüy valley are irrigated, and many soils in "
  "Central Asia are salty.")
P("Impedance spectroscopy is a cheap alternative. A small alternating current is sent through the soil at "
  "several frequencies. Nutrient ions change how easily the current flows, so they leave a pattern in the spectrum. "
  "But other things change the spectrum too:")
B(["temperature: conductivity rises about 2 % per °C;",
   "salt (Na⁺, Cl⁻, SO₄²⁻), which is not a nutrient;",
   "moisture and clay."])
P("A simple calibration curve fails when these conditions change. The research question asks whether a deep "
  "kernel model can separate the nutrient signal from the effects of temperature and salt.")
doc.add_heading("1.2 Objectives", 2)
B([("O1 – ", "Design a multi-depth impedance probe and an ESP32-C3 solar node."),
   ("O2 – ", "Build a calibration dataset from real soil data of the CIS region and Bishkek weather."),
   ("O3 – ", "Train a deep kernel GP that compensates for temperature and salinity and reports uncertainty."),
   ("O4 – ", "Compress the model to an INT8 MLP and run it on a simulated ESP32-C3 (Wokwi)."),
   ("O5 – ", "Evaluate R², MAE and energy per measurement cycle (mJ), including a full-year solar simulation."),
   ("O6 – ", "Answer the research question with condition-shift and regional-transfer experiments.")])
doc.add_heading("1.3 What changed since the mid-term", 2)
T(["Aspect", "Mid-term", "Final"],
  [["Soil data", "Kaggle crop recommendation (India), 2 200 rows", f"ISRIC WoSIS, {N_PROF} profiles, {N_CTRY} CIS countries"],
   ["Climate", "random temperatures", "PVGIS hourly weather of Bishkek"],
   ["Spectrum model", "own Cole–Cole code", "impedance.py equivalent-circuit simulator"],
   ["Deep kernel GP", "exact GP on 1 000 samples", "sparse variational GP, full training set, multitask"],
   ["Experiments", "random, hot/saline", "+ regional transfer to Central Asia & Caucasus, frequency selection"],
   ["Energy", "analytic daily budget", "pvlib hourly battery simulation for a whole year"],
   ["Edge device", "code only", "firmware runs in the Wokwi ESP32-C3 simulator"],
   ["Application", "concept only", "web dashboard for the farmer with live predictions and alerts"]],
  "Development from the mid-term to the final version.", widths=[3.2, 5.6, 7.2])
doc.add_heading("1.4 Related work", 2)
P("Cheap commercial 'NPK sensors' mostly measure one conductivity value and convert it with fixed factors; "
  "independent tests found that their N, P and K readings are poor [6]. Research on soil impedance shows that the "
  "spectrum depends on the type of ions, the soil texture and the temperature [3,4]. Deep kernel learning [1] "
  "combines a neural network with a Gaussian process, which also gives an uncertainty; the sparse version [15] "
  "works on large datasets. TinyML studies [8,14] show that small INT8 networks run on microcontrollers in "
  "milliseconds.")

# ------------------------------------------------------------------ 2. Methodology
doc.add_heading("2. Methodology", 1)
doc.add_heading("2.1 System model", 2)
F("fig01_architecture.png", "System model of the solar-powered edge-AI soil node.")
B([("Probe: ", "stainless-steel electrode pairs at 10, 30 and 60 cm, each with a DS18B20 temperature sensor."),
   ("Analog front-end: ", "AD5940 impedance analyser (100 Hz–100 kHz, 16 log-spaced frequencies) and a CD4051 depth multiplexer."),
   ("MCU: ", "ESP32-C3 (RISC-V, 160 MHz, 400 kB SRAM) running MicroPython and the INT8 network."),
   ("Power: ", "small solar panel, charger, 18650 Li-ion cell (2600 mAh); the node sleeps between 15-minute cycles."),
   ("Communication: ", "32-byte ESP-NOW packet to a gateway that runs the DKL-SVGP (uncertainty) and the dashboard.")])
doc.add_heading("2.2 Data sources", 2)
P("No public dataset combines soil impedance spectra with N-P-K laboratory values, either worldwide or for the CIS. "
  "Following the instructor's advice, the final dataset is therefore built from regional open data and simulators:")
T(["Source", "Content used", "Role"],
  [["ISRIC WoSIS (latest) [7]", "total N, pH(H₂O), clay, organic C, CEC, ECe by horizon", "real soil properties"],
   ["PVGIS TMY, Bishkek [9]", "hourly air temperature, global/direct/diffuse irradiance, wind", "soil temperature, solar energy"],
   ["impedance.py [10]", "equivalent-circuit simulator", "impedance spectra of the probe"],
   ["GOST 26205-91 classes [11]", "P₂O₅ 10–60, K₂O 100–600 mg/kg classes (Machigin)", "calibration ranges of P and K"],
   ["Wokwi [12]", "ESP32-C3 + DS18B20 simulator, MicroPython", "edge firmware test"]],
  "Data and simulators used in the final project.", widths=[4.2, 7.3, 4.5])
P(f"The WoSIS profiles were downloaded for the area 30–90° E, 35–60° N and filtered to CIS countries. After removing "
  f"peat layers and shallow profiles, {N_PROF} profiles remain, mostly from Russia and Ukraine. WoSIS has almost no "
  f"profiles from Kyrgyzstan, so Bishkek enters through its weather, and the Central Asian and Caucasus soils are "
  f"used as a separate test set (E3).")
F("fig05_map.png", "Locations of the WoSIS soil profiles used, and the Bishkek weather point.", 12)
doc.add_heading("2.3 Dataset construction", 2)
B([("Depth interpolation: ", "every profile is linearly interpolated to the probe depths 10, 30 and 60 cm; missing CEC is filled with a clay/organic-C regression."),
   ("Field situations: ", "each profile is placed in 8 random situations of the Bishkek growing season (May–September): a random hour (→ soil temperature), moisture between wilting point and field capacity, the mineral share of N (0.4–2 %) and salinity."),
   ("Salinity: ", "the profile's own measured ECe if available; otherwise a value drawn from the real ECe measurements of CIS soils in WoSIS."),
   ("Targets: ", "N = real total N (mean of 10 and 30 cm, g/kg); P = mobile P₂O₅ and K = exchangeable K₂O (mg/kg); moisture = mean volumetric water content."),
   ("P and K (semi-synthetic): ", "WoSIS has almost no plant-available P and no exchangeable K for the CIS. They are generated from organic C, pH, clay and CEC with pedotransfer rules plus random noise, calibrated to the GOST class ranges.")])
P(f"The result is {N_SAMP} samples from {N_PROF} profiles. Each sample has 96 spectral features "
  f"(3 depths × 16 frequencies × log|Z| and phase) and 3 temperatures.")
F("fig04_dataset.png", "Distributions of the targets, the real salinity (ECe) and the soil temperature at 10 cm.")
doc.add_heading("2.4 Soil temperature from Bishkek weather", 2)
P("The hourly air temperature of Bishkek is turned into soil temperature at each depth. Deeper soil changes more "
  "slowly: the daily swing almost disappears below about 30 cm, while the seasonal change reaches 60 cm. Sunshine "
  "adds extra warming near the surface.")
F("fig02_bishkek_climate.png", "Left: simulated soil temperature at 0–60 cm in a July week in Bishkek. Right: weekly mean irradiance.")
doc.add_heading("2.5 Impedance simulation with impedance.py", 2)
P("The sensor spectrum is computed with an electrical circuit that behaves like soil and electrodes, "
  "CPE_e – p(R∞ – p(R₁, CPE₁), C_g):")
B(["R∞ – p(R₁, CPE₁): the soil itself (Cole–Cole model);",
   "C_g: the capacitance of the soil, which depends on moisture (Topp [5]);",
   "CPE_e: the electrodes."])
P("The circuit parameters come from soil physics:")
B([("Pore water: ", "ions from mineral N (nitrate), soluble K and P plus the real salinity, diluted by moisture and corrected by +1.91 %/°C."),
   ("Archie's law [2]: ", "σ_bulk = σ_w·θ^1.8 + surface conduction proportional to CEC."),
   ("Polarisation: ", "the chargeability and time constant depend on clay, K, N and temperature."),
   ("Sensor model: ", "1 % noise on |Z|, 0.5° noise on phase, 12-bit ADC.")])
code('circ = CustomCircuit("CPE0-p(R0-p(R1,CPE1),C1)",\n'
     '                     initial_guess=[Qe, 0.8, R_inf, R1, Q1, alpha, Cg])\n'
     'Z = circ.predict(FREQS, use_initial=True)        # 16 frequencies, 100 Hz - 100 kHz')
F("fig03_spectra.png", "Simulated spectra. Mineral N, temperature and salinity all shift |Z|, but they change the phase curve differently.")
doc.add_heading("2.6 Algorithms", 2)
P("Deep kernel GP with sparse variational inference (DKL-SVGP). ").runs[0].bold = True
P("The model has two parts. First, a small neural network (99 → 64 → 32 → 8) turns the 99 inputs into 8 learned "
  "features. Second, a Gaussian process makes the prediction from these features [1]. Because the GP also gives a "
  "standard deviation σ, every prediction comes with an uncertainty, for example N = 1.5 ± 0.3 g/kg.")
P("An exact GP is too slow for thousands of samples, so a sparse variational GP is used [15]: 256 representative "
  "points, one GP per target, trained in mini-batches with GPyTorch.")
P("Baselines. ").runs[0].bold = True
P("Ridge regression (linear calibration, like simple commercial probes) and Random Forest (300 trees).")
P("Edge model. ").runs[0].bold = True
P("A small neural network (MLP 99 → 64 → 32 → 4, 8 548 parameters) is trained in PyTorch. After training its "
  "weights are converted from 32-bit floats to 8-bit integers (INT8) [14]. The model shrinks from 34 kB to 8.7 kB "
  "and fits easily into the ESP32-C3.")
doc.add_heading("2.7 Experimental design", 2)
B([("E1 – Random split: ", "80/20 by profile. No profile appears in both sets."),
   ("E2 – Condition shift: ", "60 % of the profiles are used for training, only in mild conditions. The other 40 % are tested only in hot (T₁₀ > 25 °C) or strongly saline (ECe > 8 dS/m, FAO) conditions."),
   ("E3 – Regional transfer: ", "train on Russia, Ukraine and Belarus; test on Central Asia and the Caucasus, the regions closest to Kyrgyzstan."),
   ("Feature sets: ", "EC-1k (|Z| at ~1 kHz only, like a classical EC probe), Z (96 spectral features), Z+T (spectrum + 3 temperatures)."),
   ("Frequency selection: ", "greedy forward selection of 6 of the 16 frequencies on a validation split."),
   ("Metrics: ", "R² and MAE per target; uncertainty coverage; model size; energy per measurement cycle (mJ).")])
doc.add_heading("2.8 Energy and solar simulation", 2)
P("The energy of one measurement is the sum of voltage × current × time over its steps: wake-up, impedance "
  "sweep, temperature reading, model and radio. The currents come from the datasheets. Between measurements the "
  "node sleeps and draws 25 µA. With pvlib [13] the Bishkek sunshine is turned into hourly power of a small panel "
  "facing south at 45°:")
B(["sunlight on the tilted panel;",
   "panel temperature;",
   "panel output;",
   "75 % charger efficiency."])
P("The battery state of charge is then simulated hour by hour over a typical year.")

# ------------------------------------------------------------------ 3. Implementation
doc.add_heading("3. Implementation / Simulation", 1)
P("The full pipeline is one Google Colab notebook, Soil_EdgeAI_Final_Colab.ipynb. It uses Python 3, pandas, "
  "scikit-learn, PyTorch, GPyTorch, pvlib and impedance.py. It runs top to bottom with Runtime → Run all "
  "(about 20 minutes on CPU) and downloads data, results, figures and the Wokwi project as a zip file.")
P("https://colab.research.google.com/drive/1QpzpEfAZBaVQ9MpzdnCbBX75WMZyxZzM?usp=sharing", "Colab link: ")
T(["Notebook section", "What it does", "Output"],
  [["1. WoSIS", "download CIS soil profiles, merge and interpolate to 10/30/60 cm", "data/raw/wosis"],
   ["2. PVGIS", "Bishkek weather → soil temperature", "data/raw/solar"],
   ["3. impedance.py", "simulate spectra; build the dataset", "cis_soil_impedance_dataset.csv"],
   ["4–6. Models", "Ridge, RF, DKL-SVGP, MLP → INT8; E1/E2/E3", "results/metrics.csv"],
   ["7. Results", "accuracy, RQ, uncertainty, INT8", "figures/*.png"],
   ["8. Frequencies", "greedy 16 → 6 selection, retrain", "metrics (6f+T)"],
   ["9. Energy", "mJ per cycle; pvlib year simulation", "results/energy.json"],
   ["10. Export", "INT8 weights + test vectors; pure-Python check", "wokwi/"]],
  "Structure of the final Colab notebook.", widths=[3.2, 8.0, 4.8])
doc.add_heading("3.1 Downloading WoSIS data", 2)
code('WFS = ("https://maps.isric.org/mapserv?map=/map/wosis_latest.map&SERVICE=WFS&VERSION=1.1.0"\n'
     '       "&REQUEST=GetFeature&TYPENAME=ms:wosis_latest_{}&BBOX=35,30,60,90,EPSG:4326&OUTPUTFORMAT=csv")\n'
     'W = {c: wosis_layer(c) for c in ["nitkjd", "phaq", "clay", "orgc", "cecph7", "elcosp"]}\n'
     'soil = W["nitkjd"].merge(W["phaq"], on="layer_id") ...   # filter: country_name in CIS')
doc.add_heading("3.2 Deep kernel GP with sparse variational inference (GPyTorch)", 2)
code("class DKLSVGP(gpytorch.models.ApproximateGP):\n"
     "    def __init__(self, d_in, n_tasks=4, n_ind=256, d_lat=8):\n"
     "        vs = IndependentMultitaskVariationalStrategy(\n"
     "                 VariationalStrategy(self, inducing, CholeskyVariationalDistribution(n_ind, ...)), n_tasks)\n"
     "        super().__init__(vs)\n"
     "        self.fe = nn.Sequential(nn.Linear(d_in, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(),\n"
     "                                nn.Linear(32, d_lat), nn.Tanh())            # deep kernel features\n"
     "        self.cov = ScaleKernel(RBFKernel(ard_num_dims=d_lat, batch_shape=[n_tasks]))\n"
     "    def __call__(self, x, **kw):\n"
     "        return super().__call__(self.fe(x), **kw)\n\n"
     "mll = gpytorch.mlls.VariationalELBO(lik, model, num_data=len(x))\n"
     "for xb, yb in loader:  opt.zero_grad(); (-mll(model(xb), yb)).backward(); opt.step()")
doc.add_heading("3.3 INT8 quantisation and MicroPython inference", 2)
code("s_w = max|W| / 127 ;  Wq = round(W / s_w)            # int8 weights\n"
     "bq  = round(b / (s_w · s_in))                         # int32 bias\n"
     "acc = Σ Wq·xq + bq                                    # int32 accumulate\n"
     "y   = ReLU(acc · s_w · s_in) ;  xq_next = round(y / s_out)")
P("The same integer arithmetic is written in pure Python (wokwi/edge_infer.py), so it runs unchanged in MicroPython. "
  "The notebook checks it against the NumPy reference.")
doc.add_heading("3.4 ESP32-C3 simulation in Wokwi", 2)
P("https://wokwi.com/projects/482856212907383809", "Project link: ")
P("The Wokwi project (folder wokwi/) contains the following parts:")
B(["an ESP32-C3-DevKitM-1;",
   "three DS18B20 sensors on GPIO4/5/6 for the 10, 30 and 60 cm depths;",
   "a potentiometer on GPIO2 that selects one of five held-out test samples;",
   "a status LED on GPIO7."])
P("Wokwi has no AD5940 model, so the 96 spectral values are replayed from the test set. The temperatures come "
  "from the simulated sensors. When the user changes a sensor temperature in the simulator, the on-chip prediction "
  "changes, because temperature is a model input. ESP-NOW also runs in the simulator: the 32-byte packet is sent "
  "and printed. Deep sleep is replaced by a 5-second pause so that the cycles can be watched.")
code("while True:\n"
     "    spec  = impedance_sweep(idx)            # AD5940 (replayed in simulation)\n"
     "    temps = read_temperatures()             # 3x DS18B20, one-wire\n"
     "    N, P, K, theta = edge_infer.predict(spec + temps)   # INT8 MLP on the chip\n"
     "    pkt = struct.pack('<7f2H', N, P, K, theta, *temps, t_meas, t_inf)   # 32 bytes\n"
     "    send(pkt)  ->  sleep(15 min)")
WOKWI_LOG = os.path.join(ROOT, "results", "wokwi_serial_log.txt")
if os.path.exists(WOKWI_LOG):
    P("Serial monitor of the Wokwi run for one cycle (https://wokwi.com/projects/482856212907383809). The millisecond values are simulated time, which runs slower than a real ESP32-C3:")
    code(open(WOKWI_LOG, encoding="utf-8").read().strip())

doc.add_heading("3.5 Real-time application: farmer dashboard", 2)
P("The dashboard (folder dashboard/, file index.html) shows how the system would be used in the field. It opens in "
  "any web browser and needs no installation or internet connection. It contains no pre-computed numbers: every "
  "value is computed in the browser at each step.")
P("One step of the dashboard equals one simulated hour (the speed can be set to 1, 4 or 12 hours per second):")
B(["the real Bishkek weather of that hour (PVGIS, July) gives the soil temperature at 10, 30 and 60 cm with the same equations as the notebook;",
   "the soil dries according to sun and heat, or is wetted by irrigation;",
   "the impedance spectrum of the selected WoSIS profile (16 frequencies × 3 depths) is computed with the same equivalent circuit, sensor noise and 12-bit ADC as in the notebook;",
   "the 96 spectral values and 3 temperatures go into the same INT8 network, with the same weights, as on the ESP32-C3 in Wokwi;",
   "the result is packed into the 32-byte ESP-NOW packet, and the gateway rules raise alerts."])
P("The JavaScript port was checked against Python: for three reference cases the features agree to 1e-14 and the "
  "INT8 predictions are identical.")
P("The screen contains:")
B([("Field selector: ", "ten real WoSIS profiles from Uzbekistan, Tajikistan, Georgia, Armenia, Azerbaijan, Russia and Ukraine."),
   ("Soil cross-section: ", "the probe with temperature and moisture at each depth."),
   ("Readings: ", "predicted N, P₂O₅, K₂O and moisture next to the laboratory value, with the class of GOST 26205-91."),
   ("Trends: ", "seven days of nitrogen (hourly values and 24-hour average) and moisture (predicted and true)."),
   ("Alerts: ", "irrigation needed, low N or K, hot topsoil, saline soil; after 12 hours of a dryness alert, drip irrigation is applied automatically."),
   ("Energy: ", "energy per cycle (88 mJ on the node against 894 mJ for cloud streaming) and the last packet."),
   ("Controls: ", "Irrigate 30 mm, Heatwave +8 °C and a salinity slider (0.2–15 dS/m).")])
F("fig15_dashboard.png", "Farmer dashboard: soil cross-section with the probe, live predictions on the node and the laboratory values.", 16)
F("fig16_dashboard_trends.png", "Dashboard: seven-day trends of nitrogen and moisture, alerts with automatic irrigation, and energy per cycle.", 16)

# ------------------------------------------------------------------ 4. Results
doc.add_heading("4. Results and Discussion", 1)
doc.add_heading("4.1 Accuracy on new soil profiles (E1)", 2)
rows = []
for m in MODELS:
    rows.append([m] + [f"{r('random','Z+T',m,t):.2f}" for t in TG] +
                [f"{r('random','Z+T',m,'N','MAE'):.2f}", f"{r('random','Z+T',m,'P','MAE'):.1f}",
                 f"{r('random','Z+T',m,'K','MAE'):.1f}", f"{r('random','Z+T',m,'moisture','MAE'):.3f}"])
T(["Model", "R² N", "R² P", "R² K", "R² θ", "MAE N g/kg", "MAE P mg/kg", "MAE K mg/kg", "MAE θ"], rows,
  "E1 random split by profile, features Z+T.", bold_row=2)
F("fig06_model_comparison.png", "R² per target and model for the three experiments (features Z+T).")
F("fig07_pred_vs_true.png", "DKL-SVGP predictions with ±2σ intervals on unseen profiles (E1).")
bN = best('random', 'N'); bK = best('random', 'K')
P(f"With the full spectrum, N, K and moisture are predicted well:")
B([("Nitrogen: ", f"best model {bN} (R² = {r('random','Z+T',bN,'N'):.2f}), then DKL-SVGP "
    f"({r('random','Z+T','DKL-GP','N'):.2f}). Both are better than Ridge ({r('random','Z+T','Ridge','N'):.2f}) and "
    f"Random Forest ({r('random','Z+T','RF','N'):.2f})."),
   ("Potassium: ", f"best R² = {r('random','Z+T',bK,'K'):.2f} ({bK})."),
   ("Moisture: ", f"almost perfect (R² ≥ {min(r('random','Z+T',m,'moisture') for m in MODELS):.2f} for all models)."),
   ("Phosphorus: ", "not predictable (R² near zero or negative). Phosphate barely changes the conductivity; "
    "commercial NPK sensors have the same problem [6].")])
P("Nitrogen does not go higher than about R² = 0.7, because the sensor sees only the mineral part of N, and this part "
  "is a varying share of total N.")
doc.add_heading("4.2 Research question: temperature and salinity compensation (E2)", 2)
rows = []
for fs, lab in [("EC-1k", "Single-frequency EC (1 kHz)"), ("Z", "Spectrum Z"), ("Z+T", "Spectrum + temperature")]:
    rows.append([lab] + [f"{r('shift', fs, m, 'N'):.2f}" for m in ["Ridge", "RF", "DKL-GP"]] +
                [f"{r('shift', fs, m, 'K'):.2f}" for m in ["Ridge", "RF", "DKL-GP"]])
T(["Features", "N Ridge", "N RF", "N DKL", "K Ridge", "K RF", "K DKL"], rows,
  "E2: R² on hot or strongly saline soils never seen in training.", widths=[4.6, 1.9, 1.9, 1.9, 1.9, 1.9, 1.9])
F("fig08_rq_compensation.png", "RQ experiment: R² for nitrogen on hot or saline test soils, by feature set and model.")
hot = {m: sub_r2('shift', m, lambda d: (d['T'] > 25) & (d['ece'] <= 8)) for m in MODELS[:4]}
sal = {m: sub_r2('shift', m, lambda d: d['ece'] > 8) for m in MODELS[:4]}
salK = {m: sub_r2('shift', m, lambda d: d['ece'] > 8, 2)[0] for m in MODELS[:4]}
T(["Test subset", "n", "Ridge", "RF", "DKL-SVGP", "MLP"],
  [["Hot only (T₁₀ > 25 °C)", hot['Ridge'][1]] + [f"{hot[m][0]:.2f}" for m in MODELS[:4]],
   ["Strongly saline (ECe > 8 dS/m)", sal['Ridge'][1]] + [f"{sal[m][0]:.2f}" for m in MODELS[:4]],
   ["K, strongly saline", sal['Ridge'][1]] + [f"{salK[m]:.2f}" for m in MODELS[:4]]],
  "E2 split into its two conditions: R² for nitrogen (rows 1–2) and potassium (row 3), features Z+T.",
  widths=[5.2, 1.3, 2.2, 2.2, 2.6, 2.2])
F("fig09_error_vs_conditions.png", "Nitrogen error as a function of soil temperature and salinity (E2).")
bestZ = max(["Ridge", "RF", "DKL-GP"], key=lambda m: r('shift', 'Z', m, 'N'))
P("What the experiment shows:")
B([("One frequency fails. ", f"With a single conductivity value, R² for N is negative for every model "
    f"(best {max(r('shift','EC-1k',m,'N') for m in ['Ridge','RF','DKL-GP']):.2f}). One number cannot separate "
    f"salt and temperature from nutrients."),
   ("The full spectrum works. ", f"K (R² up to {max(r('shift','Z+T',m,'K') for m in MODELS[:4]):.2f}) and moisture "
    f"(up to {max(M[(M.split=='shift') & (M.features!='EC-1k')].R2_moisture):.2f}) stay predictable in new conditions."),
   ("Temperature is compensated. ", f"On hot soils the DKL-SVGP is the best nitrogen model "
    f"(R² = {hot['DKL-GP'][0]:.2f}, Ridge {hot['Ridge'][0]:.2f}, RF {hot['RF'][0]:.2f})."),
   ("Strong salt is not compensated. ", f"Above 8 dS/m the salt signal is much stronger than the nitrate signal, "
    f"and every model loses N (R² {min(v[0] for v in sal.values()):.2f}–{max(v[0] for v in sal.values()):.2f})."),
   ("Extra temperature inputs did not help the DKL-SVGP here. ", f"The spectrum alone gives R² = "
    f"{r('shift','Z','DKL-GP','N'):.2f}, with temperatures only {r('shift','Z+T','DKL-GP','N'):.2f}. The training "
    f"set had no hot soils, so the model could not learn how temperature acts at high values. The spectrum itself "
    f"already carries the temperature information.")])
doc.add_heading("4.3 Regional transfer to Central Asia and the Caucasus (E3)", 2)
rows = [[m] + [f"{r('region','Z+T',m,t):.2f}" for t in TG] + [f"{r('region','Z+T',m,'N','MAE'):.2f}"] for m in MODELS]
T(["Model", "R² N", "R² P", "R² K", "R² θ", "MAE N"], rows,
  "E3: trained on Russia, Ukraine and Belarus; tested on Uzbekistan, Tajikistan, Georgia, Armenia and Azerbaijan.", bold_row=2)
P(f"Models trained on East-European soils also work on southern CIS soils. For nitrogen the neural models are "
  f"clearly better: DKL-SVGP R² = {r('region','Z+T','DKL-GP','N'):.2f} and MLP {r('region','Z+T','MLP-FP32','N'):.2f}, "
  f"against {r('region','Z+T','Ridge','N'):.2f} for Ridge and {r('region','Z+T','RF','N'):.2f} for RF. This is "
  f"good news for Kyrgyzstan, but local soil samples are still needed for calibration (Section 5).")
doc.add_heading("4.4 Uncertainty of the DKL-SVGP", 2)
F("fig10_uncertainty.png", "Left: share of nitrogen errors inside ±kσ (dashed = ideal). Right: absolute error vs predicted σ.")
P(f"A ±2σ interval should contain 95 % of the errors. For nitrogen it contains only "
  f"{UNC['random']['coverage']*100:.0f} % (E1), {UNC['shift']['coverage']*100:.0f} % (E2) and "
  f"{UNC['region']['coverage']*100:.0f} % (E3). So the model is too confident: σ is too small, and it matches the "
  f"real error only weakly (r = {UNC['random']['corr']:.2f}–{max(v['corr'] for v in UNC.values()):.2f}). This is a "
  f"known effect of the sparse GP [15]. Before σ is used in practice, it must be recalibrated on validation data.")
doc.add_heading("4.5 Frequency selection: 16 → 6 frequencies", 2)
F("fig11_frequency_selection.png", "Greedy frequency selection (left) and accuracy with 16 vs 6 frequencies (right).")
P(f"The selection keeps {', '.join(str(f) for f in FREQ_SEL[:-1])} and {FREQ_SEL[-1]} Hz: low frequencies "
  f"show the electrodes and polarisation, high frequencies the bulk conductivity. With these 6 frequencies the mean "
  f"R² is {r('random','6f+T','DKL-GP'):.2f} (DKL-SVGP) and {r('random','6f+T','MLP-INT8'):.2f} (MLP-INT8), against "
  f"{r('random','Z+T','DKL-GP'):.2f} and {r('random','Z+T','MLP-INT8'):.2f} with all 16. So accuracy does not drop, "
  f"while the sweep takes 62 % less time and energy.")
doc.add_heading("4.6 Edge model and quantisation", 2)
F("fig12_quantization.png", "R² of DKL-SVGP, FP32 MLP and INT8 MLP on E1.", 12)
P(f"INT8 makes the model 4 times smaller (34 kB → 8.7 kB) and changes R² by at most {dq:.3f}. The MicroPython code "
  f"in Wokwi gives exactly the same result as the Python reference. The MLP is as accurate as the DKL-SVGP, so the "
  f"design is: the INT8 MLP runs on the node, and the DKL-SVGP on the gateway adds the uncertainty.")
doc.add_heading("4.7 Energy per measurement cycle and a year of solar operation in Bishkek", 2)
rows = []
for k in SC:
    v = E[k]
    rows.append([k, f"{v['total_mJ']:.0f}", f"{v['active_s']:.2f}", f"{v['J_per_day']:.0f}",
                 f"{v['min_panel_W']*1000:.0f} mW"])
T(["Scenario", "mJ / cycle", "Active s", "J / day (incl. sleep)", "Min. panel for 24/7"], rows,
  "Energy per measurement cycle (15-min period) and minimum panel size from the hourly simulation (Bishkek, typical year).",
  widths=[5.0, 2.2, 2.0, 3.4, 3.4])
F("fig14_energy_cycle.png", "Energy per measurement cycle by phase.")
F("fig13_solar_year.png", "Left: battery state of charge over a typical Bishkek year with a 10 mW panel. Right: hours with an empty battery vs panel size.")
P("Where the energy goes:")
B([("Radio is the biggest cost. ", f"Sending raw spectra to the cloud over Wi-Fi needs {EC['total_mJ']:.0f} mJ per "
    f"cycle. Running the model on the node and sending only 32 bytes over ESP-NOW needs {EE['total_mJ']:.0f} mJ "
    f"(−{(1 - EE['total_mJ'] / EC['total_mJ']) * 100:.0f} %), and {E6['total_mJ']:.0f} mJ with 6 frequencies "
    f"(−{(1 - E6['total_mJ'] / EC['total_mJ']) * 100:.0f} %)."),
   ("The model itself is cheap: ", "less than 1 mJ per prediction."),
   ("Solar power is enough: ", f"a 1 W panel in Bishkek gives {E['_pv']['annual_kWh_per_W']:.2f} kWh per year and "
    f"{E['_pv']['dec_Wh_per_day_per_W']:.1f} Wh per day even in December. In the hourly simulation the edge node runs "
    f"all year on about {EE['min_panel_W']*1000:.0f} mW, cloud streaming needs about {EC['min_panel_W']*1000:.0f} mW. "
    f"A normal small panel (0.3–0.5 W) leaves a large margin for dust, snow and cloudy weeks."),
   ("Next saving: ", "the sleep current (25 µA, about 87 mJ per 15 minutes) now costs as much as a whole measurement, "
    "so a regulator with lower standby current is the next step.")])
doc.add_heading("4.8 Simulation of the edge device in Wokwi", 2)
P("In the Wokwi ESP32-C3 simulation the firmware does the following:")
B(["reads the three simulated DS18B20 sensors;",
   "runs the INT8 network in MicroPython;",
   "prints N, P₂O₅, K₂O and moisture next to the true laboratory values of the held-out sample;",
   "sends the 32-byte packet over ESP-NOW and prints it."])
P("Two interactions show how the edge model behaves:")
B(["changing the potentiometer selects another soil sample;",
   "changing a sensor temperature changes the prediction."])
P("This demonstrates the complete edge pipeline without hardware. Simulated time is not equal to real ESP32-C3 "
  "execution time, so the inference time is taken from the datasheet-based estimate (about 8 500 multiply-accumulate "
  "operations, a few milliseconds in native code).")
doc.add_heading("4.9 Real-time application in the dashboard", 2)
P("The dashboard shows the results of the experiments as a farmer would see them:")
B([("Normal conditions: ", "for the Georgian profile the 24-hour average of the predicted nitrogen stays within about ±0.2 g/kg of the laboratory value (1.57 g/kg). Single hourly values are noisier, so the dashboard reports the daily average."),
   ("Heatwave (+8 °C): ", "the topsoil reaches about 39 °C, well above the hottest training sample (30.7 °C at 10 cm). Over 14 simulated days the mean error of the daily nitrogen average grows from 0.11 to 0.37 g/kg. The prediction stays in the right range, but the compensation is only partial, in line with R² ≈ 0.6 on hot soils in E2."),
   ("Salinity above 8 dS/m: ", "the dashboard marks the nitrogen reading as unreliable instead of trusting it. For a single profile the value can still be close, but across all saline test soils in E2 the nitrogen R² falls to 0.15–0.29, so the gateway rule is based on the experiment, not on one reading."),
   ("Irrigation: ", "the predicted moisture follows the true moisture after each irrigation (see the trend figure in Section 3.5).")])
P("In a real installation the same screen would receive the 32-byte packets from the field nodes through the gateway "
  "instead of computing the spectra itself.")
doc.add_heading("4.10 Answer to the research question", 2)
P("Yes for temperature and moderate salinity; no for strongly saline soils. ").runs[0].bold = True
B([("A single conductivity value fails ", "on hot or salty soils for every target."),
   ("The full spectrum is the key. ", "With 16 frequencies at 3 depths, K and moisture stay accurate and temperature "
    "is compensated."),
   ("Deep kernel regression uses this best. ", f"On unseen hot or salty soils the DKL-SVGP predicts N with "
    f"R² = {r('shift','Z','DKL-GP','N'):.2f}, about twice as well as Ridge and Random Forest; on hot soils it is the "
    f"best model (R² = {hot['DKL-GP'][0]:.2f}). It also transfers best to Central Asian soils."),
   ("But: ", "a small MLP is almost as good; above about 8 dS/m no model recovers nitrogen; the GP uncertainty is "
    "too optimistic and must be recalibrated; phosphorus cannot be measured by impedance.")])
doc.add_heading("4.11 Limitations", 2)
B(["Impedance spectra are simulated (impedance.py with physics-based parameters), not measured; R² on real fields will be lower.",
   "P₂O₅ and K₂O are semi-synthetic (pedotransfer rules calibrated to GOST classes), because WoSIS has almost no plant-available P or K for the CIS.",
   "WoSIS contains almost no profiles from Kyrgyzstan; Central Asian soils are represented by fewer than ten profiles from Uzbekistan and Tajikistan.",
   "Measured salinity values in WoSIS come mostly from saline-soil surveys, so the dataset is saltier than typical arable land.",
   "Wokwi has no AD5940 model (spectra are replayed), and its timing is not real-time; energy values come from datasheets, not from measurement.",
   "The dashboard computes the spectra itself and uses a simple soil-drying rule; it is a demonstration of the application, not a connection to real nodes."])

# ------------------------------------------------------------------ 5. Conclusion
doc.add_heading("5. Conclusion", 1)
P(f"The project delivers a complete, reproducible pipeline for a solar-powered edge-AI soil node:")
B([f"real soil data of {N_PROF} CIS profiles;",
   "Bishkek weather and solar data;",
   "an equivalent-circuit impedance simulator;",
   "deep kernel GP and quantised MLP models;",
   "a year-long solar energy simulation;",
   "firmware that runs on a simulated ESP32-C3 in Wokwi;",
   "a farmer dashboard that runs the same INT8 model in real time and turns predictions into alerts."])
P("Main findings:")
B([("Prediction: ", f"N, K and moisture can be predicted from 3-depth impedance spectra (E1 R² ≈ "
   f"{r('random','Z+T',bN,'N'):.2f} / {r('random','Z+T',bK,'K'):.2f} / {r('random','Z+T','MLP-FP32','moisture'):.2f}); P cannot."),
   ("Compensation: ", "the full spectrum compensates temperature and moderate salinity, while a single frequency fails. Strong salinity (> 8 dS/m) remains unsolved for N."),
   ("DKL vs baselines: ", f"under condition shift the DKL-SVGP predicts N about twice as well as Ridge and RF (R² {r('shift','Z','DKL-GP','N'):.2f} vs {r('shift','Z','Ridge','N'):.2f}/{r('shift','Z','RF','N'):.2f}); a small MLP is about as accurate. The GP uncertainty needs recalibration."),
   ("Edge: ", f"an 8.7 kB INT8 model with 6 frequencies needs {E6['total_mJ']:.0f} mJ per cycle, {EC['total_mJ']/E6['total_mJ']:.0f}× less than cloud streaming; in Bishkek a panel of only about 2 mW is enough in the simulation, so a standard 0.3–0.5 W panel leaves a large margin.")])
T(["Future work", "Expected outcome"],
  [["Build the probe (AD5940 + CD4051) and collect 40–60 soil samples near Bishkek with laboratory analysis (Machigin P₂O₅/K₂O, N)", "real local calibration; fine-tune the models"],
   ["Recalibrate the GP σ on a validation set; try more inducing points", "reliable uncertainty for smart lab sampling"],
   ["Add an EC-based salinity correction or a salinity output", "N estimates on saline soils"],
   ["Measure energy with an INA219; test the firmware on a real ESP32-C3", "measured mJ per cycle"],
   ["Deploy through Edge Impulse / TFLite Micro", "faster inference than pure MicroPython"]],
  "Future work.", widths=[10, 6])

# ------------------------------------------------------------------ 6. References
doc.add_heading("6. References", 1)
refs = [
 "A. G. Wilson, Z. Hu, R. Salakhutdinov, E. P. Xing, “Deep Kernel Learning,” Proc. AISTATS, 2016.",
 "G. E. Archie, “The electrical resistivity log as an aid in determining some reservoir characteristics,” Trans. AIME, 146, 1942.",
 "K. S. Cole, R. H. Cole, “Dispersion and absorption in dielectrics,” J. Chem. Phys., 9, 1941.",
 "A. Revil, N. Florsch, “Determination of permeability from spectral induced polarization in granular media,” Geophys. J. Int., 181, 2010.",
 "G. C. Topp, J. L. Davis, A. P. Annan, “Electromagnetic determination of soil water content,” Water Resour. Res., 16(3), 1980.",
 "CGIAR, “Evaluation of low-cost NPK soil sensors,” CGSpace report, 2023. https://cgspace.cgiar.org",
 "N. H. Batjes, E. Calisto, L. M. de Sousa, “Providing quality-assessed and standardised soil data to support global mapping and modelling (WoSIS snapshot 2023),” Earth Syst. Sci. Data, 16, 2024. Data: ISRIC WoSIS-latest, https://www.isric.org/explore/wosis",
 "P. Warden, D. Situnayake, TinyML, O’Reilly, 2019.",
 "European Commission JRC, Photovoltaic Geographical Information System (PVGIS) v5.3, typical meteorological year, https://re.jrc.ec.europa.eu/pvg_tools/",
 "M. D. Murbach, B. Gerwe, N. Dawson-Elli, L. Tsui, “impedance.py: A Python package for electrochemical impedance analysis,” J. Open Source Softw., 5(52), 2349, 2020.",
 "GOST 26205-91, “Soils. Determination of mobile compounds of phosphorus and potassium by Machigin method modified by CINAO.”",
 "Wokwi – online electronics simulator (ESP32-C3, MicroPython), https://wokwi.com",
 "W. F. Holmgren, C. W. Hansen, M. A. Mikofski, “pvlib python: a python package for modeling solar energy systems,” J. Open Source Softw., 3(29), 884, 2018.",
 "B. Jacob et al., “Quantization and training of neural networks for efficient integer-arithmetic-only inference,” CVPR, 2018.",
 "J. Hensman, A. Matthews, Z. Ghahramani, “Scalable variational Gaussian process classification,” AISTATS, 2015; J. Gardner et al., “GPyTorch,” NeurIPS, 2018.",
 "J. D. Rhoades et al., “Soil electrical conductivity and soil salinity,” Soil Sci. Soc. Am. J., 53, 1989; FAO, “Handbook for saline soil management,” 2018.",
 "Analog Devices, AD5940 datasheet; Espressif, ESP32-C3 datasheet; Maxim, DS18B20 datasheet.",
]
for i, ref in enumerate(refs, 1):
    p = doc.add_paragraph(f"[{i}] {ref}"); p.paragraph_format.left_indent = Cm(0.8)
    p.paragraph_format.first_line_indent = Cm(-0.8); p.runs[0].font.size = Pt(10)

doc.add_heading("Appendix A – Source code and data", 1)
B([("Google Colab notebook: ", "https://colab.research.google.com/drive/1QpzpEfAZBaVQ9MpzdnCbBX75WMZyxZzM?usp=sharing"),
   ("Wokwi simulation: ", "https://wokwi.com/projects/482856212907383809"),
   ("Soil_EdgeAI_Final_Colab.ipynb – ", "complete simulation; runs in Google Colab with Run all."),
   ("dashboard/ – ", "farmer dashboard: index.html (open in a browser), core.js (simulator and INT8 model in JavaScript), template.html, build_dashboard.py, data.json."),
   ("wokwi/ – ", "Wokwi project: diagram.json, main.py, edge_infer.py, model_weights.py, test_vectors.py, README with steps."),
   ("data/ – ", "raw WoSIS and PVGIS downloads, processed dataset cis_soil_impedance_dataset.csv."),
   ("results/ and figures/ – ", "metrics, predictions, energy and uncertainty results, all figures.")])

for s in doc.sections:
    p = s.footer.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    for tag, txt in [("begin", None), (None, "PAGE"), ("end", None)]:
        if tag:
            el = OxmlElement("w:fldChar"); el.set(qn("w:fldCharType"), tag)
        else:
            el = OxmlElement("w:instrText"); el.set(qn("xml:space"), "preserve"); el.text = txt
        run._r.append(el)

out = os.path.join(ROOT, "report", "Final_Report_Sharipova_SoilEdgeAI.docx")
doc.save(out)
print("saved", out)
