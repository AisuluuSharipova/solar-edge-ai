# Solar-Powered Edge-AI Soil Nutrient and Moisture Prediction using Multi-Depth Impedance Spectroscopy

Aisuluu Sharipova · Precision Agriculture & Environmental Sensing · Final project (site: Bishkek, Kyrgyzstan)

**Research question:** Can deep kernel regression compensate for soil temperature and salinity variations in impedance spectrum analysis?

A small solar-powered soil node measures the electrical impedance of the soil at 10, 30 and 60 cm and 16 frequencies.
A neural network running on an ESP32-C3 predicts nitrogen (N), phosphorus (P₂O₅), potassium (K₂O) and moisture.
Lab soil tests are slow and expensive, and cheap single-value NPK sensors are fooled by temperature and salt;
the multi-frequency spectrum lets the model separate nutrients from these effects.

## Links
* Google Colab notebook: https://colab.research.google.com/drive/1QpzpEfAZBaVQ9MpzdnCbBX75WMZyxZzM?usp=sharing
* Wokwi ESP32-C3 simulation: https://wokwi.com/projects/482856212907383809
* Farmer dashboard: open `dashboard/index.html` in any web browser (no installation, works offline)

## Main results
| | Result |
|---|---|
| Accuracy on new soil profiles (E1) | R² ≈ 0.69 for N, 0.85 for K, 0.95 for moisture; P is not predictable |
| Hot or saline soils never seen in training (E2) | DKL-SVGP N R² = 0.54 vs 0.24 (Ridge) and 0.29 (Random Forest); a single frequency fails |
| Transfer to Central Asia and the Caucasus (E3) | DKL-SVGP N R² = 0.70 vs 0.55 for Ridge / RF |
| Edge model | INT8 MLP, 8.7 kB, R² loss ≤ 0.02, runs in MicroPython on the ESP32-C3 |
| Energy per measurement | 88 mJ on the node vs 894 mJ for cloud streaming (−90 %); a ~2 mW panel is enough in Bishkek |

**Answer to the RQ:** yes for temperature and moderate salinity; no for strongly saline soils (> 8 dS/m).
The GP uncertainty is too optimistic and needs recalibration.

## Models
* **Ridge** and **Random Forest**: baselines (simple calibration and classical machine learning).
* **DKL-SVGP** (GPyTorch): a neural network turns the 99 inputs into 8 features, and a sparse variational Gaussian
  process (256 inducing points) predicts from them with an uncertainty. Main model, runs on the gateway.
* **MLP 99-64-32-4** (PyTorch), quantised to **INT8** after training: runs on the ESP32-C3.

Inputs: 96 spectral values (3 depths × 16 frequencies × log|Z| and phase) + 3 soil temperatures.
Outputs: N (g/kg), P₂O₅ (mg/kg), K₂O (mg/kg), volumetric moisture.

## Data
No public dataset combines soil impedance spectra with NPK lab values, so the dataset was built from open data and simulators:
* **ISRIC WoSIS**: 382 real soil profiles from 8 CIS countries (N, pH, clay, organic C, CEC, salinity).
* **PVGIS**: typical-year hourly weather of Bishkek (42.87° N, 74.59° E), used for soil temperature and solar energy.
* **impedance.py**: equivalent-circuit model of the probe (Archie's law, Cole–Cole polarisation, Topp's equation,
  +1.9 %/°C temperature correction, sensor noise and 12-bit ADC).
* P₂O₅ and K₂O are semi-synthetic: pedotransfer rules calibrated to the GOST 26205-91 (Machigin) classes.

Result: `data/processed/cis_soil_impedance_dataset.csv`, 3 056 samples.

## How to run
1. **Notebook:** open `Soil_EdgeAI_Final_Colab.ipynb` in Google Colab and choose `Runtime → Run all`
   (about 20 minutes on CPU). It downloads WoSIS and PVGIS data, builds the dataset, trains all models,
   runs experiments E1–E3 and the 16 → 6 frequency selection, simulates a solar year with pvlib and exports the Wokwi project.
2. **Wokwi:** open the link above and press ▶, or follow `wokwi/README.md` to build the project yourself.
3. **Dashboard:** double-click `dashboard/index.html`. After changing `template.html` or `core.js`,
   rebuild it with `python dashboard/build_dashboard.py`.
4. **Locally:** `pip install -r requirements.txt`.

## Files
```
Soil_EdgeAI_Final_Colab.ipynb     final notebook (main code, executed, with outputs)
wokwi/                            ESP32-C3 firmware: diagram.json, main.py, edge_infer.py, model_weights.py, test_vectors.py
dashboard/                        farmer dashboard: index.html, core.js (simulator + INT8 model in JavaScript), data.json
data/processed/                   final dataset cis_soil_impedance_dataset.csv
data/raw/solar/                   PVGIS weather of Bishkek (WoSIS raw files are downloaded by the notebook)
results/                          metrics.csv, predictions.pkl, energy.json, uncertainty.json, summary.json, Wokwi log
figures/                          final figures; figures/midterm/ = mid-term figures
report/                           final report (.docx)
presentation/                     final presentation (.pptx)
tools/                            notebook source and scripts that build the report and slides
Soil_EdgeAI_MidTerm_Colab.ipynb   mid-term version, micropython/ = mid-term firmware
```

## Limitations
* Impedance spectra are simulated, not measured; accuracy on real fields will be lower.
* P₂O₅ and K₂O are semi-synthetic; WoSIS has almost no profiles from Kyrgyzstan.
* Wokwi has no AD5940 model, so spectra are replayed from the test set.
* Next step: build the real probe and calibrate on 40–60 lab-analysed soil samples near Bishkek.

## Data sources and licences
* ISRIC WoSIS-latest: Batjes, Calisto & de Sousa (2024), Earth Syst. Sci. Data 16. https://www.isric.org/explore/wosis
* PVGIS 5.3, EU Joint Research Centre. https://re.jrc.ec.europa.eu/pvg_tools/
* impedance.py: Murbach et al. (2020), JOSS 5(52). https://impedancepy.readthedocs.io
