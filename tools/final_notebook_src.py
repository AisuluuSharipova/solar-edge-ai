# %% [markdown]
# # Solar-Powered Edge-AI Soil Nutrient & Moisture Prediction
# ### using Multi-Depth Impedance Spectroscopy — **Final project notebook**
#
# **Student:** Aisuluu Sharipova · **Track:** Precision Agriculture & Environmental Sensing · **Site:** Bishkek, Kyrgyzstan
#
# **Research question:** *Can deep kernel regression compensate for soil temperature and salinity variations in impedance spectrum analysis?*
#
# **Run in Google Colab:** `Runtime → Run all` (≈ 15–20 min on CPU). At the end a zip with all results and the Wokwi project is downloaded.
#
# | Step | What happens | Tool / simulator |
# |---|---|---|
# | 1 | Real soil profiles from CIS countries (N, pH, clay, organic C, CEC, salinity by depth) | **ISRIC WoSIS** |
# | 2 | Real Bishkek weather → soil temperature at 10 / 30 / 60 cm | **PVGIS** (EU JRC) |
# | 3 | Impedance spectra of the 3-depth probe from equivalent circuits | **impedance.py** |
# | 4 | Models: Ridge, Random Forest, **Deep Kernel GP (sparse variational)**, **MLP → INT8** | scikit-learn, **GPyTorch**, **PyTorch** |
# | 5 | Experiments: random split, hot/saline soils, **regional transfer to Central Asia & Caucasus** | |
# | 6 | Frequency selection 16 → 6 | |
# | 7 | Energy per cycle and a full-year solar/battery simulation for Bishkek | **pvlib** + PVGIS |
# | 8 | Export INT8 model + firmware for the ESP32-C3 simulator | **Wokwi** |

# %%
# Setup (Colab already has PyTorch, scikit-learn, pandas)
import sys, os
if "google.colab" in sys.modules:
    !pip install -q gpytorch pvlib impedance

import io, json, pickle, time, zipfile, warnings, urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch, torch.nn as nn
import gpytorch, pvlib
from impedance.models.circuits import CustomCircuit
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit
warnings.filterwarnings("ignore")
torch.set_num_threads(max(1, os.cpu_count() or 1))

for d in ["data/raw/wosis", "data/raw/solar", "data/processed", "results", "figures", "wokwi"]:
    os.makedirs(d, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3})
def savefig(name):
    plt.tight_layout(); plt.savefig(f"figures/{name}", dpi=170, bbox_inches="tight"); plt.show()

BISHKEK = dict(lat=42.87, lon=74.59, alt=766)
TARGETS = ["N", "P", "K", "moisture"]
UNIT = {"N": "g/kg", "P": "mg/kg P₂O₅", "K": "mg/kg K₂O", "moisture": "m³/m³"}
COL = {"Ridge": "#9aa5b1", "RF": "#e0a040", "DKL-GP": "#1f5fa8", "MLP-FP32": "#3aa57a", "MLP-INT8": "#a5d6a7"}
RNG = np.random.default_rng(42)
print("torch", torch.__version__, "| gpytorch", gpytorch.__version__, "| pvlib", pvlib.__version__)

# %% [markdown]
# ## 0. System model
# Probe with electrode pairs and DS18B20 temperature sensors at **10, 30, 60 cm** → AD5940 impedance analyser
# (16 frequencies, 100 Hz–100 kHz) → **ESP32-C3** runs an INT8 neural network → 32-byte radio packet → gateway.
# A small solar panel and an 18650 cell power the node; it sleeps between 15-minute measurements.

# %%
from matplotlib.patches import FancyBboxPatch
fig, ax = plt.subplots(figsize=(13, 4.2)); ax.axis("off"); ax.set_xlim(0, 13); ax.set_ylim(0, 4.2)
def box(x, y, w, h, text, col):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=col, ec="#333", lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9)
def arrow(x1, y1, x2, y2):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", lw=1.5))
box(0.1, 2.6, 2.2, 1.3, "Multi-depth probe\n10 / 30 / 60 cm\nelectrodes\n+ 3× DS18B20", "#d6eaf8")
box(2.8, 2.6, 2.0, 1.3, "CD4051 mux\n+ AD5940 AFE\n100 Hz–100 kHz", "#d6eaf8")
box(5.3, 2.6, 2.4, 1.3, "ESP32-C3 (RISC-V)\nMicroPython\nINT8 MLP", "#d5f5e3")
box(8.2, 2.6, 2.0, 1.3, "ESP-NOW radio\n32-byte packet\nN, P, K, θ, T", "#fdebd0")
box(10.7, 2.6, 2.2, 1.3, "Gateway\nSVGP deep-kernel GP\n(uncertainty), dashboard", "#fadbd8")
box(5.3, 0.4, 2.4, 1.3, "Solar panel + charger\n18650 Li-ion 2600 mAh\nsleep ≈ 25 µA", "#fcf3cf")
box(0.1, 0.4, 4.7, 1.3, "This notebook: WoSIS + PVGIS +\nimpedance.py → dataset → models\n→ INT8 export → Wokwi simulator", "#e8daef")
for a in [(2.3, 3.25, 2.8, 3.25), (4.8, 3.25, 5.3, 3.25), (7.7, 3.25, 8.2, 3.25), (10.2, 3.25, 10.7, 3.25),
          (6.5, 1.7, 6.5, 2.6), (2.45, 1.75, 5.3, 2.75)]:
    arrow(*a)
ax.text(3.55, 2.05, "deploy INT8 model", fontsize=8, rotation=20, color="#555")
ax.set_title("System model: solar-powered edge-AI soil node (Bishkek)", fontsize=12)
savefig("fig01_architecture.png")

# %% [markdown]
# ## 1. Real soil data from CIS countries — ISRIC WoSIS
# **Source:** WoSIS-latest, ISRIC World Soil Information Service — standardised soil profile data
# (Batjes, Calisto & de Sousa 2024, licence CC-BY / CC-BY-NC). Docs: https://docs.isric.org/globaldata/wosis/
#
# We download the WFS layers for the region 30–90° E, 35–60° N and keep profiles from **CIS countries**
# (Russia, Ukraine, Belarus, Georgia, Armenia, Azerbaijan, Uzbekistan, Tajikistan, Kazakhstan, Kyrgyzstan).
#
# | WoSIS code | Property | Unit | Used as |
# |---|---|---|---|
# | NITKJD | total nitrogen | g/kg | **target N (real)** |
# | PHAQ | pH in water | – | input to P model |
# | CLAY | clay | % | physics + K model |
# | ORGC | organic carbon | g/kg | physics + P model |
# | CECPH7 | cation exchange capacity | cmol/kg | surface conduction + K model |
# | ELCOSP | EC of saturated paste (salinity) | dS/m | **real salinity distribution** |
#
# **Honest limitation:** WoSIS has almost no plant-available P for the CIS (23 Olsen-P values, all Georgia) and no
# exchangeable K yet. P and K are therefore generated from soil properties with pedotransfer rules and calibrated to
# the official Russian/CIS agrochemical classes (Machigin method, GOST 26205-91: P₂O₅ 10–60 mg/kg, K₂O 100–600 mg/kg).

# %%
WFS = ("https://maps.isric.org/mapserv?map=/map/wosis_latest.map&SERVICE=WFS&VERSION=1.1.0&REQUEST=GetFeature"
       "&TYPENAME=ms:wosis_latest_{}&SRSNAME=EPSG:4326&BBOX=35,30,60,90,EPSG:4326&OUTPUTFORMAT=csv")
LAYERS = ["nitkjd", "phaq", "clay", "orgc", "cecph7", "elcosp"]
CIS = ["Russian Federation", "Ukraine", "Belarus", "Georgia", "Armenia", "Azerbaijan", "Uzbekistan",
       "Tajikistan", "Kazakhstan", "Kyrgyzstan", "Turkmenistan", "Moldova"]
def wosis_layer(code):
    path = f"data/raw/wosis/wosis_latest_{code}.csv"
    if not os.path.exists(path):
        raw = urllib.request.urlopen(WFS.format(code), timeout=600).read()
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            open(path, "wb").write(z.read(f"wosis_latest_{code}.csv"))
    d = pd.read_csv(path, low_memory=False)
    return d[d.country_name.isin(CIS)]

W = {c: wosis_layer(c) for c in LAYERS}
cols = ["profile_id", "layer_id", "country_name", "X", "Y", "upper_depth", "lower_depth"]
soil = W["nitkjd"][cols + ["value_avg"]].rename(columns={"value_avg": "N_tot"})
for c, name in [("phaq", "pH"), ("clay", "clay"), ("orgc", "OC")]:
    soil = soil.merge(W[c][["layer_id", "value_avg"]].rename(columns={"value_avg": name}), on="layer_id")
for c, name in [("cecph7", "CEC"), ("elcosp", "ECe")]:
    soil = soil.merge(W[c][["layer_id", "value_avg"]].rename(columns={"value_avg": name}), on="layer_id", how="left")
soil = soil[(soil.OC < 120) & (soil.N_tot < 12)]          # drop peat / organic horizons
print("layers:", len(soil), "| profiles:", soil.profile_id.nunique())
print(soil.groupby("country_name").profile_id.nunique().sort_values(ascending=False).to_string())

# %%
# Interpolate every profile to the probe depths 10 / 30 / 60 cm
DEPTHS = [10, 30, 60]
PROPS = ["N_tot", "pH", "clay", "OC", "CEC", "ECe"]
prof = []
for pid, g in soil.groupby("profile_id"):
    g = g.sort_values("upper_depth")
    mid = ((g.upper_depth + g.lower_depth) / 2).values
    if g.upper_depth.min() > 10 or g.lower_depth.max() < 40:
        continue
    rec = {"profile_id": pid, "country": g.country_name.iloc[0], "lon": g.X.iloc[0], "lat": g.Y.iloc[0]}
    for p in PROPS:
        v = g[p].values.astype(float); ok = ~np.isnan(v)
        for d in DEPTHS:
            rec[f"{p}_{d}"] = np.interp(d, mid[ok], v[ok]) if ok.sum() else np.nan
    prof.append(rec)
prof = pd.DataFrame(prof)
# fill missing CEC with a clay/OC pedotransfer fitted on the profiles that have it
m = prof["CEC_10"].notna()
for d in DEPTHS:
    X_ = np.c_[prof[f"clay_{d}"], prof[f"OC_{d}"]]
    ok = prof[f"CEC_{d}"].notna()
    coef = np.linalg.lstsq(np.c_[np.ones(ok.sum()), X_[ok]], prof.loc[ok, f"CEC_{d}"], rcond=None)[0]
    prof.loc[~ok, f"CEC_{d}"] = np.c_[np.ones((~ok).sum()), X_[~ok]] @ coef
ECE_REAL = soil.ECe.dropna().values                    # real CIS salinity values (dS/m)
print("profiles with 10/30/60 cm data:", len(prof), "| real ECe values:", len(ECE_REAL))
prof.groupby("country").size().sort_values(ascending=False)

# %% [markdown]
# ## 2. Bishkek weather → soil temperature (PVGIS)
# **Source:** PVGIS typical meteorological year for Bishkek (42.87° N, 74.59° E, 766 m), EU Joint Research Centre,
# https://re.jrc.ec.europa.eu/pvg_tools/ (ERA5 reanalysis). Hourly air temperature and solar irradiance.
#
# Soil temperature at depth *z* is simulated with the classic heat-conduction solution: the annual and daily waves
# are damped by `exp(-z/D)` and delayed by `z/D` (damping depth D ≈ 12 cm daily, 2 m annual).

# %%
tmy_path = "data/raw/solar/pvgis_tmy_bishkek.csv"
if not os.path.exists(tmy_path):
    url = f"https://re.jrc.ec.europa.eu/api/v5_3/tmy?lat={BISHKEK['lat']}&lon={BISHKEK['lon']}&outputformat=csv"
    open(tmy_path, "wb").write(urllib.request.urlopen(url, timeout=120).read())
tmy = pvlib.iotools.read_pvgis_tmy(tmy_path, map_variables=True)[0]
tmy.index = pd.date_range("2025-01-01", periods=len(tmy), freq="h", tz="UTC")   # one typical year
Ta = tmy["temp_air"].values
t_h = np.arange(len(Ta))
Tmean = Ta.mean(); A_year = (Ta.max() - Ta.min()) / 2 * 0.8
day_mean = pd.Series(Ta).rolling(24, center=True, min_periods=1).mean().values
def soil_temp(z_cm, hour):
    zy, zd = z_cm / 200.0, z_cm / 12.0
    annual = Tmean + (day_mean[hour] - Tmean) * np.exp(-zy)
    daily = (Ta[hour] - day_mean[hour]) * np.exp(-zd)
    # bare-soil surface heating in summer sun (adds up to ~8 °C at the surface)
    sun = 8 * tmy["ghi"].values[hour] / 1000 * np.exp(-zd)
    return np.maximum(annual + daily + sun, 1.0)          # moist soil stays above ~0 °C

season = np.where((tmy.index.month >= 5) & (tmy.index.month <= 9))[0]   # main growing season May–Sep
fig, ax = plt.subplots(1, 2, figsize=(12, 3.4))
wk = slice(24 * 196, 24 * 203)
for d, c in zip([0, 10, 30, 60], ["#c0392b", "#e67e22", "#2e86c1", "#1b4f72"]):
    ax[0].plot(tmy.index[wk], [soil_temp(d, h) for h in range(len(Ta))][wk], color=c, label=f"{d} cm" if d else "surface")
ax[0].set_title("Bishkek, one July week: soil temperature"); ax[0].legend(fontsize=8); ax[0].set_ylabel("°C")
ax[0].tick_params(axis="x", rotation=30)
ax[1].plot(tmy.index, tmy["ghi"].rolling(24 * 7).mean(), color="#e0a040")
ax[1].set_title("Bishkek: weekly mean global irradiance"); ax[1].set_ylabel("W/m²")
savefig("fig02_bishkek_climate.png")

# %% [markdown]
# ## 3. Impedance spectra with **impedance.py** (equivalent-circuit simulator)
# Circuit string: `CPE_e - p(R∞ - p(R₁, CPE₁), C_g)`
# * `R∞ - p(R₁, CPE₁)` is exactly the **Cole–Cole** model of the soil (R ∥ CPE = depressed semicircle)
# * `C_g` – geometric capacitance (permittivity from moisture, Topp 1980)
# * `CPE_e` – electrode double layer
#
# Pore-water conductivity is built from ions (mineral N, soluble K, P) **plus real salinity (ECe from WoSIS)**,
# diluted by moisture, corrected **+1.91 %/°C**, and converted to bulk conductivity with **Archie's law** + clay surface conduction (from CEC).

# %%
FREQS = np.logspace(2, 5, 16)
CELL_K, EPS0, RHO_B = 25.0, 8.854e-12, 1.35
def topp_eps(theta):
    e = np.linspace(2, 80, 2000)
    return np.interp(theta, -5.3e-2 + 2.92e-2 * e - 5.5e-4 * e**2 + 4.3e-6 * e**3, e)

def spectrum(N_min, P_av, K_av, theta, T, ece, clay, cec, rng):
    """N_min: mineral N mg/kg, P_av: P2O5 mg/kg, K_av: K2O mg/kg, ece: dS/m (saturated paste)"""
    to_mgL = RHO_B / theta                                   # mg/kg soil -> mg/L pore water
    tds = (N_min * 4.43 * 0.6 + K_av * 0.83 * 0.08 + P_av * 0.44 * 0.02) * to_mgL   # NO3-, soluble K+, H2PO4-
    sig_w = (tds / 640 * 0.1 + ece * 0.1 * 0.45 / theta + 0.005) * (1 + 0.0191 * (T - 25))  # S/m
    sig_b = sig_w * theta**1.8 + 0.0006 * cec * (1 + 0.02 * (T - 25))                       # Archie + surface
    R0 = CELL_K / sig_b
    m = 0.06 + 0.004 * clay + 0.35 * K_av / (K_av + 20 * N_min + 200)                        # chargeability
    tau = 2e-4 * (1 + clay / 40) * (1 + N_min / 60) * np.exp(-0.03 * (T - 25)) / (1 + 2 * ece)
    alpha = 0.5 + 0.004 * clay
    Rinf, R1 = R0 * (1 - m), R0 * m
    Q1 = tau**alpha / R1                                       # R1 || CPE1 -> Cole-Cole time constant tau
    Cg = EPS0 * topp_eps(theta) / CELL_K
    Qe = 2e-6 * (1 + 30 * sig_w)
    circ = CustomCircuit("CPE0-p(R0-p(R1,CPE1),C1)", initial_guess=[Qe, 0.8, Rinf, R1, Q1, alpha, Cg])
    Z = circ.predict(FREQS, use_initial=True)
    mag = np.abs(Z) * (1 + rng.normal(0, 0.01, 16))
    ph = np.degrees(np.angle(Z)) + rng.normal(0, 0.5, 16)
    lsb = mag.max() / 4095
    return np.round(mag / lsb) * lsb, ph                       # 12-bit ADC

# %% [markdown]
# ### Build the dataset
# Each real profile is placed in **8 random field situations** of the Bishkek growing season (May–September):
# random hour of May–September (→ soil temperature), moisture between wilting point and field capacity, mineralisation state and
# salinity (the profile's own ECe if measured, otherwise drawn from the real CIS ECe values).
#
# **Targets:** N = real total N, mean of 10 and 30 cm (g/kg) · P = mobile P₂O₅ (mg/kg) · K = exchangeable K₂O (mg/kg)
# · moisture = mean volumetric water content of the 3 depths.

# %%
def p_k_rules(pH, OC, clay, cec, rng):
    """Pedotransfer rules tuned to CIS agrochemical classes (Machigin, GOST 26205-91)."""
    P = np.exp(3.0 + 0.30 * np.log(OC + 1) - 0.45 * max(pH - 7.0, 0) + rng.normal(0, 0.45))
    K = 70 + 5.0 * clay + 2.0 * cec + rng.normal(0, 45)
    return float(np.clip(P, 3, 150)), float(np.clip(K, 40, 700))

rows = []
for _, pr in prof.iterrows():
    base_P, base_K = p_k_rules(pr.pH_10, pr.OC_10, pr.clay_10, pr.CEC_10, RNG)
    for a in range(8):
        hour = int(RNG.choice(season))
        ece = pr.ECe_10 if not np.isnan(pr.ECe_10) else float(RNG.choice(ECE_REAL))
        ece = float(np.clip(ece * RNG.lognormal(0, 0.3), 0.05, 25))
        wet = RNG.uniform(0.1, 1.0)
        f_min = RNG.uniform(0.004, 0.02)                          # share of total N that is mineral
        rec = {"profile_id": pr.profile_id, "country": pr.country, "ECe": ece, "hour": hour,
               "N": (pr.N_tot_10 + pr.N_tot_30) / 2, "P": base_P, "K": base_K}
        thetas = []
        for i, d in enumerate(DEPTHS):
            clay, oc, cec = pr[f"clay_{d}"], pr[f"OC_{d}"], pr[f"CEC_{d}"]
            wp = 0.03 + 0.004 * clay + 0.001 * oc                 # wilting point (pedotransfer)
            fc = 0.12 + 0.0055 * clay + 0.002 * oc                # field capacity
            theta = float(np.clip(wp + wet * (fc - wp) * (1 + 0.1 * i) + RNG.normal(0, 0.01), 0.04, 0.5))
            T = float(soil_temp(d, hour))
            depth_f = [1.0, 0.7, 0.45][i]
            mag, ph = spectrum(pr[f"N_tot_{d}"] * 1000 * f_min, base_P * depth_f, base_K * (1.0 - 0.2 * i),
                               theta, T, ece * (1 + 0.15 * i), clay, cec, RNG)
            for j in range(16):
                rec[f"logZ_d{d}_f{j:02d}"] = np.log10(mag[j]); rec[f"ph_d{d}_f{j:02d}"] = ph[j]
            rec[f"T_d{d}"] = T + RNG.normal(0, 0.2)
            thetas.append(theta)
        rec["moisture"] = float(np.mean(thetas))
        rows.append(rec)
df = pd.DataFrame(rows)
df.to_csv("data/processed/cis_soil_impedance_dataset.csv", index=False)
print("dataset:", df.shape, "| profiles:", df.profile_id.nunique())
df[["N", "P", "K", "moisture", "ECe", "T_d10", "T_d60"]].describe().round(2)

# %%
r_ = np.random.default_rng(1)
fig, ax = plt.subplots(2, 3, figsize=(12, 6), sharex=True)
cases = [("Mineral N", "N_min", [(5, "5 mg/kg"), (20, "20 mg/kg"), (40, "40 mg/kg")]),
         ("Temperature", "T", [(5, "5 °C"), (20, "20 °C"), (38, "38 °C")]),
         ("Salinity ECe", "ece", [(0.3, "0.3 dS/m"), (2, "2 dS/m"), (8, "8 dS/m")])]
for c, (title, key, vals) in enumerate(cases):
    for k, (v, lab) in enumerate(vals):
        args = dict(N_min=15, P_av=25, K_av=250, theta=0.25, T=20, ece=0.8, clay=25, cec=20, rng=r_); args[key] = v
        mag, ph = spectrum(**args)
        ax[0, c].semilogx(FREQS, mag, "o-", ms=3, color=plt.cm.viridis(k / 2.5), label=lab)
        ax[1, c].semilogx(FREQS, ph, "o-", ms=3, color=plt.cm.viridis(k / 2.5))
    ax[0, c].set_title(f"Effect of {title}"); ax[0, c].legend(fontsize=8); ax[1, c].set_xlabel("Frequency [Hz]")
ax[0, 0].set_ylabel("|Z| [Ω]"); ax[1, 0].set_ylabel("Phase [°]")
savefig("fig03_spectra.png")

fig, ax = plt.subplots(1, 6, figsize=(17, 2.9))
for i, t in enumerate(TARGETS):
    ax[i].hist(df[t], bins=30, color="#1f5fa8", alpha=0.8); ax[i].set_title(f"{t} [{UNIT[t]}]", fontsize=9)
ax[4].hist(np.log10(df.ECe), bins=30, color="#c0392b", alpha=0.8); ax[4].set_title("log10 ECe [dS/m] (real)", fontsize=9)
ax[5].hist(df.T_d10, bins=30, color="#e67e22", alpha=0.8); ax[5].set_title("T at 10 cm, Bishkek [°C]", fontsize=9)
savefig("fig04_dataset.png")

fig, ax = plt.subplots(figsize=(6.5, 4.2))
pc = prof.groupby("country").agg(lon=("lon", "mean"))
for ctry, g in prof.groupby("country"):
    ax.scatter(g.lon, g.lat, s=10, label=f"{ctry} ({len(g)})")
ax.plot(BISHKEK["lon"], BISHKEK["lat"], "r*", ms=14, label="Bishkek (weather)")
ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude"); ax.legend(fontsize=7, ncol=2)
ax.set_title("WoSIS soil profiles used (CIS)")
savefig("fig05_map.png")

# %% [markdown]
# ## 4. Features and experiments
# * **EC-1k**: |Z| at ~1 kHz only (a classical EC probe) · **Z**: full spectrum (96) · **Z+T**: spectrum + 3 temperatures (99)
# * **E1 random**: 80/20 split by profile.
# * **E2 hot / saline**: 60 % of the profiles are used for training, **only in mild conditions**; the other 40 % are tested
#   **only in hot or saline conditions**: T(10 cm) > 25 °C **or** ECe > 8 dS/m (FAO "strongly saline"). No profile is in both sets.
# * **E3 regional transfer**: train on Russia / Ukraine / Belarus, test on **Central Asia & Caucasus** (closest to Kyrgyzstan).

# %%
Zcols = [c for c in df.columns if c.startswith(("logZ_", "ph_"))]
Tcols = ["T_d10", "T_d30", "T_d60"]
FEATS = {"EC-1k": [c for c in Zcols if c.startswith("logZ_") and c.endswith("f05")], "Z": Zcols, "Z+T": Zcols + Tcols}
Y = df[TARGETS].values
g = df.profile_id.values
tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=0).split(df, groups=g))
hot = ((df.T_d10 > 25) | (df.ECe > 8)).values
_, te_p = next(GroupShuffleSplit(1, test_size=0.4, random_state=2).split(df, groups=g))
test_prof = df.profile_id.isin(set(g[te_p])).values          # 40 % of profiles are reserved for testing
te2 = np.where(test_prof & hot)[0]; tr2 = np.where(~test_prof & ~hot)[0]
south = df.country.isin(["Uzbekistan", "Tajikistan", "Kazakhstan", "Kyrgyzstan", "Armenia", "Azerbaijan", "Georgia"]).values
te3, tr3 = np.where(south)[0], np.where(~south)[0]
SPLITS = {"random": (tr, te), "shift": (tr2, te2), "region": (tr3, te3)}
for k, (a, b) in SPLITS.items():
    print(f"{k:7s} train={len(a):5d} test={len(b):5d}")

# %% [markdown]
# ## 5. Models
# * **Ridge** (linear calibration) and **Random Forest** (300 trees) — baselines.
# * **DKL-SVGP** — deep kernel learning with a *sparse variational* GP: a neural network maps the inputs to 8 features,
#   a GP with 256 inducing points works on them; trained with mini-batches on the **full** training set (mid-term: exact GP on 1 000 samples).
#   Gives mean **and** uncertainty σ for all 4 targets.
# * **MLP → INT8** — 99-64-32-4 network for the ESP32-C3, post-training INT8 quantisation (34 kB → 8.7 kB).

# %%
class DKLSVGP(gpytorch.models.ApproximateGP):
    def __init__(self, d_in, n_tasks=4, n_ind=256, d_lat=8):
        ind = torch.rand(n_tasks, n_ind, d_lat) * 2 - 1
        vd = gpytorch.variational.CholeskyVariationalDistribution(n_ind, batch_shape=torch.Size([n_tasks]))
        vs = gpytorch.variational.IndependentMultitaskVariationalStrategy(
            gpytorch.variational.VariationalStrategy(self, ind, vd, learn_inducing_locations=True), num_tasks=n_tasks)
        super().__init__(vs)
        self.fe = nn.Sequential(nn.Linear(d_in, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(),
                                nn.Linear(32, d_lat), nn.Tanh())
        self.mean = gpytorch.means.ConstantMean(batch_shape=torch.Size([n_tasks]))
        self.cov = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.RBFKernel(ard_num_dims=d_lat, batch_shape=torch.Size([n_tasks])),
            batch_shape=torch.Size([n_tasks]))
    def forward(self, z):
        return gpytorch.distributions.MultivariateNormal(self.mean(z), self.cov(z))
    def __call__(self, x, **kw):
        return super().__call__(self.fe(x), **kw)

def fit_predict_dkl(Xtr, Ytr, Xte, epochs=120, seed=0):
    torch.manual_seed(seed)
    x, y = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(Ytr, dtype=torch.float32)
    model = DKLSVGP(x.shape[1])
    lik = gpytorch.likelihoods.MultitaskGaussianLikelihood(num_tasks=4)
    model.train(); lik.train()
    opt = torch.optim.Adam([{"params": model.parameters()}, {"params": lik.parameters()}], lr=0.01)
    mll = gpytorch.mlls.VariationalELBO(lik, model, num_data=len(x))
    dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=256, shuffle=True)
    for _ in range(epochs):
        for xb, yb in dl:
            opt.zero_grad(); (-mll(model(xb), yb)).backward(); opt.step()
    model.eval(); lik.eval()
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        p = lik(model(torch.tensor(Xte, dtype=torch.float32)))
    return p.mean.numpy(), p.variance.sqrt().numpy()

class EdgeMLP(nn.Module):
    def __init__(self, d_in, d_out=4):
        super().__init__()
        self.l1, self.l2, self.l3 = nn.Linear(d_in, 64), nn.Linear(64, 32), nn.Linear(32, d_out)
    def forward(self, x):
        return self.l3(torch.relu(self.l2(torch.relu(self.l1(x)))))

def fit_mlp(Xtr, Ytr, epochs=200, seed=0):
    torch.manual_seed(seed)
    x, y = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(Ytr, dtype=torch.float32)
    m = EdgeMLP(x.shape[1], y.shape[1])
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=128, shuffle=True)
    for _ in range(epochs):
        for xb, yb in dl:
            opt.zero_grad(); nn.functional.mse_loss(m(xb), yb).backward(); opt.step()
        sched.step()
    return m.eval()

def quantize_mlp(m, Xcal):
    q, a = {"layers": []}, torch.tensor(Xcal, dtype=torch.float32)
    q["s_in"] = s_prev = float(a.abs().max()) / 127
    with torch.no_grad():
        for i, L in enumerate([m.l1, m.l2, m.l3]):
            W, b = L.weight.numpy(), L.bias.numpy()
            s_w = float(np.abs(W).max()) / 127
            a = L(a); a = torch.relu(a) if i < 2 else a
            q["layers"].append({"Wq": np.clip(np.round(W / s_w), -127, 127).astype(np.int8),
                                "bq": np.round(b / (s_w * s_prev)).astype(np.int32),
                                "s_w": s_w, "s_in": s_prev, "s_out": float(a.abs().max()) / 127})
            s_prev = q["layers"][-1]["s_out"]
    return q

def int8_forward(q, X):
    xq = np.clip(np.round(X / q["s_in"]), -127, 127).astype(np.int32)
    for i, L in enumerate(q["layers"]):
        real = (xq @ L["Wq"].astype(np.int32).T + L["bq"]) * (L["s_w"] * L["s_in"])
        if i == len(q["layers"]) - 1:
            return real
        xq = np.clip(np.round(np.maximum(real, 0) / L["s_out"]), -127, 127).astype(np.int32)

def run(name, split, cols, keep=False):
    tr_i, te_i = SPLITS[split]
    xs, ys = StandardScaler().fit(df.iloc[tr_i][cols]), StandardScaler().fit(Y[tr_i])
    Xtr, Xte = xs.transform(df.iloc[tr_i][cols]), xs.transform(df.iloc[te_i][cols])
    Ytr = ys.transform(Y[tr_i]); std = None; extra = {}
    if name == "Ridge":
        P = Ridge(1.0).fit(Xtr, Ytr).predict(Xte)
    elif name == "RF":
        P = RandomForestRegressor(300, min_samples_leaf=2, n_jobs=-1, random_state=0).fit(Xtr, Ytr).predict(Xte)
    elif name == "DKL-GP":
        P, std = fit_predict_dkl(Xtr, Ytr, Xte); std = std * ys.scale_
    else:
        mlp = fit_mlp(Xtr, Ytr)
        with torch.no_grad():
            P_fp = mlp(torch.tensor(Xte, dtype=torch.float32)).numpy()
        q = quantize_mlp(mlp, Xtr)
        P_q = int8_forward(q, Xte)
        extra = {"q": q, "x_mean": xs.mean_, "x_scale": xs.scale_, "y_mean": ys.mean_, "y_scale": ys.scale_,
                 "cols": cols, "P_int8": ys.inverse_transform(P_q)}
        P = P_fp
    return ys.inverse_transform(P), std, extra

def score(y, p):
    out = {}
    for i, t in enumerate(TARGETS):
        out[f"R2_{t}"] = r2_score(y[:, i], p[:, i]); out[f"MAE_{t}"] = mean_absolute_error(y[:, i], p[:, i])
    out["R2_mean"] = np.mean([out[f"R2_{t}"] for t in TARGETS])
    return out

# %% [markdown]
# ## 6. Training all experiments (≈ 10–15 min on CPU)

# %%
results, preds, EDGE = [], {}, None
for split in SPLITS:
    te_i = SPLITS[split][1]
    for fs, cols_ in FEATS.items():
        models = ["Ridge", "RF", "DKL-GP"] + (["MLP"] if fs == "Z+T" else [])
        for name in models:
            t0 = time.time()
            P, std, extra = run(name, split, cols_)
            outs = [(name, P, std)] if name != "MLP" else [("MLP-FP32", P, None), ("MLP-INT8", extra["P_int8"], None)]
            if name == "MLP" and split == "random":
                EDGE = extra
            for nm, Pp, sd in outs:
                row = {"split": split, "features": fs, "model": nm, **score(Y[te_i], Pp)}
                results.append(row)
                preds[f"{split}|{fs}|{nm}"] = {"y": Y[te_i], "p": Pp, "std": sd, "T": df.T_d10.values[te_i],
                                               "ece": df.ECe.values[te_i]}
                print(f"{split:6s} {fs:5s} {nm:9s} " + " ".join(f"{t}={row[f'R2_{t}']:.3f}" for t in TARGETS)
                      + f"  ({time.time() - t0:.0f}s)")
M = pd.DataFrame(results)
M.to_csv("results/metrics.csv", index=False)
pickle.dump(preds, open("results/predictions.pkl", "wb"))
def r(split, fs, model, t="mean", k="R2"):
    return M[(M.split == split) & (M.features == fs) & (M.model == model)].iloc[0][f"{k}_{t}"]

# %% [markdown]
# ## 7. Results
# ### 7.1 Accuracy of all models (features Z+T)

# %%
MODELS = ["Ridge", "RF", "DKL-GP", "MLP-FP32", "MLP-INT8"]
M[M.features == "Z+T"].set_index(["split", "model"])[[f"R2_{t}" for t in TARGETS] + ["MAE_N", "MAE_K"]].round(3)

# %%
fig, ax = plt.subplots(1, 3, figsize=(16, 3.8), sharey=True)
titles = {"random": "E1: random split", "shift": "E2: hot / saline soils", "region": "E3: Central Asia & Caucasus"}
for a, split in zip(ax, SPLITS):
    x = np.arange(4); w = 0.16
    for k, m_ in enumerate(MODELS):
        a.bar(x + (k - 2) * w, [max(r(split, "Z+T", m_, t), 0) for t in TARGETS], w, color=COL[m_], label=m_)
    a.set_xticks(x); a.set_xticklabels(TARGETS); a.set_ylim(0, 1.02); a.set_title(titles[split])
ax[0].set_ylabel("R²"); ax[0].legend(ncol=2, fontsize=8, loc="lower left")
savefig("fig06_model_comparison.png")

d = preds["random|Z+T|DKL-GP"]
fig, ax = plt.subplots(1, 4, figsize=(15, 3.6))
idx = np.random.default_rng(0).choice(len(d["y"]), min(300, len(d["y"])), replace=False)
for i, t in enumerate(TARGETS):
    ax[i].errorbar(d["y"][idx, i], d["p"][idx, i], yerr=2 * d["std"][idx, i], fmt="o", ms=2.5, alpha=0.5,
                   color="#1f5fa8", ecolor="#9ec1e6", elinewidth=0.7)
    lo, hi = d["y"][:, i].min(), d["y"][:, i].max(); ax[i].plot([lo, hi], [lo, hi], "k--", lw=1)
    ax[i].set_title(f"{t}: R²={r('random','Z+T','DKL-GP',t):.2f}"); ax[i].set_xlabel(f"true [{UNIT[t]}]")
ax[0].set_ylabel("DKL-SVGP prediction (±2σ)")
savefig("fig07_pred_vs_true.png")

# %% [markdown]
# ### 7.2 Research question: compensation of temperature and salinity

# %%
fig, ax = plt.subplots(figsize=(8.5, 3.8))
fsets = ["EC-1k", "Z", "Z+T"]
for k, m_ in enumerate(["Ridge", "RF", "DKL-GP"]):
    vals = [r("shift", f, m_, "N") for f in fsets]
    ax.bar(np.arange(3) + (k - 1) * 0.25, [max(v, 0) for v in vals], 0.25, color=COL[m_], label=m_)
    for i, v in enumerate(vals):
        ax.text(i + (k - 1) * 0.25, max(v, 0) + 0.01, f"{v:.2f}", ha="center", fontsize=8)
ax.set_xticks(range(3)); ax.set_xticklabels(["Single-freq EC (1 kHz)", "Spectrum Z", "Spectrum + temperature"])
ax.set_ylabel("R² for nitrogen"); ax.set_ylim(0, 1.05); ax.legend()
ax.set_title("RQ: nitrogen on hot / saline soils (never seen in training)")
savefig("fig08_rq_compensation.png")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
for m_ in ["Ridge", "RF", "DKL-GP", "MLP-FP32"]:
    d = preds[f"shift|Z+T|{m_}"]; err = np.abs(d["y"][:, 0] - d["p"][:, 0])
    for a, var, bins, lab in [(ax[0], d["T"], np.arange(0, 50, 4), "soil temperature at 10 cm [°C]"),
                              (ax[1], np.log10(d["ece"]), np.linspace(-1.5, 1.5, 10), "log10 ECe [dS/m]")]:
        b = np.digitize(var, bins); ks = [k for k in np.unique(b) if (b == k).sum() > 10]
        a.plot([var[b == k].mean() for k in ks], [err[b == k].mean() for k in ks], "o-", color=COL[m_], label=m_)
        a.set_xlabel(lab)
ax[0].set_ylabel("MAE of N [g/kg]"); ax[0].legend(fontsize=8)
ax[0].set_title("Nitrogen error vs temperature"); ax[1].set_title("Nitrogen error vs salinity")
savefig("fig09_error_vs_conditions.png")
print(f"N on hot/saline soils: DKL {r('shift','Z+T','DKL-GP','N'):.2f} | MLP {r('shift','Z+T','MLP-FP32','N'):.2f} | "
      f"RF {r('shift','Z+T','RF','N'):.2f} | Ridge {r('shift','Z+T','Ridge','N'):.2f} | 1-kHz EC {r('shift','EC-1k','DKL-GP','N'):.2f}")

# %% [markdown]
# ### 7.3 Uncertainty of the DKL-SVGP (ideal: 95 % of errors inside ±2σ)

# %%
from scipy.stats import norm
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5)); ks = np.linspace(0.1, 3, 30)
UNC = {}
for key, lab, c in [("random", "E1 random", "#1f5fa8"), ("shift", "E2 hot/saline", "#c0392b"), ("region", "E3 region", "#7d3c98")]:
    d = preds[f"{key}|Z+T|DKL-GP"]; e = np.abs(d["y"][:, 0] - d["p"][:, 0]); s = d["std"][:, 0]
    UNC[key] = {"coverage": float((e <= 2 * s).mean()), "mean_sigma": float(s.mean()), "mae": float(e.mean()),
                "corr": float(np.corrcoef(e, s)[0, 1])}
    ax[0].plot(ks, [(e <= k * s).mean() for k in ks], color=c, label=lab)
    ax[1].scatter(s, e, s=3, alpha=0.3, color=c, label=lab)
ax[0].plot(ks, 2 * norm.cdf(ks) - 1, "k--", label="ideal")
ax[0].set_xlabel("k (interval ±kσ)"); ax[0].set_ylabel("coverage"); ax[0].legend(fontsize=8)
ax[0].set_title("Uncertainty calibration (N)")
ax[1].set_xlabel("predicted σ of N [g/kg]"); ax[1].set_ylabel("|error| [g/kg]"); ax[1].legend(fontsize=8)
ax[1].set_title("Absolute error vs predicted σ")
savefig("fig10_uncertainty.png")
json.dump(UNC, open("results/uncertainty.json", "w"), indent=2)
pd.DataFrame(UNC).T.round(3)

# %% [markdown]
# ## 8. Frequency selection 16 → 6 (saves sweep energy)
# Greedy forward selection: add the frequency (all 3 depths, |Z| and phase) that improves the validation R² of a Ridge
# model most; then retrain the MLP and DKL-SVGP with only the selected 6 frequencies.

# %%
tr_v, va_v = next(GroupShuffleSplit(1, test_size=0.25, random_state=1).split(tr, groups=g[tr]))
tr_v, va_v = tr[tr_v], tr[va_v]
def fcols(freqs):
    return [f"{k}_d{d}_f{j:02d}" for j in freqs for d in DEPTHS for k in ("logZ", "ph")] + Tcols
def ridge_val(freqs):
    c = fcols(freqs); xs = StandardScaler().fit(df.iloc[tr_v][c]); ys = StandardScaler().fit(Y[tr_v])
    m = Ridge(1.0).fit(xs.transform(df.iloc[tr_v][c]), ys.transform(Y[tr_v]))
    return score(Y[va_v], ys.inverse_transform(m.predict(xs.transform(df.iloc[va_v][c]))))["R2_mean"]
chosen, curve = [], []
for _ in range(6):
    best = max((f for f in range(16) if f not in chosen), key=lambda f: ridge_val(chosen + [f]))
    chosen.append(best); curve.append(ridge_val(chosen))
SEL = sorted(chosen)
print("selected frequencies [Hz]:", np.round(FREQS[SEL]).astype(int))
for name in ["DKL-GP", "MLP"]:
    P, std, extra = run(name, "random", fcols(SEL))
    nm = "DKL-GP" if name == "DKL-GP" else "MLP-FP32"
    row = {"split": "random", "features": "6f+T", "model": nm, **score(Y[te], P)}; results.append(row)
    if name == "MLP":
        results.append({"split": "random", "features": "6f+T", "model": "MLP-INT8", **score(Y[te], extra["P_int8"])})
        EDGE6 = extra
M = pd.DataFrame(results); M.to_csv("results/metrics.csv", index=False)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
ax[0].plot(range(1, 7), curve, "o-", color="#1f5fa8"); ax[0].set_xlabel("number of frequencies")
ax[0].set_ylabel("validation mean R² (Ridge)"); ax[0].set_title("Greedy frequency selection")
for k, m_ in enumerate(["DKL-GP", "MLP-INT8"]):
    ax[1].bar(np.arange(4) + (k - 0.5) * 0.2 - 0.1, [r("random", "Z+T", m_, t) for t in TARGETS], 0.2, color=COL[m_], label=f"{m_} 16 f")
    ax[1].bar(np.arange(4) + (k - 0.5) * 0.2 + 0.3, [r("random", "6f+T", m_, t) for t in TARGETS], 0.2, color=COL[m_], alpha=0.5, hatch="//", label=f"{m_} 6 f")
ax[1].set_xticks(np.arange(4) + 0.1); ax[1].set_xticklabels(TARGETS); ax[1].set_ylim(0, 1.02); ax[1].legend(fontsize=7, ncol=2)
ax[1].set_title("16 vs 6 frequencies (E1)")
savefig("fig11_frequency_selection.png")

# %% [markdown]
# ### 7.4 Edge model: FP32 vs INT8

# %%
fig, ax = plt.subplots(figsize=(6.5, 3.5)); x = np.arange(4)
for k, m_ in enumerate(["DKL-GP", "MLP-FP32", "MLP-INT8"]):
    ax.bar(x + (k - 1) * 0.27, [r("random", "Z+T", m_, t) for t in TARGETS], 0.27, color=COL[m_], label=m_)
ax.set_xticks(x); ax.set_xticklabels(TARGETS); ax.set_ylim(0, 1.02); ax.set_ylabel("R²"); ax.legend(fontsize=8)
ax.set_title("Edge model: FP32 (34 kB) vs INT8 (8.7 kB)")
savefig("fig12_quantization.png")

# %% [markdown]
# ## 9. Energy: per cycle and a full year in Bishkek (pvlib + PVGIS)
# Energy per cycle `E = Σ V·I·t` (ESP32-C3, AD5940, DS18B20 datasheet currents).
# Sleep current 25 µA (ESP32-C3 deep sleep + regulator/charger quiescent). Then **pvlib** turns the PVGIS Bishkek irradiance into hourly panel power (south-facing, 45° tilt, PVWatts model)
# and we simulate the battery state of charge hour by hour for a whole year.

# %%
V, ETA = 3.3, 0.85
def cycle(scn, n_freq=16):
    macs = 99 * 64 + 64 * 32 + 32 * 4
    ph = {"Boot / wake": (22.0, 0.30), "Impedance sweep": (28.5, 3 * n_freq * 0.015), "Temperature": (26.5, 0.19)}
    if scn == "Cloud":
        ph["Radio TX"] = (110.0, 1.8)
    else:
        ph["INT8 inference"] = (22.0, 0.004 + macs * 1e-6)
        ph["Radio TX"] = (120.0, 0.025)
    E = {k: V * i * 1e-3 * t / ETA * 1e3 for k, (i, t) in ph.items()}
    return E, sum(t for _, t in ph.values())
SCEN = {"Cloud (16 f, Wi-Fi)": cycle("Cloud"), "Edge (16 f, ESP-NOW)": cycle("Edge"), "Edge (6 f, ESP-NOW)": cycle("Edge", 6)}
for k, (E, t) in SCEN.items():
    print(f"{k:22s} {sum(E.values()):6.0f} mJ/cycle  active {t:.2f} s")

sp = pvlib.solarposition.get_solarposition(tmy.index, BISHKEK["lat"], BISHKEK["lon"], BISHKEK["alt"])
poa = pvlib.irradiance.get_total_irradiance(45, 180, sp["apparent_zenith"], sp["azimuth"],
                                            tmy["dni"], tmy["ghi"], tmy["dhi"])["poa_global"].fillna(0)
tcell = pvlib.temperature.faiman(poa, tmy["temp_air"], tmy["wind_speed"])
def pv_power(panel_W):
    return pvlib.pvsystem.pvwatts_dc(poa, tcell, panel_W, -0.004).clip(lower=0).values * 0.75   # W after charger

BATT_J = 2.6 * 3.7 * 3600 * 0.8
SLEEP_A = 25e-6     # ESP32-C3 deep sleep 5 µA + LDO/charger/sensors quiescent ~20 µA
def simulate_year(E_mJ, t_act, panel_W, period=900):
    load = 3600 / period * (E_mJ / 1000 + V * SLEEP_A * (period - t_act) / ETA) + BATT_J * 0.001 / 24   # J per hour
    soc, pv = BATT_J * 0.5, pv_power(panel_W)
    for year in range(2):                       # year 1 = warm-up, year 2 is reported
        hist, empty = [], 0
        for p in pv:
            soc = min(BATT_J, soc + p * 3600 - load); empty += soc <= 0; soc = max(soc, 0); hist.append(soc / BATT_J)
    return np.array(hist), empty, load * 24

ENERGY = {}
fig, ax = plt.subplots(1, 2, figsize=(13, 3.6), gridspec_kw={"width_ratios": [1.2, 1]})
for k, (E, t) in SCEN.items():
    soc, empty, per_day = simulate_year(sum(E.values()), t, 0.01)
    ENERGY[k] = {"phases_mJ": E, "total_mJ": sum(E.values()), "active_s": t, "J_per_day": per_day,
                 "hours_empty_10mW": int(empty), "min_soc_10mW": float(soc.min())}
    ax[0].plot(tmy.index, soc * 100, label=k, lw=1)
ax[0].set_ylabel("battery state of charge [%]"); ax[0].set_title("Typical year in Bishkek, tiny 10 mW panel (after 1 warm-up year)")
ax[0].legend(fontsize=8); ax[0].tick_params(axis="x", rotation=30)
sizes = np.geomspace(0.003, 0.1, 12)
for k, (E, t) in SCEN.items():
    ax[1].plot(sizes, [simulate_year(sum(E.values()), t, s)[1] for s in sizes], "o-", label=k)
ax[1].set_xscale("log"); ax[1].set_xlabel("panel size [W]"); ax[1].set_ylabel("hours with empty battery / year")
ax[1].set_title("Panel sizing for 24/7 operation"); ax[1].legend(fontsize=8)
savefig("fig13_solar_year.png")
for k, (E, t) in SCEN.items():
    ENERGY[k]["min_panel_W"] = float(next((s for s in np.geomspace(0.001, 0.5, 80)
                                           if simulate_year(sum(E.values()), t, s)[1] == 0), np.nan))
ENERGY["_pv"] = {"annual_kWh_per_W": float(pv_power(1.0).sum() / 1000), "dec_Wh_per_day_per_W": float(pv_power(1.0)[tmy.index.month == 12].sum() / 31)}
json.dump(ENERGY, open("results/energy.json", "w"), indent=2)
pd.DataFrame({k: {"mJ/cycle": v["total_mJ"], "J/day": v["J_per_day"], "min panel [W]": v["min_panel_W"],
                  "empty hours (10 mW panel)": v["hours_empty_10mW"]} for k, v in ENERGY.items() if not k.startswith("_")}).T.round(2)

# %%
fig, ax = plt.subplots(figsize=(8, 2.8))
phases = ["Boot / wake", "Impedance sweep", "Temperature", "INT8 inference", "Radio TX"]
left = np.zeros(len(SCEN))
for k, p in enumerate(phases):
    v = np.array([ENERGY[s]["phases_mJ"].get(p, 0) for s in SCEN])
    ax.barh(list(SCEN), v, left=left, color=plt.cm.tab10(k), label=p); left += v
for i, s in enumerate(SCEN):
    ax.text(left[i] + 10, i, f"{ENERGY[s]['total_mJ']:.0f} mJ", va="center")
ax.set_xlabel("energy per measurement cycle [mJ]"); ax.legend(fontsize=7, loc="upper right")
ax.set_title("Energy per cycle")
savefig("fig14_energy_cycle.png")

# %% [markdown]
# ## 10. Export to the ESP32-C3 and the **Wokwi** simulator
# The INT8 weights and 5 real test samples are written to `wokwi/`. The function below is the same pure-Python
# integer code that runs on the microcontroller; we check it against NumPy.

# %%
q = EDGE["q"]
lines = ['"""Auto-generated INT8 MLP 99-64-32-4 (targets: N g/kg, P2O5 mg/kg, K2O mg/kg, moisture)"""',
         "X_MEAN = %r" % [round(float(v), 6) for v in EDGE["x_mean"]],
         "X_SCALE = %r" % [round(float(v), 6) for v in EDGE["x_scale"]],
         "Y_MEAN = %r" % [round(float(v), 6) for v in EDGE["y_mean"]],
         "Y_SCALE = %r" % [round(float(v), 6) for v in EDGE["y_scale"]],
         "S_IN = %r" % float(q["s_in"]), "LAYERS = []"]
for L in q["layers"]:
    lines.append("LAYERS.append({'n_in': %d, 'n_out': %d, 'W': bytes(%r), 'b': %r, 's_w': %r, 's_in': %r, 's_out': %r})"
                 % (L["Wq"].shape[1], L["Wq"].shape[0], [int(v) for v in (L["Wq"].astype(np.int16) & 0xFF).flatten()],
                    [int(v) for v in L["bq"]], float(L["s_w"]), float(L["s_in"]), float(L["s_out"])))
open("wokwi/model_weights.py", "w").write("\n".join(lines) + "\n")
smp = df.iloc[te[:5]]
tv = ['"""5 test samples (not used in training): 96 spectral features; temperatures come from the DS18B20 sensors"""',
      "SAMPLES = ["]
for _, rw in smp.iterrows():
    tv.append("    {'spec': %r, 'T': %r, 'true': %r}," % ([round(float(v), 4) for v in rw[Zcols]],
              [round(float(rw[c]), 1) for c in Tcols], [round(float(rw[t]), 3) for t in TARGETS]))
tv.append("]")
open("wokwi/test_vectors.py", "w").write("\n".join(tv) + "\n")
n_bytes = sum(L["Wq"].size + 4 * L["bq"].size for L in q["layers"])
print(f"model: {n_bytes} bytes = {n_bytes/1024:.1f} kB")

def mp_predict(features, MW):            # identical to wokwi/edge_infer.py
    def quant(v, s):
        k = int(round(v / s)); return max(-127, min(127, k))
    xq = [quant((features[i] - MW["X_MEAN"][i]) / MW["X_SCALE"][i], MW["S_IN"]) for i in range(len(features))]
    for n, L in enumerate(MW["LAYERS"]):
        out = []
        for o in range(L["n_out"]):
            acc = L["b"][o]
            for i in range(L["n_in"]):
                w = L["W"][o * L["n_in"] + i]; acc += (w - 256 if w > 127 else w) * xq[i]
            real = acc * L["s_w"] * L["s_in"]
            out.append(real if n == len(MW["LAYERS"]) - 1 else quant(max(real, 0.0), L["s_out"]))
        xq = out
    return [xq[j] * MW["Y_SCALE"][j] + MW["Y_MEAN"][j] for j in range(len(xq))]
MW = {}; exec(open("wokwi/model_weights.py").read(), MW)
x0 = smp[EDGE["cols"]].values[0]
ref = int8_forward(q, ((x0 - EDGE["x_mean"]) / EDGE["x_scale"])[None])[0] * EDGE["y_scale"] + EDGE["y_mean"]
print("pure-Python (Wokwi) :", np.round(mp_predict(list(x0), MW), 3))
print("NumPy reference     :", np.round(ref, 3))
print("ground truth        :", smp[TARGETS].values[0].round(3))

# %% [markdown]
# ## 11. Summary

# %%
summary = {
    "data": f"{len(prof)} WoSIS profiles from {prof.country.nunique()} CIS countries -> {len(df)} samples",
    "E1 DKL-SVGP R2 (N,P,K,moisture)": [round(r('random', 'Z+T', 'DKL-GP', t), 3) for t in TARGETS],
    "E1 MLP-INT8 R2": [round(r('random', 'Z+T', 'MLP-INT8', t), 3) for t in TARGETS],
    "E2 hot/saline N R2: DKL / MLP / RF / Ridge / EC-1k": [round(r('shift', 'Z+T', m_, 'N'), 3) for m_ in ["DKL-GP", "MLP-FP32", "RF", "Ridge"]] + [round(r('shift', 'EC-1k', 'DKL-GP', 'N'), 3)],
    "E3 Central Asia N R2: DKL / MLP / RF / Ridge": [round(r('region', 'Z+T', m_, 'N'), 3) for m_ in ["DKL-GP", "MLP-FP32", "RF", "Ridge"]],
    "uncertainty coverage (+-2 sigma, N)": {k: round(v["coverage"], 3) for k, v in UNC.items()},
    "selected frequencies Hz": [int(f) for f in np.round(FREQS[SEL])],
    "energy mJ/cycle": {k: round(v["total_mJ"]) for k, v in ENERGY.items() if not k.startswith("_")},
    "min panel W for 24/7 in Bishkek": {k: round(v["min_panel_W"], 3) for k, v in ENERGY.items() if not k.startswith("_")},
}
json.dump(summary, open("results/summary.json", "w"), indent=2, default=str)
for k, v in summary.items():
    print(f"{k}: {v}")

# %%
# Download everything (Colab only)
if "google.colab" in sys.modules:
    import shutil
    from google.colab import files
    os.makedirs("export", exist_ok=True)
    for d_ in ["data/processed", "results", "figures", "wokwi"]:
        shutil.copytree(d_, f"export/{d_}", dirs_exist_ok=True)
    shutil.make_archive("soil_edgeai_final", "zip", "export")
    files.download("soil_edgeai_final.zip")
