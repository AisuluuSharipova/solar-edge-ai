# %% [markdown]
# # Solar-Powered Edge-AI Soil Nutrient & Moisture Prediction
# ### using Multi-Depth Impedance Spectroscopy — Mid-Term notebook
#
# **Student:** Aisuluu Sharipova · **Track:** Precision Agriculture & Environmental Sensing
#
# **Research question:** *Can deep kernel regression compensate for soil temperature and salinity variations in impedance spectrum analysis?*
#
# **How to run in Google Colab:** `Runtime → Run all`. Runtime is about 10–15 minutes on CPU. At the end a zip with all results is downloaded.
#
# | Step | What happens |
# |---|---|
# | 1 | Download real N-P-K soil data |
# | 2 | Simulate what our 3-depth impedance probe would measure (physics model) |
# | 3 | Train models: Ridge, Random Forest, **Deep Kernel GP**, **MLP → INT8** |
# | 4 | Results: R², MAE, research-question experiment |
# | 5 | Energy per measurement cycle (mJ) |
# | 6 | Export the INT8 model to MicroPython for the ESP32-C3 |

# %%
# Setup: install GPyTorch in Colab (PyTorch, scikit-learn, pandas are already there)
import sys, os
if "google.colab" in sys.modules:
    !pip install -q gpytorch

import json, pickle, time, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch, torch.nn as nn
import gpytorch
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit
warnings.filterwarnings("ignore")

for d in ["data/raw", "data/processed", "results", "figures", "micropython"]:
    os.makedirs(d, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3})
def savefig(name):
    plt.tight_layout(); plt.savefig(f"figures/{name}", dpi=170, bbox_inches="tight"); plt.show()

TARGETS = ["N", "P", "K", "moisture"]
UNIT = {"N": "kg/ha", "P": "kg/ha", "K": "kg/ha", "moisture": "m³/m³"}
COL = {"Ridge": "#9aa5b1", "RF": "#e0a040", "DKL-GP": "#1f5fa8", "MLP-FP32": "#3aa57a", "MLP-INT8": "#a5d6a7"}
print("torch", torch.__version__, "| gpytorch", gpytorch.__version__)

# %% [markdown]
# ## 0. System model
# The probe has electrode pairs at **10, 30 and 60 cm** plus a temperature sensor at each depth.
# An AD5940 chip measures impedance at 16 frequencies (100 Hz–100 kHz).
# The ESP32-C3 runs a small INT8 neural network and sends 4 numbers (N, P, K, moisture) by radio.
# A 0.5 W solar panel charges the battery; between measurements the node sleeps.

# %%
from matplotlib.patches import FancyBboxPatch
fig, ax = plt.subplots(figsize=(13, 4.2)); ax.axis("off"); ax.set_xlim(0, 13); ax.set_ylim(0, 4.2)
def box(x, y, w, h, text, col):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=col, ec="#333", lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9)
def arrow(x1, y1, x2, y2):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", lw=1.5))
box(0.1, 2.6, 2.2, 1.3, "Multi-depth probe\n10 / 30 / 60 cm\nstainless electrodes\n+ 3× DS18B20", "#d6eaf8")
box(2.8, 2.6, 2.0, 1.3, "CD4051 mux\n+ AD5940 AFE\n100 Hz–100 kHz\n16 points", "#d6eaf8")
box(5.3, 2.6, 2.4, 1.3, "ESP32-C3 (RISC-V)\nMicroPython\nINT8 MLP 99-64-32-4", "#d5f5e3")
box(8.2, 2.6, 2.0, 1.3, "ESP-NOW radio\n32-byte packet\nN, P, K, θ, T, V_bat", "#fdebd0")
box(10.7, 2.6, 2.2, 1.3, "Gateway / cloud\nDKL-GP (uncertainty)\ndashboard, alerts", "#fadbd8")
box(5.3, 0.4, 2.4, 1.3, "Solar 0.5 W + charger\n18650 Li-ion 2600 mAh\ndeep sleep 8 µA", "#fcf3cf")
box(0.1, 0.4, 4.7, 1.3, "Training (offline, this notebook):\nphysics-based dataset\nDKL-GP + MLP → INT8", "#e8daef")
for a in [(2.3, 3.25, 2.8, 3.25), (4.8, 3.25, 5.3, 3.25), (7.7, 3.25, 8.2, 3.25), (10.2, 3.25, 10.7, 3.25),
          (6.5, 1.7, 6.5, 2.6), (2.45, 1.75, 5.3, 2.75)]:
    arrow(*a)
ax.text(3.55, 2.05, "deploy INT8 model", fontsize=8, rotation=20, color="#555")
ax.set_title("System model: solar-powered edge-AI soil node", fontsize=12)
savefig("fig11_architecture.png")

# %% [markdown]
# ## 1. Real soil data — where the dataset comes from
# **Source:** *Crop Recommendation Dataset* by Atharva Ingle, Kaggle (2020):
# https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset
#
# * 2 200 soil samples, 22 crops (100 samples each), built from Indian rainfall, climate and fertiliser data.
# * Columns: **N, P, K** (kg/ha, soil-test ratio), **temperature** (°C), **humidity** (%), **pH**, **rainfall** (mm), crop label.
# * Kaggle needs a login, so the notebook downloads the **same CSV** from a public GitHub mirror
#   (Harvestify project): https://github.com/Gladiator07/Harvestify/blob/master/Data-processed/crop_recommendation.csv
#
# **Why we also simulate data:** I searched for an open dataset with *both* impedance spectra *and*
# lab N-P-K values and found none. Open data covers either NPK + optical spectroscopy
# (Open Soil Spectral Library; Mendeley Data `ny6ks93bnp`) or impedance + moisture only (NASA FIFE soil impedance).
# So the real N-P-K values are used as ground truth, and the probe signal is simulated with soil physics (Step 2).
# This **semi-synthetic** dataset will be replaced by real probe + lab measurements in the final stage.

# %%
RAW = "data/raw/crop_recommendation.csv"
if not os.path.exists(RAW):
    url = "https://raw.githubusercontent.com/Gladiator07/Harvestify/master/Data-processed/crop_recommendation.csv"
    pd.read_csv(url).to_csv(RAW, index=False)
raw = pd.read_csv(RAW)
print(raw.shape)
raw.head()

# %% [markdown]
# ## 2. Physics model: what the probe would measure
# For every real sample we compute the impedance spectrum at 3 depths:
# 1. **Pore water conductivity** = nutrient ions (N, P, K) **+ background salt** (not a nutrient!), and it rises **~2 % per °C**.
# 2. **Archie's law**: wetter soil conducts better → `σ_bulk = σ_water · θ^1.8 + clay term`.
# 3. **Cole–Cole model**: the soil also stores charge, so the **phase** changes with frequency. Different ions change the *shape* of the curve.
# 4. **Sensor noise**: 1 % on |Z|, 0.5° on phase, 12-bit ADC.
#
# Each real sample is used twice with random temperature, salinity, moisture and clay → **4 400 samples**.

# %%
FREQS = np.logspace(2, 5, 16)            # 100 Hz ... 100 kHz
DEPTHS = [10, 30, 60]                    # cm
NUTRIENT_DEPTH = {10: 1.00, 30: 0.70, 60: 0.45}   # nutrients decrease with depth
CELL_K, EPS0 = 25.0, 8.854e-12

def topp_permittivity(theta):
    e = np.linspace(2, 80, 2000)
    th = -5.3e-2 + 2.92e-2 * e - 5.5e-4 * e**2 + 4.3e-6 * e**3      # Topp et al. 1980
    return np.interp(theta, th, e)

def simulate_spectrum(N, P, K, theta, T, salinity, clay, rng):
    w = 2 * np.pi * FREQS
    sig_w = (0.010 + 6.0e-4 * N + 2.0e-4 * P + 4.5e-4 * K + salinity) * (1 + 0.0191 * (T - 25))
    sig_b = sig_w * theta**1.8 + (0.002 + 0.02 * clay)                # Archie / Rhoades
    R0 = CELL_K / sig_b
    m = 0.08 + 0.25 * clay + 0.5 * K / (K + N + 50)                   # chargeability (K+ vs NO3-)
    tau = 1e-4 * (1 + 2.0 * N / 140) * np.exp(-0.03 * (T - 25)) / (1 + 5 * salinity)
    alpha = 0.55 + 0.2 * clay
    Z_cc = R0 * (1 - m) + R0 * m / (1 + (1j * w * tau)**alpha)        # Cole-Cole
    Z_soil = 1 / (1 / Z_cc + 1j * w * EPS0 * topp_permittivity(theta) / CELL_K)
    Q = 2e-6 * (1 + 30 * sig_w) * (1 + 0.01 * (T - 25))
    Z = Z_soil + 1 / (Q * (1j * w)**0.8)                              # electrode double layer
    mag = np.abs(Z) * (1 + rng.normal(0, 0.01, Z.shape))
    ph = np.degrees(np.angle(Z)) + rng.normal(0, 0.5, Z.shape)
    mag = np.round(mag / (mag.max() / 4095)) * (mag.max() / 4095)    # 12-bit ADC
    return mag, ph

rng = np.random.default_rng(42)
rows = []
for idx, r in raw.iterrows():
    for a in range(2):
        clay = rng.uniform(0.05, 0.45)
        theta_top = np.clip(0.05 + 0.0022 * r.humidity + 0.0004 * r.rainfall + rng.normal(0, 0.03), 0.05, 0.48)
        salinity = float(np.clip(rng.lognormal(np.log(0.04), 0.9), 0, 0.5))
        T_surf = r.temperature + rng.normal(0, 4)
        rec = {"sample_id": idx, "N": r.N, "P": r.P, "K": r.K, "clay": clay, "salinity": salinity}
        thetas = []
        for d in DEPTHS:
            f = NUTRIENT_DEPTH[d]
            theta = np.clip(theta_top * (1 + 0.004 * d) + rng.normal(0, 0.01), 0.04, 0.5)
            T = {10: T_surf, 30: 0.8 * T_surf + 0.2 * 18, 60: 0.6 * T_surf + 0.4 * 18}[d]
            mag, ph = simulate_spectrum(r.N * f, r.P * f, r.K * f, theta, T, salinity, clay, rng)
            for i in range(16):
                rec[f"logZ_d{d}_f{i:02d}"] = np.log10(mag[i])
                rec[f"ph_d{d}_f{i:02d}"] = ph[i]
            rec[f"T_d{d}"] = T + rng.normal(0, 0.2)          # DS18B20 reading
            thetas.append(theta)
        rec["moisture"] = float(np.mean(thetas))
        rows.append(rec)
df = pd.DataFrame(rows)
df.to_csv("data/processed/soil_impedance_npk.csv", index=False)
print("dataset:", df.shape)
df[["N", "P", "K", "moisture", "salinity", "T_d10"]].describe().round(2)

# %%
# How do nitrogen, temperature and salinity change the spectrum?
r_ = np.random.default_rng(1)
fig, ax = plt.subplots(2, 3, figsize=(12, 6), sharex=True)
cases = [("Nitrogen", "N", [(20, "N=20"), (80, "N=80"), (140, "N=140")]),
         ("Temperature", "T", [(5, "T=5 °C"), (20, "T=20 °C"), (38, "T=38 °C")]),
         ("Salinity", "salinity", [(0.01, "0.01 S/m"), (0.08, "0.08 S/m"), (0.3, "0.30 S/m")])]
for c, (title, key, vals) in enumerate(cases):
    for k, (v, lab) in enumerate(vals):
        args = dict(N=60, P=50, K=40, theta=0.25, T=20, salinity=0.04, clay=0.2, rng=r_); args[key] = v
        mag, ph = simulate_spectrum(**args)
        ax[0, c].semilogx(FREQS, mag, "o-", ms=3, color=plt.cm.viridis(k / 2.5), label=lab)
        ax[1, c].semilogx(FREQS, ph, "o-", ms=3, color=plt.cm.viridis(k / 2.5))
    ax[0, c].set_title(f"Effect of {title}"); ax[0, c].legend(fontsize=8); ax[1, c].set_xlabel("Frequency [Hz]")
ax[0, 0].set_ylabel("|Z| [Ω]"); ax[1, 0].set_ylabel("Phase [°]")
savefig("fig1_spectra.png")

fig, ax = plt.subplots(1, 5, figsize=(15, 3))
for i, t in enumerate(TARGETS):
    ax[i].hist(df[t], bins=30, color="#1f5fa8", alpha=0.8); ax[i].set_title(f"{t} [{UNIT[t]}]")
ax[4].hist(df.salinity, bins=30, color="#c0392b", alpha=0.8); ax[4].set_title("Background salinity [S/m]")
savefig("fig2_dataset_hist.png")

# %% [markdown]
# **Key insight:** N, temperature and salinity *all* shift |Z|, so a single-frequency EC probe cannot tell them apart.
# But they change the **phase curve** differently, and a model that sees the whole spectrum can use that.
#
# ## 3. Features and test design
# * **EC-1k**: only |Z| at ~1 kHz at 3 depths (= a classical cheap EC probe) → 3 features
# * **Z**: full spectrum, 3 depths × 16 frequencies × (|Z|, phase) → 96 features
# * **Z+T**: spectrum + 3 temperatures → 99 features
#
# Two test sets:
# * **E1 random split** (80/20): normal accuracy.
# * **E2 condition-shift split**: train only on *mild* soils, test only on **hot (T > 30 °C) or saline (> 0.12 S/m)** soils → tests the research question.

# %%
Zcols = [c for c in df.columns if c.startswith(("logZ_", "ph_"))]
Tcols = ["T_d10", "T_d30", "T_d60"]
FEATS = {"EC-1k": [c for c in Zcols if c.startswith("logZ_") and c.endswith("f05")],
         "Z": Zcols, "Z+T": Zcols + Tcols}
Y = df[TARGETS].values

tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=0).split(df, groups=df.sample_id))
shifted = ((df.T_d10 > 30) | (df.salinity > 0.12)).values
te_s = np.where(shifted)[0]
tr_s = np.where(~shifted & ~df.sample_id.isin(set(df.sample_id[te_s])))[0]
SPLITS = {"random": (tr, te), "shift": (tr_s, te_s)}
for k, (a, b) in SPLITS.items():
    print(f"{k:7s} train={len(a)}  test={len(b)}")

# %% [markdown]
# ## 4. Models
# * **Ridge** – linear calibration (what simple sensors do).
# * **Random Forest** – strong classical non-linear baseline.
# * **Deep Kernel GP (DKL-GP)** – a small neural network turns the 99 inputs into 8 "smart" features; a Gaussian Process works on those features. Both are trained **together**. The GP also gives an **uncertainty σ**.
# * **MLP → INT8** – a tiny network (99-64-32-4) for the ESP32-C3; weights are converted to 8-bit integers (4× smaller).

# %%
class DKLGP(gpytorch.models.ExactGP):
    def __init__(self, x, y, lik, d_latent=8):
        super().__init__(x, y, lik)
        self.fe = nn.Sequential(nn.Linear(x.shape[-1], 64), nn.SiLU(),
                                nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, d_latent))
        self.scale = gpytorch.utils.grid.ScaleToBounds(-1.0, 1.0)
        self.mean = gpytorch.means.ConstantMean()
        self.cov = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel(ard_num_dims=d_latent))
    def forward(self, x):
        z = self.scale(self.fe(x))                       # deep kernel: k(g(x), g(x'))
        return gpytorch.distributions.MultivariateNormal(self.mean(z), self.cov(z))

GP_N, GP_ITERS = 1000, 100      # exact GP is O(n^3) -> train on a 1000-sample subset

def fit_predict_dkl(Xtr, ytr, Xte, seed=0):
    torch.manual_seed(seed)
    x, y = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr, dtype=torch.float32)
    lik = gpytorch.likelihoods.GaussianLikelihood()
    model = DKLGP(x, y, lik)
    model.train(); lik.train()
    opt = torch.optim.Adam([{"params": model.fe.parameters(), "weight_decay": 1e-4},
                            {"params": model.cov.parameters()}, {"params": model.mean.parameters()},
                            {"params": lik.parameters(), "lr": 0.05}], lr=0.01)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(lik, model)
    for _ in range(GP_ITERS):
        opt.zero_grad(); loss = -mll(model(x), y); loss.backward(); opt.step()
    model.eval(); lik.eval()
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        p = lik(model(torch.tensor(Xte, dtype=torch.float32)))
    return p.mean.numpy(), p.stddev.numpy()

class EdgeMLP(nn.Module):
    def __init__(self, d_in, d_out=4):
        super().__init__()
        self.l1, self.l2, self.l3 = nn.Linear(d_in, 64), nn.Linear(64, 32), nn.Linear(32, d_out)
    def forward(self, x):
        return self.l3(torch.relu(self.l2(torch.relu(self.l1(x)))))

def fit_mlp(Xtr, Ytr, epochs=150, seed=0):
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
    """INT8 post-training quantisation: int8 weights, int8 activations, int32 bias."""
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

# %% [markdown]
# ## 5. Training all experiments (~10 min on CPU)

# %%
results, preds = [], {}
for split, (tr_i, te_i) in SPLITS.items():
    for fs, cols in FEATS.items():
        xs, ys = StandardScaler().fit(df.iloc[tr_i][cols]), StandardScaler().fit(Y[tr_i])
        Xtr, Xte = xs.transform(df.iloc[tr_i][cols]), xs.transform(df.iloc[te_i][cols])
        Ytr, Yte = ys.transform(Y[tr_i]), Y[te_i]
        models = ["Ridge", "RF", "DKL-GP"] + (["MLP-FP32", "MLP-INT8"] if fs == "Z+T" else [])
        for name in models:
            t0, std = time.time(), None
            if name == "Ridge":
                P = Ridge(1.0).fit(Xtr, Ytr).predict(Xte)
            elif name == "RF":
                P = RandomForestRegressor(300, min_samples_leaf=2, n_jobs=-1, random_state=0).fit(Xtr, Ytr).predict(Xte)
            elif name == "DKL-GP":
                sub = np.random.default_rng(0).choice(len(Xtr), min(GP_N, len(Xtr)), replace=False)
                P, std = np.zeros((len(te_i), 4)), np.zeros((len(te_i), 4))
                for j in range(4):
                    P[:, j], std[:, j] = fit_predict_dkl(Xtr[sub], Ytr[sub, j], Xte)
                std = std * ys.scale_
            elif name == "MLP-FP32":
                mlp = fit_mlp(Xtr, Ytr)
                with torch.no_grad():
                    P = mlp(torch.tensor(Xte, dtype=torch.float32)).numpy()
            else:  # MLP-INT8
                q = quantize_mlp(mlp, Xtr)
                P = int8_forward(q, Xte)
                if split == "random":
                    edge = {"q": q, "x_mean": xs.mean_, "x_scale": xs.scale_,
                            "y_mean": ys.mean_, "y_scale": ys.scale_, "cols": cols}
            P = ys.inverse_transform(P)
            row = {"split": split, "features": fs, "model": name}
            for i, t in enumerate(TARGETS):
                row[f"R2_{t}"] = r2_score(Yte[:, i], P[:, i]); row[f"MAE_{t}"] = mean_absolute_error(Yte[:, i], P[:, i])
            row["R2_mean"] = np.mean([row[f"R2_{t}"] for t in TARGETS])
            results.append(row)
            preds[f"{split}|{fs}|{name}"] = {"y": Yte, "p": P, "std": std,
                                             "T": df.T_d10.values[te_i], "sal": df.salinity.values[te_i]}
            print(f"{split:6s} {fs:5s} {name:9s} " + " ".join(f"R2_{t}={row[f'R2_{t}']:.3f}" for t in TARGETS)
                  + f"  ({time.time() - t0:.0f}s)")

M = pd.DataFrame(results)
M.to_csv("results/metrics.csv", index=False)
pickle.dump(preds, open("results/predictions.pkl", "wb"))
pickle.dump(edge, open("results/edge_model_int8.pkl", "wb"))
def r(split, fs, model, t="mean", k="R2"):
    return M[(M.split == split) & (M.features == fs) & (M.model == model)].iloc[0][f"{k}_{t}"]

# %% [markdown]
# ## 6. Results
# ### 6.1 Accuracy on new samples (E1) and on hot / saline soils (E2)

# %%
M[M.features == "Z+T"].set_index(["split", "model"])[[f"R2_{t}" for t in TARGETS] + ["MAE_N"]].round(3)

# %%
MODELS = ["Ridge", "RF", "DKL-GP", "MLP-FP32", "MLP-INT8"]
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
for a, split in zip(ax, ["random", "shift"]):
    x = np.arange(4); w = 0.16
    for k, m in enumerate(MODELS):
        a.bar(x + (k - 2) * w, [r(split, "Z+T", m, t) for t in TARGETS], w, color=COL[m], label=m)
    a.set_xticks(x); a.set_xticklabels(TARGETS); a.set_ylim(0, 1.02)
    a.set_title("E1: random split" if split == "random" else "E2: hot / saline test soils")
ax[0].set_ylabel("R²"); ax[1].legend(ncol=3, fontsize=8, loc="lower right")
savefig("fig4_model_comparison.png")

d = preds["random|Z+T|DKL-GP"]
fig, ax = plt.subplots(1, 4, figsize=(15, 3.6))
idx = np.random.default_rng(0).choice(len(d["y"]), 300, replace=False)
for i, t in enumerate(TARGETS):
    ax[i].errorbar(d["y"][idx, i], d["p"][idx, i], yerr=2 * d["std"][idx, i], fmt="o", ms=2.5,
                   alpha=0.5, color="#1f5fa8", ecolor="#9ec1e6", elinewidth=0.7)
    lo, hi = d["y"][:, i].min(), d["y"][:, i].max(); ax[i].plot([lo, hi], [lo, hi], "k--", lw=1)
    ax[i].set_title(f"{t}: R²={r('random','Z+T','DKL-GP',t):.3f}"); ax[i].set_xlabel(f"True [{UNIT[t]}]")
ax[0].set_ylabel("Predicted (±2σ)")
savefig("fig6_pred_vs_true_dkl.png")

# %% [markdown]
# ### 6.2 Research question: can the model compensate temperature and salinity?

# %%
fig, ax = plt.subplots(figsize=(8, 3.8))
fsets = ["EC-1k", "Z", "Z+T"]
for k, m in enumerate(["Ridge", "RF", "DKL-GP"]):
    vals = [r("shift", f, m) for f in fsets]
    ax.bar(np.arange(3) + (k - 1) * 0.25, vals, 0.25, color=COL[m], label=m)
    for i, v in enumerate(vals):
        ax.text(i + (k - 1) * 0.25, max(v, 0) + 0.01, f"{v:.2f}", ha="center", fontsize=8)
ax.set_xticks(range(3)); ax.set_xticklabels(["Single-freq EC (1 kHz)", "Spectrum Z", "Spectrum + temperature"])
ax.set_ylabel("mean R² (N, P, K, θ)"); ax.set_ylim(0, 1.05); ax.legend()
ax.set_title("RQ: hot / saline test soils (never seen in training)")
savefig("fig5_rq_compensation.png")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
for m in ["Ridge", "RF", "DKL-GP"]:
    d = preds[f"shift|Z+T|{m}"]; err = np.abs(d["y"][:, 0] - d["p"][:, 0])
    for a, var, bins, lab in [(ax[0], d["T"], np.arange(0, 46, 4), "Soil temperature at 10 cm [°C]"),
                              (ax[1], d["sal"], np.linspace(0, 0.5, 11), "Background salinity [S/m]")]:
        b = np.digitize(var, bins); ks = [k for k in np.unique(b) if (b == k).sum() > 10]
        a.plot([var[b == k].mean() for k in ks], [err[b == k].mean() for k in ks], "o-", color=COL[m], label=m)
        a.set_xlabel(lab)
ax[0].set_ylabel("MAE of N [kg/ha]"); ax[0].legend()
ax[0].set_title("Nitrogen error vs temperature"); ax[1].set_title("Nitrogen error vs salinity")
savefig("fig7_error_vs_conditions.png")

print(f"N on hot/saline soils: DKL-GP R2={r('shift','Z+T','DKL-GP','N'):.2f} | RF {r('shift','Z+T','RF','N'):.2f} "
      f"| Ridge {r('shift','Z+T','Ridge','N'):.2f} | 1-kHz EC + DKL {r('shift','EC-1k','DKL-GP','N'):.2f}")

# %% [markdown]
# ### 6.3 Uncertainty of the DKL-GP
# If σ is well calibrated, about **95 %** of errors should be inside ±2σ.

# %%
from scipy.stats import norm
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5)); ks = np.linspace(0.1, 3, 30)
for key, lab, c in [("random|Z+T|DKL-GP", "random split", "#1f5fa8"), ("shift|Z+T|DKL-GP", "shift split", "#c0392b")]:
    d = preds[key]; e = np.abs(d["y"][:, 0] - d["p"][:, 0])
    ax[0].plot(ks, [(e <= k * d["std"][:, 0]).mean() for k in ks], color=c, label=lab)
    ax[1].scatter(d["std"][:, 0], e, s=3, alpha=0.3, color=c, label=lab)
    print(f"{lab}: ±2σ coverage = {(e <= 2 * d['std'][:, 0]).mean():.3f}, mean σ_N = {d['std'][:, 0].mean():.1f} kg/ha, "
          f"MAE_N = {e.mean():.1f}, corr(σ, |err|) = {np.corrcoef(e, d['std'][:, 0])[0, 1]:.2f}")
ax[0].plot(ks, 2 * norm.cdf(ks) - 1, "k--", label="ideal")
ax[0].set_xlabel("k (interval ±kσ)"); ax[0].set_ylabel("coverage"); ax[0].legend(fontsize=8)
ax[0].set_title("Uncertainty calibration (N)")
ax[1].set_xlabel("predicted σ of N [kg/ha]"); ax[1].set_ylabel("|error| [kg/ha]"); ax[1].legend(fontsize=8)
ax[1].set_title("Absolute error vs predicted uncertainty")
savefig("fig10_uncertainty.png")

# %% [markdown]
# ### 6.4 Edge model: FP32 vs INT8

# %%
fig, ax = plt.subplots(figsize=(6.5, 3.5)); x = np.arange(4)
for k, m in enumerate(["DKL-GP", "MLP-FP32", "MLP-INT8"]):
    ax.bar(x + (k - 1) * 0.27, [r("random", "Z+T", m, t) for t in TARGETS], 0.27, color=COL[m], label=m)
ax.set_xticks(x); ax.set_xticklabels(TARGETS); ax.set_ylim(0, 1.02); ax.set_ylabel("R²"); ax.legend(fontsize=8)
ax.set_title("Edge model: FP32 (34 kB) vs INT8 (8.7 kB)")
savefig("fig8_quantization.png")

# %% [markdown]
# ## 7. Energy per measurement cycle (mJ)
# `E = V · I · t` for each phase of one cycle. Currents are typical datasheet values (ESP32-C3, AD5940, DS18B20);
# they will be replaced by INA219 measurements in the final stage.
#
# * **Cloud**: send all 99 raw values over Wi-Fi every cycle.
# * **Edge**: run the INT8 model on the ESP32-C3 and send 4 results over ESP-NOW.

# %%
V, ETA, MACS = 3.3, 0.85, 99 * 64 + 64 * 32 + 32 * 4
I_CPU, I_AFE, I_DS, SLEEP_uA = 22.0, 6.5, 4.5, 8           # mA, mA, mA (3 sensors), µA
def cycle(scn):
    ph = {"Boot / wake": (I_CPU, 0.30),
          "Impedance sweep": (I_CPU + I_AFE, 3 * 16 * 0.015),
          "Temperature": (I_CPU + I_DS, 0.19)}
    if scn == "Cloud":
        ph["Radio TX"] = (110.0, 1.8)                           # Wi-Fi connect + MQTT
    else:
        ph["INT8 inference"] = (I_CPU, 0.004 + MACS * 1e-6)     # ~1 µs per MAC in MicroPython
        ph["Radio TX"] = (120.0, 0.025)                         # ESP-NOW, 32 bytes
    E = {k: V * i * 1e-3 * t / ETA * 1e3 for k, (i, t) in ph.items()}   # mJ
    return E, sum(t for _, t in ph.values())
def budget(E_mJ, t_act, period=900, panel_W=0.5, psh=3.0, batt_mAh=2600):
    n = 86400 / period
    batt_J = batt_mAh * 1e-3 * 3.7 * 3600 * 0.8
    E_day = n * (E_mJ * 1e-3 + V * SLEEP_uA * 1e-6 * (period - t_act) / ETA) + batt_J * 0.001   # + self-discharge
    harvest = panel_W * psh * 3600 * 0.7
    return {"E_day_J": E_day, "harvest_J": harvest, "surplus_ratio": harvest / E_day,
            "autonomy_days_no_sun": batt_J / E_day, "avg_power_mW": E_day / 86.4}
ENERGY = {}
for s in ["Cloud", "Edge"]:
    Ep, t = cycle(s); tot = sum(Ep.values())
    ENERGY[s] = {"phases_mJ": Ep, "total_mJ": tot, "active_s": t, "budget": budget(tot, t)}
json.dump(ENERGY, open("results/energy.json", "w"), indent=2)
pd.DataFrame({s: {"mJ / cycle": v["total_mJ"], "active s": v["active_s"], "avg mW": v["budget"]["avg_power_mW"],
                  "solar surplus ×": v["budget"]["surplus_ratio"], "days without sun": v["budget"]["autonomy_days_no_sun"]}
              for s, v in ENERGY.items()}).T.round(2)

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 3.4), gridspec_kw={"width_ratios": [1.4, 1]})
phases = ["Boot / wake", "Impedance sweep", "Temperature", "INT8 inference", "Radio TX"]
left = np.zeros(2)
for k, p in enumerate(phases):
    v = np.array([ENERGY[s]["phases_mJ"].get(p, 0) for s in ENERGY])
    ax[0].barh(list(ENERGY), v, left=left, color=plt.cm.tab10(k), label=p); left += v
for i, s in enumerate(ENERGY):
    ax[0].text(left[i] + 10, i, f"{ENERGY[s]['total_mJ']:.0f} mJ", va="center")
ax[0].set_xlabel("Energy per measurement cycle [mJ]"); ax[0].legend(fontsize=7, loc="upper right")
ax[0].set_title("Energy per cycle (15-min period)")
ax[1].bar(list(ENERGY), [ENERGY[s]["budget"]["E_day_J"] for s in ENERGY], color="#c0392b", label="used / day")
ax[1].axhline(ENERGY["Edge"]["budget"]["harvest_J"], color="#e0a040", ls="--", label="0.5 W panel (3 sun-hours)")
ax[1].set_yscale("log"); ax[1].set_ylabel("Energy per day [J]"); ax[1].legend(fontsize=8)
ax[1].set_title("Daily solar energy budget")
savefig("fig9_energy.png")

# %% [markdown]
# ## 8. Export the INT8 model to MicroPython (ESP32-C3)
# The weights are written to `micropython/model_weights.py`. The function below is **the same pure-Python code**
# that runs on the microcontroller (`micropython/edge_infer.py`); we check that it gives the same answer as NumPy.

# %%
q = edge["q"]
lines = ['"""Auto-generated INT8 MLP 99-64-32-4"""',
         "X_MEAN = %r" % [round(float(v), 6) for v in edge["x_mean"]],
         "X_SCALE = %r" % [round(float(v), 6) for v in edge["x_scale"]],
         "Y_MEAN = %r" % [round(float(v), 6) for v in edge["y_mean"]],
         "Y_SCALE = %r" % [round(float(v), 6) for v in edge["y_scale"]],
         "S_IN = %r" % float(q["s_in"]), "LAYERS = []"]
for L in q["layers"]:
    lines.append("LAYERS.append({'n_in': %d, 'n_out': %d, 'W': bytes(%r), 'b': %r, 's_w': %r, 's_in': %r, 's_out': %r})"
                 % (L["Wq"].shape[1], L["Wq"].shape[0], [int(v) for v in (L["Wq"].astype(np.int16) & 0xFF).flatten()],
                    [int(v) for v in L["bq"]], float(L["s_w"]), float(L["s_in"]), float(L["s_out"])))
open("micropython/model_weights.py", "w").write("\n".join(lines) + "\n")
n_bytes = sum(L["Wq"].size + 4 * L["bq"].size for L in q["layers"])
print(f"model size: {n_bytes} bytes = {n_bytes / 1024:.1f} kB")

def mp_predict(features, MW):            # identical to micropython/edge_infer.py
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

MW = {}; exec(open("micropython/model_weights.py").read(), MW)
x0 = df[edge["cols"]].values[0]
ref = int8_forward(q, ((x0 - edge["x_mean"]) / edge["x_scale"])[None])[0] * edge["y_scale"] + edge["y_mean"]
print("MicroPython-style prediction [N, P, K, θ]:", np.round(mp_predict(list(x0), MW), 2))
print("NumPy reference                         :", np.round(ref, 2))
print("ground truth                            :", df[TARGETS].values[0].round(2))

# %% [markdown]
# ## 9. Summary (mid-term)

# %%
print(f"""
E1 random split  (DKL-GP, Z+T): R2 N={r('random','Z+T','DKL-GP','N'):.2f}  K={r('random','Z+T','DKL-GP','K'):.2f}  moisture={r('random','Z+T','DKL-GP','moisture'):.2f}  P={r('random','Z+T','DKL-GP','P'):.2f}
E2 hot / saline  (DKL-GP, Z+T): R2 N={r('shift','Z+T','DKL-GP','N'):.2f}  K={r('shift','Z+T','DKL-GP','K'):.2f}  moisture={r('shift','Z+T','DKL-GP','moisture'):.2f}  P={r('shift','Z+T','DKL-GP','P'):.2f}
Single-frequency EC on hot / saline soils: mean R2 = {r('shift','EC-1k','DKL-GP'):.2f}
INT8 edge model: {n_bytes/1024:.1f} kB, max R2 loss vs FP32 = {max(abs(r('random','Z+T','MLP-FP32',t) - r('random','Z+T','MLP-INT8',t)) for t in TARGETS):.3f}
Energy per cycle: Edge {ENERGY['Edge']['total_mJ']:.0f} mJ vs Cloud {ENERGY['Cloud']['total_mJ']:.0f} mJ
""")

# %%
# Download everything (Colab only)
if "google.colab" in sys.modules:
    import shutil
    from google.colab import files
    os.makedirs("export", exist_ok=True)
    for d in ["data", "results", "figures", "micropython"]:
        shutil.copytree(d, f"export/{d}", dirs_exist_ok=True)
    shutil.make_archive("soil_edgeai_results", "zip", "export")
    files.download("soil_edgeai_results.zip")
