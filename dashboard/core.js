// core.js - JavaScript port of the project's sensor simulator and the INT8 MLP that runs on the ESP32-C3.
// Same equations as Soil_EdgeAI_Final_Colab.ipynb (spectrum, soil_temp) and wokwi/edge_infer.py (predict).
const CORE = (() => {
  const CELL_K = 25.0, EPS0 = 8.854e-12, RHO_B = 1.35;
  const FREQS = Array.from({length: 16}, (_, j) => 10 ** (2 + 3 * j / 15));

  // Topp equation, inverted (theta -> relative permittivity), like np.interp on a 2000-point grid
  const EGRID = Array.from({length: 2000}, (_, i) => 2 + 78 * i / 1999);
  const TGRID = EGRID.map(e => -5.3e-2 + 2.92e-2 * e - 5.5e-4 * e ** 2 + 4.3e-6 * e ** 3);
  function toppEps(th) {
    if (th <= TGRID[0]) return EGRID[0];
    for (let i = 1; i < 2000; i++) if (TGRID[i] >= th)
      return EGRID[i - 1] + (th - TGRID[i - 1]) * (EGRID[i] - EGRID[i - 1]) / (TGRID[i] - TGRID[i - 1]);
    return EGRID[1999];
  }
  // complex helpers [re, im]
  const add = (a, b) => [a[0] + b[0], a[1] + b[1]];
  const inv = a => { const d = a[0] * a[0] + a[1] * a[1]; return [a[0] / d, -a[1] / d]; };
  const cpe = (Q, a, w) => { const m = Q * w ** a, ph = a * Math.PI / 2; return inv([m * Math.cos(ph), m * Math.sin(ph)]); };

  // equivalent circuit CPE0-p(R0-p(R1,CPE1),C1)  (impedance.py)
  function impedance(Nmin, Pav, Kav, th, T, ece, clay, cec) {
    const toMgL = RHO_B / th;
    const tds = (Nmin * 4.43 * 0.6 + Kav * 0.83 * 0.08 + Pav * 0.44 * 0.02) * toMgL;
    const sigW = (tds / 640 * 0.1 + ece * 0.1 * 0.45 / th + 0.005) * (1 + 0.0191 * (T - 25));
    const sigB = sigW * th ** 1.8 + 0.0006 * cec * (1 + 0.02 * (T - 25));
    const R0 = CELL_K / sigB;
    const m = 0.06 + 0.004 * clay + 0.35 * Kav / (Kav + 20 * Nmin + 200);
    const tau = 2e-4 * (1 + clay / 40) * (1 + Nmin / 60) * Math.exp(-0.03 * (T - 25)) / (1 + 2 * ece);
    const alpha = 0.5 + 0.004 * clay;
    const Rinf = R0 * (1 - m), R1 = R0 * m, Q1 = tau ** alpha / R1;
    const Cg = EPS0 * toppEps(th) / CELL_K, Qe = 2e-6 * (1 + 30 * sigW);
    return FREQS.map(f => {
      const w = 2 * Math.PI * f;
      const arm = add([Rinf, 0], inv(add([1 / R1, 0], inv(cpe(Q1, alpha, w)))));
      return add(cpe(Qe, 0.8, w), inv(add(inv(arm), [0, w * Cg])));
    });
  }

  // one probe reading at one depth -> 32 features (log10|Z|, phase deg per frequency), with sensor noise
  function spectrumFeatures(args, rnd) {
    const Z = impedance(...args);
    let mag = Z.map(z => Math.hypot(z[0], z[1]));
    let ph = Z.map(z => Math.atan2(z[1], z[0]) * 180 / Math.PI);
    if (rnd) {
      mag = mag.map(v => v * (1 + rnd() * 0.01));
      ph = ph.map(v => v + rnd() * 0.5);
      const lsb = Math.max(...mag) / 4095;
      mag = mag.map(v => Math.round(v / lsb) * lsb);                 // 12-bit ADC
    }
    const out = [];
    for (let j = 0; j < 16; j++) out.push(Math.log10(mag[j]), ph[j]);
    return out;
  }

  // soil temperature at depth z (cm) from Bishkek air temperature (PVGIS TMY), as in the notebook
  function soilTemp(W, z, i) {
    const annual = W.Tmean + (W.dm[i] - W.Tmean) * Math.exp(-z / 200);
    const daily = (W.Ta[i] - W.dm[i]) * Math.exp(-z / 12);
    const sun = 8 * W.ghi[i] / 1000 * Math.exp(-z / 12);
    return Math.max(annual + daily + sun, 1.0);
  }

  // INT8 MLP 99-64-32-4, integer arithmetic exactly as edge_infer.py on the ESP32-C3
  function predict(M, x) {
    const q = (v, s) => { const k = Math.round(v / s); return k > 127 ? 127 : k < -127 ? -127 : k; };
    let xq = x.map((v, i) => q((v - M.x_mean[i]) / M.x_scale[i], M.s_in));
    M.layers.forEach((L, n) => {
      const last = n === M.layers.length - 1, out = [], s = L.s_w * L.s_in;
      for (let o = 0; o < L.n_out; o++) {
        let acc = L.b[o];
        for (let i = 0; i < L.n_in; i++) acc += L.W[o * L.n_in + i] * xq[i];
        const real = acc * s;
        out.push(last ? real : q(real > 0 ? real : 0, L.s_out));
      }
      xq = out;
    });
    return xq.map((v, j) => v * M.y_scale[j] + M.y_mean[j]);
  }

  // moisture of one depth from the field's "wetness" (0 = wilting point, 1 = field capacity)
  function theta(d, wet, i) {
    const wp = 0.03 + 0.004 * d.clay + 0.001 * d.oc, fc = 0.12 + 0.0055 * d.clay + 0.002 * d.oc;
    return Math.min(0.5, Math.max(0.04, wp + wet * (fc - wp) * (1 + 0.1 * i)));
  }

  // one full measurement cycle of the node: 3 depths x 16 frequencies + 3 temperatures -> prediction
  function cycle(M, field, s, rnd) {
    const feats = [], th = [];
    field.d.forEach((d, i) => {
      const t = theta(d, s.wet, i); th.push(t);
      feats.push(...spectrumFeatures([d.N * 1000 * s.fmin, field.P * [1, 0.7, 0.45][i], field.K * (1 - 0.2 * i),
        t, s.T[i], s.ece * (1 + 0.15 * i), d.clay, d.cec], rnd));
    });
    const Tm = s.T.map(v => v + (rnd ? rnd() * 0.2 : 0));          // DS18B20 noise
    return {pred: predict(M, feats.concat(Tm)), moisture: th.reduce((a, b) => a + b) / 3, feats: feats.concat(Tm)};
  }

  return {FREQS, impedance, spectrumFeatures, soilTemp, predict, theta, cycle};
})();
if (typeof module !== "undefined") module.exports = CORE;
