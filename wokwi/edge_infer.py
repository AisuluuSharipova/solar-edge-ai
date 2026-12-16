"""
edge_infer.py - INT8 MLP inference for MicroPython on ESP32-C3
(also runs unchanged on CPython for verification).

int8 weights x int8 activations -> int32 accumulator -> requantise -> ReLU
"""
import model_weights as MW


def _quant(v, s):
    q = int(round(v / s))
    return 127 if q > 127 else (-127 if q < -127 else q)


def _layer(xq, L, last):
    W, b, n_in, n_out = L['W'], L['b'], L['n_in'], L['n_out']
    scale = L['s_w'] * L['s_in']
    out = []
    for o in range(n_out):
        acc = b[o]
        base = o * n_in
        for i in range(n_in):
            w = W[base + i]
            if w > 127:
                w -= 256                      # bytes -> signed int8
            acc += w * xq[i]
        real = acc * scale
        if last:
            out.append(real)
        else:
            out.append(_quant(real if real > 0 else 0.0, L['s_out']))
    return out


def predict(features):
    """features: 99 raw values (48 log|Z|, 48 phase, 3 temperatures).
    returns [N g/kg, P2O5 mg/kg, K2O mg/kg, volumetric moisture m3/m3]"""
    xq = [_quant((features[i] - MW.X_MEAN[i]) / MW.X_SCALE[i], MW.S_IN)
          for i in range(len(features))]
    n = len(MW.LAYERS)
    for k, L in enumerate(MW.LAYERS):
        xq = _layer(xq, L, k == n - 1)
    return [xq[j] * MW.Y_SCALE[j] + MW.Y_MEAN[j] for j in range(len(xq))]
