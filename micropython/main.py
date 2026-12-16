"""
main.py - ESP32-C3 solar soil node firmware (MicroPython)

Cycle (every 15 min):
  wake -> impedance sweep (3 depths x 16 freq, AD5940 via SPI, CD4051 mux)
       -> 3x DS18B20 temperature -> INT8 MLP inference
       -> ESP-NOW packet to gateway -> deep sleep

MID-TERM STATUS: the measurement driver (ad5940_sweep) is a stub that replays
rows of the simulated dataset; hardware driver is planned for the final stage.
"""
import time, struct
import machine
import edge_infer

PERIOD_S = 15 * 60
GATEWAY_MAC = b'\xff\xff\xff\xff\xff\xff'     # broadcast until paired
FREQS = [100 * (1000 ** (i / 15)) for i in range(16)]   # 100 Hz .. 100 kHz
MUX_PINS = (2, 3)                              # CD4051 select lines -> depth 10/30/60 cm
ONEWIRE_PIN = 4
BATT_ADC_PIN = 0


def ad5940_sweep(depth_idx):
    """Return (log10|Z| list, phase-deg list) for 16 frequencies.
    TODO(final): real AD5940 SPI driver. Stub: replay from flash."""
    try:
        with open('replay.csv') as f:
            row = f.readline().split(',')
        vals = [float(v) for v in row]
        return vals[depth_idx * 16:(depth_idx + 1) * 16], vals[48 + depth_idx * 16:48 + (depth_idx + 1) * 16]
    except OSError:
        return [3.0] * 16, [-10.0] * 16


def select_depth(d):
    for k, p in enumerate(MUX_PINS):
        machine.Pin(p, machine.Pin.OUT).value((d >> k) & 1)


def read_temperatures():
    try:
        import onewire, ds18x20
        ds = ds18x20.DS18X20(onewire.OneWire(machine.Pin(ONEWIRE_PIN)))
        roms = ds.scan()
        ds.convert_temp()
        time.sleep_ms(190)                      # 10-bit resolution
        t = [ds.read_temp(r) for r in roms[:3]]
        return t + [t[-1] if t else 20.0] * (3 - len(t))
    except Exception:
        return [20.0, 20.0, 20.0]


def battery_voltage():
    adc = machine.ADC(machine.Pin(BATT_ADC_PIN))
    adc.atten(machine.ADC.ATTN_11DB)
    return adc.read_uv() * 2 / 1e6              # 1:1 divider


def send(payload):
    import network, espnow
    sta = network.WLAN(network.STA_IF); sta.active(True)
    e = espnow.ESPNow(); e.active(True)
    try:
        e.add_peer(GATEWAY_MAC)
    except OSError:
        pass
    e.send(GATEWAY_MAC, payload)
    sta.active(False)


def cycle():
    t0 = time.ticks_ms()
    logz, ph = [], []
    for d in range(3):
        select_depth(d)
        z, p = ad5940_sweep(d)
        logz += z; ph += p
    temps = read_temperatures()
    t1 = time.ticks_ms()
    N, P, K, theta = edge_infer.predict(logz + ph + temps)
    t2 = time.ticks_ms()
    vb = battery_voltage()
    # 7 x float32 + 2 x uint16 timing = 32 bytes
    pkt = struct.pack('<7f2H', N, P, K, theta, temps[0], vb, 0.0,
                      time.ticks_diff(t1, t0), time.ticks_diff(t2, t1))
    send(pkt)
    print('N=%.1f P=%.1f K=%.1f theta=%.3f  meas=%dms infer=%dms'
          % (N, P, K, theta, time.ticks_diff(t1, t0), time.ticks_diff(t2, t1)))


cycle()
machine.deepsleep(PERIOD_S * 1000)
