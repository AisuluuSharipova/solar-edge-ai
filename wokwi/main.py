"""
main.py - ESP32-C3 solar soil node, Wokwi simulation build (MicroPython)

Measurement cycle (real node: every 15 min, deep sleep in between):
  wake -> impedance sweep 3 depths x 16 freq (AD5940; here: replayed test spectra)
       -> 3x DS18B20 soil temperature (simulated sensors in Wokwi, GPIO4/5/6)
       -> INT8 MLP inference on the chip -> 32-byte ESP-NOW packet -> sleep

Wokwi controls
  * potentiometer (GPIO2) selects which of the 5 test samples is "in the soil"
  * click a DS18B20 and change its temperature -> the prediction reacts
  * green LED (GPIO7) is on while the node is awake
"""
import time, struct
import machine
import edge_infer
from test_vectors import SAMPLES

SIMULATION = True            # False on the real node -> machine.deepsleep()
PERIOD_S = 15 * 60
SIM_PERIOD_S = 5
TEMP_PINS = (4, 5, 6)        # DS18B20 at 10 / 30 / 60 cm
SELECT_PIN = 2               # potentiometer (ADC)
LED_PIN = 7
GATEWAY = b'\xff\xff\xff\xff\xff\xff'

led = machine.Pin(LED_PIN, machine.Pin.OUT)


def impedance_sweep(idx):
    """Real node: AD5940 over SPI + CD4051 depth mux.
    Simulation: spectrum of a held-out WoSIS-based test sample (96 values)."""
    return SAMPLES[idx]['spec']


def select_sample():
    try:
        adc = machine.ADC(machine.Pin(SELECT_PIN))
        try:
            adc.atten(machine.ADC.ATTN_11DB)
        except Exception:
            pass
        v = adc.read_u16()
        return min(len(SAMPLES) - 1, v * len(SAMPLES) // 65536)
    except Exception:
        return 0


def read_temperatures(default):
    temps = []
    try:
        import onewire, ds18x20
        sensors = []
        for p in TEMP_PINS:
            ds = ds18x20.DS18X20(onewire.OneWire(machine.Pin(p)))
            sensors.append((ds, ds.scan()))
        for ds, roms in sensors:
            if roms:
                ds.convert_temp()
        time.sleep_ms(750)
        for k, (ds, roms) in enumerate(sensors):
            temps.append(ds.read_temp(roms[0]) if roms else default[k])
    except Exception as e:
        print('DS18B20 not available (%s), using stored temperatures' % e)
        temps = list(default)
    return temps


def send(pkt):
    try:
        import network, espnow
        sta = network.WLAN(network.STA_IF); sta.active(True)
        e = espnow.ESPNow(); e.active(True)
        try:
            e.add_peer(GATEWAY)
        except OSError:
            pass
        e.send(GATEWAY, pkt)
        sta.active(False)
        return 'ESP-NOW'
    except Exception:
        return 'not simulated (printed only)'


def cycle(n):
    led.value(1)
    t0 = time.ticks_ms()
    idx = select_sample()
    s = SAMPLES[idx]
    spec = impedance_sweep(idx)
    temps = read_temperatures(s['T'])
    t1 = time.ticks_ms()
    N, P, K, th = edge_infer.predict(spec + temps)
    t2 = time.ticks_ms()
    pkt = struct.pack('<7f2H', N, P, K, th, temps[0], temps[1], temps[2],
                      time.ticks_diff(t1, t0) & 0xFFFF, time.ticks_diff(t2, t1) & 0xFFFF)
    via = send(pkt)
    led.value(0)
    print('--- cycle %d | sample %d ---' % (n, idx))
    print('soil T [C] 10/30/60 cm : %.1f %.1f %.1f  (dataset: %s)' % (temps[0], temps[1], temps[2], s['T']))
    print('predicted  N=%.2f g/kg  P2O5=%.0f mg/kg  K2O=%.0f mg/kg  moisture=%.3f' % (N, P, K, th))
    print('true       N=%.2f g/kg  P2O5=%.0f mg/kg  K2O=%.0f mg/kg  moisture=%.3f' % tuple(s['true']))
    print('measure %d ms | inference %d ms | packet %d bytes %s | radio: %s'
          % (time.ticks_diff(t1, t0), time.ticks_diff(t2, t1), len(pkt), pkt.hex(), via))


print('Solar edge-AI soil node (ESP32-C3) - Wokwi simulation')
n = 0
while True:
    n += 1
    cycle(n)
    if SIMULATION:
        time.sleep(SIM_PERIOD_S)
    else:
        machine.deepsleep(PERIOD_S * 1000)
