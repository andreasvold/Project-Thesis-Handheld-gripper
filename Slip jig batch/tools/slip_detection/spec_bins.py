#!/usr/bin/env python3
"""Set labeling.window_size and the spectral-power bands in config.json.

Edit the settings below and run:
    python spec_bins.py
"""

import json
import math
import shutil
from pathlib import Path

import numpy as np

# ---------------- settings ----------------
CONFIG_PATH = Path(__file__).with_name("config.json")
SENSOR = "accel"      # Use None to edit the shared piezo/default settings.
WINDOW_SIZE = 128        # samples per window
LOW_HZ = 100              # lowest band edge
HIGH_HZ = 400           # highest band edge (max = sample_rate / 2)
BINS_PER_BAND = 5       # FFT bins covered by each band (1 = narrowest possible)
# ------------------------------------------


def main() -> None:
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8-sig"))
    spectral = cfg["detection"]["train"]["spectral_power"]
    if SENSOR is None:
        target = spectral
        target_name = "default"
    else:
        sensor_overrides = spectral.get("sensor_overrides", {})
        target = sensor_overrides.get(SENSOR)
        if not isinstance(target, dict):
            raise SystemExit(
                f"no spectral-power override configured for sensor {SENSOR!r}"
            )
        target_name = SENSOR
    sample_rate = float(target.get("sample_rate_hz", spectral["sample_rate_hz"]))
    nyquist = sample_rate / 2
    resolution = sample_rate / WINDOW_SIZE

    if WINDOW_SIZE < 2 or BINS_PER_BAND < 1:
        raise SystemExit("WINDOW_SIZE must be >= 2 and BINS_PER_BAND >= 1")
    if not 0 <= LOW_HZ < HIGH_HZ <= nyquist:
        raise SystemExit(f"need 0 <= LOW_HZ < HIGH_HZ <= {nyquist:g} Hz")

    # Work in whole FFT bins so band edges are exact multiples of the resolution.
    low_bin = math.ceil(LOW_HZ / resolution - 1e-9)
    high_bin = math.floor(HIGH_HZ / resolution + 1e-9)
    band_count = (high_bin - low_bin) // BINS_PER_BAND
    if band_count < 1:
        raise SystemExit(
            f"range {LOW_HZ}-{HIGH_HZ} Hz is too narrow for "
            f"{BINS_PER_BAND} bin(s) of {resolution:g} Hz each"
        )

    bands = []
    for i in range(band_count):
        a = (low_bin + i * BINS_PER_BAND) * resolution
        b = a + BINS_PER_BAND * resolution
        bands.append(
            {"name": f"{round(a)}_{round(b)}Hz", "low_hz": a, "high_hz": b}
        )
    names = [band["name"] for band in bands]
    if len(names) != len(set(names)):
        for band in bands:
            band["name"] = f"{band['low_hz']:g}_{band['high_hz']:g}Hz".replace(".", "p")

    # Same inclusion rule as the pipeline: [low, high), last band includes Nyquist.
    freqs = np.fft.rfftfreq(WINDOW_SIZE, d=1.0 / sample_rate)
    for band in bands:
        includes_nyquist = math.isclose(band["high_hz"], nyquist)
        in_band = (freqs >= band["low_hz"]) & (
            freqs <= band["high_hz"] if includes_nyquist else freqs < band["high_hz"]
        )
        if not in_band.any():
            raise SystemExit(f"band {band['name']} contains no FFT bins")

    shutil.copyfile(CONFIG_PATH, CONFIG_PATH.with_suffix(".json.bak"))
    cfg["labeling"]["window_size"] = WINDOW_SIZE
    target["bands"] = bands
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    print(f"sensor = {target_name}, sample_rate = {sample_rate:g} Hz")
    print(f"window_size = {WINDOW_SIZE} ({1000 * WINDOW_SIZE / sample_rate:g} ms), "
          f"resolution = {resolution:g} Hz")
    print(f"{len(bands)} bands from {bands[0]['low_hz']:g} to {bands[-1]['high_hz']:g} Hz, "
          f"{BINS_PER_BAND} bin(s) each")
    print(f"backup: {CONFIG_PATH.with_suffix('.json.bak')}")


if __name__ == "__main__":
    main()