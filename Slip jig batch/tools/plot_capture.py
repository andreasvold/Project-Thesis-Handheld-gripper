#!/usr/bin/env python3
"""
Plot a capture saved by capture.py (or a raw dump copied from a terminal).

  python plot_capture.py                          newest capture, all sensors
  python plot_capture.py --sensors piezo          only the piezo
  python plot_capture.py --sensors accel --window 0 2.5
  python plot_capture.py --raw                    raw counts instead of g / V
  python plot_capture.py --stats                  timing and value statistics, no plot
  python plot_capture.py captures/capture_x.txt --save out.png --no-show
  python plot_capture.py --name mytest            save as tools/plots/capture/mytest.png
  python plot_capture.py --no-save                do not save plots automatically

The capture, FFT, and spectrogram figures are saved automatically to their
respective folders under tools/plots/, using the capture file's name.
Use --name to choose another name, or --no-save to turn automatic saving off.
"""
import argparse
import glob
import os
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CAPTURE_DIR = os.path.join(HERE, "captures")
PLOTS_DIR = os.path.join(HERE, "plots")
CONDITIONS = ("wet", "dry", "ice cube")


class SensorCapture:
    """One #SENSOR ... #END block of a capture file."""

    def __init__(self, name, meta, columns, data):
        self.name = name
        self.meta = meta              # key=value pairs from the #SENSOR line
        self.columns = columns        # e.g. ["t_us", "ax", "ay", "az"]
        self.data = data              # float array, shape (N, len(columns))

    @property
    def t(self):
        """Seconds since the start of the capture."""
        divisor = 1e3 if self.columns[0] == "t_ms" else 1e6
        return self.data[:, 0] / divisor

    @property
    def channels(self):
        return self.columns[1:]

    @property
    def unit(self):
        return str(self.meta.get("unit", "counts"))

    def values(self, raw=False):
        """Shape (N, channels). Physical units (g, V) unless raw=True."""
        v = self.data[:, 1:]
        if raw:
            return v
        return v * float(self.meta.get("scale", 1.0))


def sampling_rate_label(cap):
    """Return the nominal rate, or estimate it from timestamps when absent."""
    rate = cap.meta.get("rate_hz")
    if rate is not None:
        return f"nominal {rate} Hz"

    t = cap.t
    if len(t) >= 2 and t[-1] > t[0]:
        rate = (len(t) - 1) / (t[-1] - t[0])
        return f"measured {rate:.1f} Hz"
    return "rate unavailable"


def _parse_value(text):
    for convert in (int, float):
        try:
            return convert(text)
        except ValueError:
            pass
    return text


def _make_capture(name, meta, columns, rows):
    if not columns or not rows:
        print(f"warning: sensor '{name}' has no data", file=sys.stderr)
        return None
    good = [r for r in rows if len(r) == len(columns)]
    return SensorCapture(name, meta, columns, np.array(good, dtype=float))


def parse_capture(path):
    """Return {sensor_name: SensorCapture} in the order they appear in the file."""
    sensors = {}
    name, meta, columns, rows = None, {}, None, []
    skipped = 0

    with open(path, encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue

            if line.startswith("#SENSOR "):
                tokens = line.split()
                name = tokens[1]
                meta = {}
                for tok in tokens[2:]:
                    if "=" in tok:
                        key, value = tok.split("=", 1)
                        meta[key] = _parse_value(value)
                columns, rows = None, []

            elif (line == "#END" or line.startswith("#END ")) and name is not None:
                cap = _make_capture(name, meta, columns, rows)
                if cap is not None and name == "aruco":
                    if "dx" in cap.columns[1:]:
                        dx_index = cap.columns.index("dx")
                        cap.columns = [cap.columns[0], "dx"]
                        cap.data = cap.data[:, [0, dx_index]]
                    else:
                        print("warning: ArUco sensor has no dx column; skipping it",
                              file=sys.stderr)
                        cap = None
                if cap is not None:
                    sensors[name] = cap
                name = None

            elif name is not None:
                if columns is None:
                    columns = line.split(",")
                else:
                    try:
                        rows.append([float(x) for x in line.split(",")])
                    except ValueError:
                        skipped += 1

    if skipped:
        print(f"warning: skipped {skipped} malformed line(s)", file=sys.stderr)
    return sensors


def newest_capture(condition=None):
    folder = os.path.join(CAPTURE_DIR, condition) if condition else CAPTURE_DIR
    files = glob.glob(os.path.join(folder, "**", "*.txt"), recursive=True)
    if not files:
        sys.exit(f"No captures found in {folder}. Run capture.py first.")
    return max(files, key=os.path.getmtime)


def condition_for_capture(capture_path, condition=None):
    """Use an explicit condition, or infer it from captures/<condition>/."""
    if condition:
        return condition
    parent = os.path.basename(os.path.dirname(os.path.abspath(capture_path)))
    return parent if parent in CONDITIONS else None


# ---------------------------------------------------------------------
# Saving plots (shared with plot_fft.py and plot_spectrogram.py)
# ---------------------------------------------------------------------
def make_plot_path(kind, capture_path, name=None, condition=None):
    """
    Path for a saved plot. By default it uses the capture file's name, so
    captures/capture_x.txt -> plots/fft/capture_x.png. Pass name to choose a
    different name. Existing files are never overwritten: _2, _3, ... is added.
    """
    folder = os.path.join(PLOTS_DIR, kind)
    if condition:
        folder = os.path.join(folder, condition)
    os.makedirs(folder, exist_ok=True)
    if name:
        base = os.path.basename(name)
    else:
        base = os.path.splitext(os.path.basename(capture_path))[0]
    if base.lower().endswith(".png"):
        base = base[:-4]
    path = os.path.join(folder, base + ".png")
    n = 2
    while os.path.exists(path):
        path = os.path.join(folder, f"{base}_{n}.png")
        n += 1
    return path


def show_and_save(fig, kind, capture_path, name=None,
                  show=True, auto_save=True, save_path=None, condition=None):
    """Show the figure (blocks until the window is closed), then save it."""
    if show:
        plt.show()
    if auto_save:
        path = make_plot_path(kind, capture_path, name, condition=condition)
        fig.savefig(path, dpi=150)
        print(f"Saved plot to {path}")
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Saved figure to {save_path}")


# ---------------------------------------------------------------------
# Statistics and plotting
# ---------------------------------------------------------------------
def print_stats(cap, raw):
    timestamps = cap.data[:, 0]
    time_unit = "ms" if cap.columns[0] == "t_ms" else "us"
    n = len(timestamps)
    print(f"\n== {cap.name} ==")
    print(f"  samples                {n}   (device reported {cap.meta.get('samples', '?')})")
    print(f"  missed slots           {cap.meta.get('missed', '?')}   (loop too slow for the rate)")
    print(f"  overwritten by sensor  {cap.meta.get('overwritten', '?')}   (sensor outran our reads)")
    print(f"  nominal rate           {cap.meta.get('rate_hz', '?')} Hz")
    if n >= 2 and timestamps[-1] > timestamps[0]:
        duration = cap.t[-1] - cap.t[0]
        dt = np.diff(timestamps)
        print(f"  duration               {duration:.3f} s")
        print(f"  measured rate          {(n - 1) / duration:.2f} Hz")
        print(f"  interval [{time_unit}]          min {dt.min():.0f}   mean {dt.mean():.1f}   "
              f"max {dt.max():.0f}   std {dt.std():.1f}")

    unit = "counts" if raw else cap.unit
    values = cap.values(raw)
    for i, ch in enumerate(cap.channels):
        v = values[:, i]
        print(f"  {ch:<6} min {v.min():12.4f}  max {v.max():12.4f}  "
              f"mean {v.mean():12.4f}  std {v.std():10.4f}  [{unit}]")


def plot_captures(caps, capture_path, window=None, raw=False,
                  save_path=None, show=True, auto_save=True, name=None,
                  condition=None):
    fig, axes = plt.subplots(len(caps), 1, figsize=(11, 3.4 * len(caps)), squeeze=False)

    for ax, cap in zip(axes[:, 0], caps):
        t = cap.t
        y = cap.values(raw)
        mask = np.ones(len(t), dtype=bool)
        if window:
            mask = (t >= window[0]) & (t <= window[1])

        for i, ch in enumerate(cap.channels):
            ax.plot(t[mask], y[mask, i], lw=0.9, label=ch)

        rate = sampling_rate_label(cap)
        ax.set_title(f"{cap.name}  ({rate}, {len(t)} samples)")
        ax.set_xlabel("time since capture start (s)")
        ax.set_ylabel("counts" if raw else cap.unit)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="upper right", ncol=min(3, len(cap.channels)))

    fig.tight_layout()
    show_and_save(fig, "capture", capture_path, name=name,
                  show=show, auto_save=auto_save, save_path=save_path,
                  condition=condition)


def generate_analysis_plots(capture_path, sensors=None, window=None,
                            raw=False, name=None, condition=None):
    """Generate FFT and spectrogram plots using the same capture selection."""
    common_args = [capture_path, "--no-show"]
    if sensors:
        common_args.extend(["--sensors", *sensors])
    if window:
        common_args.extend(["--window", *(str(value) for value in window)])
    if raw:
        common_args.append("--raw")
    if name:
        common_args.extend(["--name", name])
    if condition:
        common_args.extend(["--condition", condition])

    for label, script in (("FFT", "plot_fft.py"),
                          ("spectrogram", "plot_spectogram.py")):
        print(f"\nGenerating {label} plot...", flush=True)
        result = subprocess.run(
            [sys.executable, os.path.join(HERE, script), *common_args],
            check=False,
        )
        if result.returncode:
            sys.exit(result.returncode)


def main():
    ap = argparse.ArgumentParser(description="Plot ESP32-C6 debug captures.")
    ap.add_argument("file", nargs="?", help="capture file (default: newest in captures/)")
    ap.add_argument("--sensors", nargs="+", metavar="NAME",
                    help="sensors to show, e.g. accel piezo (default: all)")
    ap.add_argument("--window", nargs=2, type=float, metavar=("T0", "T1"),
                    help="time window in seconds")
    ap.add_argument("--raw", action="store_true", help="plot raw counts instead of g / V")
    ap.add_argument("--stats", action="store_true", help="print statistics, no plot")
    ap.add_argument("--save", metavar="FILE.png", help="also save the figure to this file")
    ap.add_argument("--no-show", action="store_true", help="do not open a plot window")
    ap.add_argument("--no-save", action="store_true",
                    help="do not automatically save any plots")
    ap.add_argument("--name", metavar="NAME",
                    help="name for the saved plot, without .png (default: capture file name)")
    ap.add_argument("--condition", choices=CONDITIONS,
                    help="condition folder for capture, FFT, and spectrogram plots")
    args = ap.parse_args()

    path = args.file or newest_capture(args.condition)
    condition = condition_for_capture(path, args.condition)
    print(f"Reading {path}")
    sensors = parse_capture(path)
    if not sensors:
        sys.exit("No #SENSOR blocks found in that file.")

    if args.sensors:
        missing = [s for s in args.sensors if s not in sensors]
        if missing:
            sys.exit(f"Not in this capture: {missing}. Available: {list(sensors)}")
        caps = [sensors[s] for s in args.sensors]
    else:
        caps = list(sensors.values())

    if args.stats:
        for cap in caps:
            print_stats(cap, args.raw)
        return

    plot_captures(caps, path, window=args.window, raw=args.raw,
                  save_path=args.save, show=not args.no_show,
                  auto_save=not args.no_save, name=args.name,
                  condition=condition)
    if not args.no_save:
        generate_analysis_plots(
            path, sensors=args.sensors, window=args.window,
            raw=args.raw, name=args.name, condition=condition,
        )


if __name__ == "__main__":
    main()