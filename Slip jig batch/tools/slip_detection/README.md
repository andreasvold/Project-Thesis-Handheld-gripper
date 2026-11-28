# Camera-velocity ground truth

`generate_gt_dry.py` converts the numbered `Mov1`-`Mov10` files in
`tools/captures/dry/` into a CSV for each material/sensor condition in
`tools/slip_detection/GT dry/`. It matches each condition with the
corresponding `Static_<sensor configuration>.txt` capture, which is shared
between material conditions.

By default, the script labels a frame as `slip` when the magnitude of
`(current dx - previous dx) / (current t_ms - previous t_ms)` exceeds
`mean(abs(static velocity)) + 3 * sample_std(abs(static velocity))`.
Change the multiplier with `--sigma-multiplier`; for example:

```powershell
python tools/slip_detection/generate_gt_dry.py --sigma-multiplier 4
```

An absolute threshold can be supplied with `--threshold-dx-per-ms`; this
overrides the noise-derived threshold for every condition. This is useful when
the static recording has no measurable frame-to-frame movement and therefore
estimates a zero noise threshold:

```powershell
python tools/slip_detection/generate_gt_dry.py --threshold-dx-per-ms 0.001
```

The velocity is in `dx` units per millisecond. The CSV keeps each frame's
timestamp interval, reported camera latency, signed velocity, threshold, and
label. A frame without a positive interval to its immediately preceding frame
is labeled `unknown`, since its velocity cannot be computed reliably.

The firmware timestamps incoming ArUco readings on the ESP32, subtracts the
reported `lat_ms`, then subtracts the ArUco capture-start time to produce
`t_ms`. Sensor timestamps are recorded as microseconds since capture start.
Consequently, the GT `time_ms` and sensor timestamps are already on the same
nominal capture-relative time axis; `label_sensor_windows.py` converts sensor
timestamps to milliseconds and compares them directly. It does not apply the
latency correction a second time.

This alignment is approximate: camera timestamps have millisecond resolution,
the ArUco and sensor time origins are established separately during arming, and
any error or unaccounted transport delay in the reported latency remains. If
the latency-corrected camera time precedes the capture origin, firmware clamps
it to zero, so multiple initial GT rows can have `t_ms=0`.

Camera-frame delivery latency and irregular frame intervals can make the
velocity noisy: dividing position change by a very short interval amplifies
position noise. The script does not smooth the measurements; the interval and
latency columns are available for later inspection.

The output also includes `dataset_summary.json`, recording the reference file
and estimated noise threshold for every condition. The output is regenerated
when the script is run again.

## Labeling sensor windows

`label_sensor_windows.py` reads one GT CSV and the matching `MovN_<condition>.txt`
captures, then writes one combined, wide CSV with one row per window. It uses
non-overlapping windows and drops an incomplete final window. `--window-size`
sets the number of readings; select the sensor block name as it appears after
`#SENSOR` in the raw capture.

```powershell
python tools/slip_detection/label_sensor_windows.py `
  --gt-csv "tools/slip_detection/GT dry/groovePLA_PiezoFilm_5x8RuggedTPU_doublesidedtape.csv" `
  --sensor piezodisk `
  --window-size 20
```

By default the output is written under `tools/slip_detection/Labeled dry/`.
Sensor readings and normalized timestamps are flattened into columns such as
`value_sample_0000` and `timestamp_ms_sample_0000`; the `label` column is
numeric: slip `1`, no-slip `0`, ambiguous/unknown `-1`.
`--slip-threshold` (default `0.5`) and `--no-slip-threshold` (default `0.98`)
set the required overlap fractions; comparisons are strict (`>`).

GT row labels are treated as applying over the interval from the preceding GT
timestamp up to that row's timestamp, consistent with the velocity calculation.
With zero GT timestamps inside a window, the latest preceding GT row is used.
With one timestamp, overlapping intervals of the previous/current/next GT rows
are weighted. With two, the second row's label is used. With three or more,
only intervals belonging to GT rows timestamped inside the window are weighted.
Unknown overlap counts in the percentage denominator but contributes to neither
slip nor no-slip. The output includes the decision method and overlap fractions
to make the labeling auditable.

## Slip detection algorithms

`detect_slip.py` compares two detectors using the labeled-window CSV:

1. A configurable threshold over an aggregate window feature. The default is
   centered RMS (`ac_rms`); other choices include RMS, standard deviation,
   mean absolute centered value, peak-to-peak, and maximum absolute centered
   value. Per-channel feature values are averaged. Scores at or below the
   no-slip threshold are no-slip; scores at or above the slip threshold are
   slip; scores between them are ambiguous.
2. Standardized logistic regression trained on windows labeled `0` or `1`.
   Unknown (`-1`) windows are excluded from training and metrics.

The evaluation holds out whole trials (default 20%) so windows from a trial
cannot leak between training and test. Both methods are evaluated on the same
held-out, known-label windows. Results include a prediction CSV, a JSON metrics
report, and a PNG plot under `tools/slip_detection/Detection results/`. The
plot is generated automatically after detection and compares both confusion
matrices and held-out metrics. Its header records the input, threshold settings,
trial split, random seed, and logistic-regression configuration.

Install the detector dependency into the project environment, then set the
thresholds in the selected feature's units:

```powershell
.\.venv\Scripts\python.exe -m pip install -r tools\slip_detection\requirements.txt
.\.venv\Scripts\python.exe tools\slip_detection\detect_slip.py `
  --input "tools\slip_detection\Labeled dry\groovePLA_PiezoFilm_5x8RuggedTPU_doublesidedtape_piezodisk_N20.csv" `
  --no-slip-threshold 0.1 `
  --slip-threshold 0.5
```

Use `--threshold-feature` to select another aggregate statistic, and
`--test-size` / `--random-state` to control the trial holdout. The script
requires both classes in both sides of the split and reports an error rather
than silently falling back to a window-level split.
