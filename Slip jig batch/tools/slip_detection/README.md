# Slip-jig labeling and detection

Workflow code is grouped under `scripts/` by responsibility:
`scripts/ground_truth/` generates camera GT, `scripts/labeling/` labels and
plots sensor windows, and `scripts/detection/` prepares data, trains detectors,
and evaluates/plots results. Generated and input datasets are kept under
`data/`: `GT dry/`, `Labeled dry/`, `Detection results/`, and `Window plots/`.

`scripts/ground_truth/generate_gt_dry.py` converts the numbered `Mov1`-`Mov10` files in
`tools/captures/dry/` into a CSV for each material/sensor condition in
`tools/slip_detection/data/GT dry/`. It matches each condition with the
corresponding `Static_<sensor configuration>.txt` capture, which is shared
between material conditions.

By default, the script labels a frame as `slip` when the magnitude of
`(current dx - previous dx) / (current t_ms - previous t_ms)` exceeds
`mean(abs(static velocity)) + 3 * sample_std(abs(static velocity))`.
Change the multiplier with `--sigma-multiplier`; for example:

```powershell
python tools/slip_detection/scripts/ground_truth/generate_gt_dry.py --sigma-multiplier 4
```

An absolute threshold can be supplied with `--threshold-dx-per-ms`; this
overrides the noise-derived threshold for every condition. This is useful when
the static recording has no measurable frame-to-frame movement and therefore
estimates a zero noise threshold:

```powershell
python tools/slip_detection/scripts/ground_truth/generate_gt_dry.py --threshold-dx-per-ms 0.001
```

The velocity is in `dx` units per millisecond. The CSV keeps each frame's
timestamp interval, reported camera latency, signed velocity, threshold, and
label. A frame without a positive interval to its immediately preceding frame
is labeled `unknown`, since its velocity cannot be computed reliably.

The firmware timestamps incoming ArUco readings on the ESP32, subtracts the
reported `lat_ms`, then subtracts the ArUco capture-start time to produce
`t_ms`. Sensor timestamps are recorded as microseconds since capture start.
Consequently, the GT `time_ms` and sensor timestamps are already on the same
nominal capture-relative time axis; `scripts/labeling/label_sensor_windows.py` converts
sensor timestamps to milliseconds and compares them directly. It does not
apply the latency correction a second time.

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

`scripts/labeling/label_sensor_windows.py` reads one GT CSV and the matching
`MovN_<condition>.txt` captures, then writes one combined, wide CSV with one
row per window. It uses non-overlapping windows and drops an incomplete final
window. `--window-size` sets the number of readings; select the sensor block
is detected from the capture file. If a capture contains multiple sensor
blocks, `--sensor` can be used as an explicit override.

```powershell
python tools/slip_detection/scripts/labeling/label_sensor_windows.py `
  --gt-csv "tools/slip_detection/data/GT dry/groovePLA_PiezoFilm_5x8RuggedTPU_doublesidedtape.csv" `
  --window-size 20
```

By default the output is written as
`<condition>_N<window-size>.csv` under
`tools/slip_detection/data/Labeled dry/`.
Sensor readings and normalized timestamps are flattened into columns such as
`value_sample_0000` and `timestamp_ms_sample_0000`; the `label` column is
numeric: slip `1`, no-slip `0`, ambiguous/unknown `-1`.
`--slip-threshold` (default `0.5`) and `--no-slip-threshold` (default `0.98`)
set the required overlap fractions; comparisons are strict (`>`).

GT row labels are treated as applying over the interval from the preceding GT
timestamp up to that row's timestamp, consistent with the velocity calculation.
With zero GT timestamps inside a window, the latest preceding GT row is used.
With one timestamp, overlapping intervals of the previous/current/next GT rows
are weighted. The labeled CSV records the middle GT label, the next GT label,
both overlap fractions, and the configured overlap thresholds so the decision
can be audited per window. Detection metrics also summarize middle/next GT
label pairs and their mean overlap fractions for all one-GT windows. With two,
the second row's label is used. With three or more,
only intervals belonging to GT rows timestamped inside the window are weighted.
Unknown overlap counts in the percentage denominator but contributes to neither
slip nor no-slip. Unknown GT rows are retained by the labeling phase; none are
discarded. For a diagnostic comparison, the labeled CSV and detection plot show
the mean interval between adjacent GT rows using all rows and using only known
(`slip`/`no_slip`) rows. The known-only interval is a what-if statistic: it does
not mean unknown GT rows were removed before labeling. The plot also reports
the number of output windows labeled unknown (`-1`).

The GT generator marks a frame unknown when it has no usable velocity (for
example, the first frame in a trial or a non-positive time delta). A direct
label choice for a zero-inside window (previous or future, per config) or a
two-inside window can therefore also produce `-1`. For weighted decisions,
unknown-labeled intervals remain part of the overlap denominator, but do not
increase either the slip or no-slip fraction.

During detection, windows labeled `-1` are excluded from model fitting and
known-label evaluation metrics, but are retained in the labeled CSV. Unknown
windows from held-out trials still receive predictions in the prediction CSV.

## Slip detection algorithms

Detection is split into three scripts under `scripts/detection/`:

1. `clean_detection_data.py` extracts per-window features and creates a
   trial-level train/test split. Unknown (`-1`) training rows are marked
   `excluded_unknown` in the prepared CSV; unknown rows in held-out test trials
   remain available for predictions.
2. `train_detection.py` fits the configured time-domain logistic-regression
   model and the optional spectral-power classifier, saving reusable model
   artifacts.
3. `test_detection.py` evaluates the threshold detector and trained models on
   the held-out trials, then writes predictions, metrics, and a comparison plot.

The test stage compares the trained classifier with a configurable threshold
detector over an aggregate window feature. The default is centered RMS
(`ac_rms`); other choices include RMS, standard deviation, mean absolute
centered value, peak-to-peak, and maximum absolute centered value. Per-channel
feature values are averaged. Scores at or below the no-slip threshold are
no-slip; scores at or above the slip threshold are slip; scores between them
are ambiguous.

The spectral-power model is a separate logistic-regression classifier trained
on each channel's power in the configured frequency bands. The
`detection.train.spectral_power` config controls its sample rate, window
function, mean removal, log transform, power floor, bands, and logistic
regression `C`, `max_iter`, and `class_weight`. The default sample rate is
2000 Hz for the configured piezodisk capture; set it to `null` to infer it from
the window timestamps when using a different sensor/rate. Band upper bounds
are exclusive except at Nyquist. The default 20-sample window has 100 Hz FFT
bin spacing at 2000 Hz, so tune bands with that resolution in mind. The
spectral model is enabled by default and can be disabled with
`"enabled": false`.

The evaluation holds out whole trials (default 20%) so windows from a trial
cannot leak between training and test. All enabled detectors are evaluated on
the same held-out, known-label windows. Unknown windows in held-out trials
still receive predictions, but are excluded from known-label metrics. Results
include a prediction CSV, JSON metrics report, and PNG plot under
`tools/slip_detection/data/Detection results/`. The clean stage also writes the
prepared feature CSV and split manifest; training writes reusable `joblib`
models and training summaries. Logistic-regression training-loss plots are
saved per model under `tools/slip_detection/data/Detection results/training_loss_plots/`.
Each plot shows the regularized logistic loss over L-BFGS iterations using the
same standardized training features and classifier settings.

Install the detector dependencies into the project environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r tools\slip_detection\requirements.txt
```

Run a single step directly when tuning or rerunning the detector:

Use the configured pipeline (`main.py`) when preparing/training the spectral
model; it applies the `detection.train.spectral_power` settings to the
prepared feature data and evaluates the third model.

```powershell
.\.venv\Scripts\python.exe tools\slip_detection\scripts\detection\clean_detection_data.py `
  --input "tools\slip_detection\data\Labeled dry\groovePLA_PiezoFilm_5x8RuggedTPU_doublesidedtape_N20.csv" `
  --test-size 0.2 --random-state 42
.\.venv\Scripts\python.exe tools\slip_detection\scripts\detection\train_detection.py `
  --prepared-data "tools\slip_detection\data\Detection results\groovePLA_PiezoFilm_5x8RuggedTPU_doublesidedtape_N20_detection_prepared.csv" `
  --manifest "tools\slip_detection\data\Detection results\groovePLA_PiezoFilm_5x8RuggedTPU_doublesidedtape_N20_detection_manifest.json" `
  --max-iter 2000 --random-state 42
.\.venv\Scripts\python.exe tools\slip_detection\scripts\detection\test_detection.py `
  --prepared-data "tools\slip_detection\data\Detection results\groovePLA_PiezoFilm_5x8RuggedTPU_doublesidedtape_N20_detection_prepared.csv" `
  --manifest "tools\slip_detection\data\Detection results\groovePLA_PiezoFilm_5x8RuggedTPU_doublesidedtape_N20_detection_manifest.json" `
  --model "tools\slip_detection\data\Detection results\groovePLA_PiezoFilm_5x8RuggedTPU_doublesidedtape_N20_detection_model.joblib" `
  --no-slip-threshold 0.1 --slip-threshold 0.5 --threshold-feature ac_rms
```

Change training behavior in `scripts/detection/train_detection.py`, and adjust
`detection.train` / `detection.test` settings in `config.json`. The trial
holdout requires both classes in both partitions; it reports an error rather
than silently falling back to a window-level split.

## Choose workflow stages and inspect windows

`config.json` separates settings by purpose: `dataset.condition` selects the
condition-named GT and capture files, while the sensor block is detected from
those capture files. `labeling` controls sensor window size and GT-to-window
label rules, and `detection.train` / `detection.test` separate classifier
training parameters from holdout and threshold-evaluation parameters. `paths`,
`ground_truth`, and `plots` configure their respective stages. Its `run_steps`
list selects which stages to run: `generate_gt_dry`, `label_sensor_windows`,
`plot_sensor_windows`, `prepare_detection_data`, `train_detection`, and
`test_detection`. Paths in the config are relative to that file. Run the
configured stages from the repository root or any other working directory:

`detection.train.features` selects logistic-regression feature types across
every sensor channel. Available types are `mean`, `rms`, `ac_rms`, `std`,
`mean_abs_ac`, `peak_to_peak`, `min`, `max`, and `max_abs_ac`; remove entries
to use fewer time-domain features. The threshold detector has its own feature
setting under `detection.test.threshold_feature`. Changing spectral settings
requires rerunning `prepare_detection_data`, `train_detection`, and
`test_detection` so the prepared band-power columns and model stay in sync.

```powershell
.\.venv\Scripts\python.exe tools\slip_detection\main.py
```

Stages always run in this order: GT generation, window labeling, window
plotting, data preparation, training, then detector testing and plotting. For
example, to rerun only training and testing from previously prepared data:

```json
"run_steps": [
  "train_detection",
  "test_detection"
]
```

The runner checks required input data before starting. If a selected stage
needs a GT or labeled CSV that is neither present nor generated by an earlier
selected stage, it reports the missing path and stops; it does not silently
run skipped stages or begin a partial workflow. For example, select
`generate_gt_dry` when the configured GT CSV does not exist,
`label_sensor_windows` when the labeled CSV needed for plotting/preparation is
missing, or `prepare_detection_data` when the prepared data needed by training
or testing is missing.

By default, the pipeline plots 20 reproducibly selected windows from the
configured labeled dataset. Each PNG shows the sensor values for one window,
red vertical lines at its start and end, and its `SLIP`, `NO-SLIP`, or
`UNKNOWN` label. Plots are saved under `tools/slip_detection/data/Window plots/`.
To select particular windows, set the config's plot section like this:

```json
"plots": {
  "mode": "specific",
  "count": 12,
  "random_state": 42,
  "specific_windows": [
    { "trial": 2, "window_index": 0 },
    { "trial": 5, "window_index": 18 }
  ]
}
```

Trial and window indexes are the values in the labeled CSV, and indexes start
at zero. Alternatively, run the plotter directly on an existing labeled CSV:

```powershell
python tools/slip_detection/scripts/labeling/plot_sensor_windows.py `
  --input "tools/slip_detection/data/Labeled dry/example_N20.csv" `
  --window 2:0 --window 5:18
```

The detector feature thresholds in `config.json` are in the selected feature's
units (`ac_rms` by default); adjust them when changing the sensor, condition,
or feature. The default ground-truth absolute threshold is `null`, so the
static-noise estimate is used; if it is zero, set
`ground_truth.threshold_dx_per_ms` to a calibrated non-zero value rather than
treating every measurable camera movement as slip. Ground-truth generation
processes all numbered captures in the configured capture folder, while
labeling, detection, and plots use the single condition configured under
`dataset`.
