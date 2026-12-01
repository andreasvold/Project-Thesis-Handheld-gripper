# Slip-jig labeling and detection

Workflow code is grouped under `scripts/` by responsibility:
`scripts/ground_truth/` generates camera GT, `scripts/labeling/` labels and
plots sensor windows, and `scripts/detection/` prepares data, trains detectors,
and evaluates/plots results. Generated and input datasets are kept under
`data/`: `GT dry/`, `Labeled dry/`, `Detection results/`, and `Window plots/`.

`scripts/ground_truth/generate_ground_truth.py` converts the numbered `Mov1`-`Mov10` files in
`tools/captures/dry/` into a CSV for each material/sensor condition in
`tools/slip_detection/data/GT dry/`. It matches each condition with the
corresponding `Static_<sensor configuration>.txt` capture, which is shared
between material conditions.

By default, the script labels a frame as `slip` when the magnitude of
`(current dx - previous dx) / (current t_ms - previous t_ms)` exceeds
`mean(abs(static velocity)) + 3 * sample_std(abs(static velocity))`.
Change the multiplier with `--sigma-multiplier`; for example:

```powershell
python tools/slip_detection/scripts/ground_truth/generate_ground_truth.py --sigma-multiplier 4
```

An absolute threshold can be supplied with `--threshold-dx-per-ms`; this
overrides the noise-derived threshold for every condition. This is useful when
the static recording has no measurable frame-to-frame movement and therefore
estimates a zero noise threshold:

```powershell
python tools/slip_detection/scripts/ground_truth/generate_ground_truth.py --threshold-dx-per-ms 0.001
```

The velocity is in `dx` units per millisecond. The CSV keeps each frame's
timestamp interval, reported camera latency, signed velocity, threshold, and
label. A frame without a positive interval to its immediately preceding frame
is labeled `unknown`, since its velocity cannot be computed reliably.
A frame with a negative position change is also labeled `unknown`, even when
its absolute velocity exceeds the slip threshold.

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
`--spike-multiplier` (default `100`) marks a pair of adjacent GT rows as
unknown when `(current dx - previous dx) / (current t_ms - previous t_ms)`
is greater than `GT threshold * spike-multiplier`. Here, the GT threshold is
the threshold stored for the current GT row: normally
`mean(abs(static velocity)) + sigma_multiplier * sample_std(abs(static velocity))`;
`ground_truth.threshold_dx_per_ms` replaces that noise-derived threshold when
configured. Sensor windows intersecting the GT pair are also labeled unknown.
In `config.json`, set the same behavior with
`labeling.spike_multiplier`.

GT row labels are treated as applying over the interval from the preceding GT
timestamp up to that row's timestamp, consistent with the velocity calculation.
With zero GT timestamps inside a window, the latest preceding GT row is used.
With one timestamp, overlapping intervals of the previous/current/next GT rows
are weighted. The labeled CSV records the middle GT label, the next GT label,
both overlap fractions, and the configured overlap thresholds so the decision
can be audited per window. Detection metrics also summarize middle/next GT
label pairs and their mean overlap fractions for all one-GT windows. With two,
the second row's label is used after unknown-transition checks. With three or
more, the window is slip when GT2 or GT3 is slip; otherwise it is no-slip,
unless a pairwise unknown transition affecting the window makes it unknown.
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

When a trial begins with multiple unknown ArUco frames at the same timestamp
(typically because latency-corrected times before capture start are clamped to
zero), the original GT measurements are retained with `label=unknown`, and any
sensor window containing that initial timestamp is labeled unknown (`-1`).
Sensor samples are not overwritten or converted to text: they remain numeric
for inspection, while the unknown window is excluded from training as usual.

During detection, windows labeled `-1` are excluded from model fitting and
## Train/test updates (30 November 2023)
windows are excluded from both training and test datasets.

## Train/test updates (30 November 2026)

- Data preparation assigns whole trials to train or test before applying any
  training sampling. Both partitions must contain slip and no-slip examples;
  held-out test rows are never resampled.
- Training sampling can limit each class with `slip_count` and
  `no_slip_count`. With `balance_override_noslipmax: true`, both classes are
  randomly reduced to the minority class count; slip windows are never
  oversampled. The prepared data and manifest record excluded training windows
  and slip duplicates (zero in this mode).
- The time-domain and optional spectral-power logistic-regression models use
  the sampled training data. Evaluation uses the same held-out trials for the
  enabled models; only known test rows are kept for prediction and metrics.
  Unknown test rows are marked `excluded_unknown_test`. Metrics include balanced
  accuracy, the mean of slip and no-slip recall; 50% is chance-level regardless
  of class imbalance. The comparison plot annotates the balanced-accuracy
  percentages on the logistic-regression and spectral-model bars.
- The preparation manifest records the split and sampling counts, along with
  ground-truth velocity and threshold metadata when available.

## Slip detection algorithms

Detection is split into three scripts under `scripts/detection/`:

1. `clean_detection_data.py` extracts per-window features and creates a
   trial-level train/test split. Unknown (`-1`) training rows are marked
   `excluded_unknown` and unknown held-out test rows are marked
   `excluded_unknown_test`; neither is included in model fitting or test metrics.
2. `train_detection.py` fits the configured time-domain logistic-regression
   model and the optional spectral-power classifier, saving reusable model
   artifacts.
3. `test_detection.py` evaluates the trained models on
   the held-out trials, then writes predictions, metrics, and a comparison plot.

The evaluation reports accuracy, balanced accuracy, precision, recall, and F1
for each enabled classifier. Confusion matrices show only the no-slip and slip
classes. The plot annotates balanced-accuracy values for the logistic
regression models.

The spectral-power model is a separate logistic-regression classifier trained
on each channel's power in the configured frequency bands. The
`detection.train.spectral_power` config controls its sample rate, window
function, mean removal, log transform, power floor, bands, and logistic
regression `C`, `max_iter`, and `class_weight`. The default sample rate is
2000 Hz for the configured piezodisk capture; set it to `null` to infer it from
the window timestamps. Sensor-specific `sensor_overrides` can set a different
sample rate and frequency bands using the `sensor` value in the input CSV. The
accelerometer override uses 800 Hz and five bands spanning 0-400 Hz, its
Nyquist limit. Band upper bounds are exclusive except at Nyquist. Frequency
resolution depends on both sample rate and window size, so tune bands with that
resolution in mind. The spectral model is enabled by default and can be
disabled with `"enabled": false`.

The accelerometer's `ax`, `ay`, and `az` samples are treated as three
independent channels. “Combined” means the per-axis values are separate columns
in one feature vector for each window; they are not averaged together.

With the current `ac_rms` setting, a window's time-domain input is:

`[ax__ac_rms, ay__ac_rms, az__ac_rms]`

For each channel, AC-RMS is the RMS of the samples after their window mean is
removed. Given the window samples \(x_1, ..., x_N\), first calculate the mean
\(\bar{x}\), then:

\[
\operatorname{AC-RMS}
= \sqrt{\frac{1}{N}\sum_{i=1}^{N}(x_i-\bar{x})^2}
\]

This is therefore equivalent to the population standard deviation of the
window. It excludes the window's DC mean, unlike regular RMS:

\[
\operatorname{RMS}
= \sqrt{\frac{1}{N}\sum_{i=1}^{N}x_i^2}
\]

The implementation is in `_features_for_row` in
`scripts/detection/clean_detection_data.py`. The extracted feature values are
stored in the prepared CSV; only the logistic-regression model pipeline
standardizes them before fitting and prediction.

The model standardizes each column, then learns a weight for each axis when
predicting slip. The feature names are created independently in
`_features_for_row`, and the configured feature type is `ac_rms`. Training
reads those columns into each window's input and fits a scaler plus logistic
regression in `train_model`.

For the spectral model, it is the same idea. With the current five-band config,
the input has 15 values per window: five frequency-band powers for each of
`ax`, `ay`, and `az`. The number changes if you generate a different number of
bands.

To generate or change the frequency bands, edit `WINDOW_SIZE`, `LOW_HZ`,
# Example for Windows; use forward slashes for cross-platform compatibility:
.\.venv\Scripts\python.exe tools/slip_detection/spec_bins.py

```powershell
.\.venv\Scripts\python.exe tools\slip_detection\spec_bins.py
```

`SENSOR = "accel"` targets the accelerometer's 800 Hz override. Set
`SENSOR = None` to target the shared piezo/default settings instead. Generated
band edges align to FFT bins; the script backs up `config.json` before writing.

Training-window sampling is controlled by
`detection.train.training_sampling`:

- `slip_count` and `no_slip_count` set the maximum random number of training
  windows selected from each class. `null` keeps all available windows.
- `balance_override_noslipmax: true` ignores those counts and randomly samples
  both classes down to the minority class count. This balances the sampled
  training classes 50/50 without oversampling either class.

Sampling uses the configured detection random state and happens after the
whole-trial split. Held-out test windows are not sampled or changed.

The evaluation holds out whole trials (default 20%) so windows from a trial
cannot leak between training and test. All enabled detectors are evaluated on
the same held-out, known-label windows. Unknown windows in held-out trials
are excluded from predictions and known-label metrics. Results
include a held-out test-predictions CSV, a separate training-predictions CSV
for in-sample window plots, a JSON metrics report, and a PNG plot under
`tools/slip_detection/data/Detection results/`. The clean stage also writes the
prepared feature CSV and split manifest; training writes reusable `joblib`
models and training summaries. Logistic-regression training-loss plots are
saved per model under `tools/slip_detection/data/Detection results/training_loss_plots/`.
Each plot shows the regularized logistic loss over L-BFGS iterations using the
same standardized training features and classifier settings.

When the configured pipeline runs the prepared-data stage, the detection
manifest includes `ground_truth_velocity`. It records the velocity units,
selected threshold, threshold source, static-noise estimates, and
automatic-threshold formula used to generate the ground-truth slip labels.
# For Windows:
.\.venv\Scripts\python.exe -m pip install -r tools/slip_detection/requirements.txt
Install the detector dependencies into the project environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r tools\slip_detection\requirements.txt
```

To run the complete six-stage pipeline for every complete numbered capture
condition, use the batch runner. It uses the current `config.json` settings,
including the window size and spectral bands (for example, settings written by
`spec_bins.py`); it does not edit the config. Outputs remain under the
condition-specific data folders inside a timestamped run directory under each
environment (for example,
`data/Detection results/ice cube/<folder-name>/PiezoFilm/groovePLA`). When you
start a batch, the runner prompts for this folder name; leave it blank to use
an automatic timestamp. Per-condition logs and the batch summary use the same
name under `data/Detection results/batch_runs/<folder-name>/`.

```powershell
.\.venv\Scripts\python.exe tools\slip_detection\run_all_experiments.py --dry-run
.\.venv\Scripts\python.exe tools\slip_detection\run_all_experiments.py
```

For example, enter `trial-01` when prompted to place all outputs in that
experiment folder.

The dry run verifies that all conditions have the configured number of trials
and lists the settings without writing output. During a real batch, failed
conditions are logged and the remaining conditions still run; the process
returns a nonzero exit code if any condition fails.

Compare detection results across the complete run folders for one environment.
Choose `dry`, `ice cube`, or `wet` from the prompt, or pass the environment
directly. The script creates an Excel workbook under that environment's results
folder, with run comparisons, condition-level data, charts, filters, and metric
definitions. Pooled scores and per-condition averages/ranges are both included.
Use `--output-xlsx` to choose another workbook path, or `--output-json` to also
save the full report as JSON:

```powershell
.\.venv\Scripts\python.exe tools\slip_detection\summarize_detection_runs.py
.\.venv\Scripts\python.exe tools\slip_detection\summarize_detection_runs.py --environment "ice cube" --details
.\.venv\Scripts\python.exe tools\slip_detection\summarize_detection_runs.py --environment wet --output-xlsx "wet-run-comparison.xlsx"
```

Pooled metrics combine all condition confusion matrices before calculating
scores. Macro statistics calculate each score per condition first, then report
the mean, population standard deviation, and range so variation between
conditions remains visible. Install the workbook dependency with the other
pipeline packages using `pip install -r tools\slip_detection\requirements.txt`.

Run a single step directly when tuning or rerunning the detector:

> **Note:** The following commands use Windows-style paths and PowerShell line continuations (`\``).  
> For Linux/macOS, replace backslashes (`\`) with forward slashes (`/`), and use `python3` if needed.  
> For example:
> ```bash
> ./.venv/bin/python tools/slip_detection/scripts/detection/clean_detection_data.py \
>   --input "tools/slip_detection/data/Labeled dry/groovePLA_PiezoFilm_5x8RuggedTPU_doublesidedtape_N20.csv" \
>   --test-size 0.2 --random-state 42
> ```

.\.venv\Scripts\python.exe tools\slip_detection\scripts\detection\clean_detection_data.py `
model; it applies the `detection.train.spectral_power` settings to the
prepared feature data and evaluates both configured classifiers.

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
  --model "tools\slip_detection\data\Detection results\groovePLA_PiezoFilm_5x8RuggedTPU_doublesidedtape_N20_detection_model.joblib"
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
training parameters from holdout-evaluation parameters. `paths`,
`ground_truth`, and `plots` configure their respective stages. Its `run_steps`
list selects which stages to run: `generate_ground_truth`, `label_sensor_windows`,
`plot_sensor_windows`, `prepare_detection_data`, `train_detection`, and
`test_detection`. Paths in the config are relative to that file. Run the
configured stages from the repository root or any other working directory:

`detection.train.features` selects logistic-regression feature types across
every sensor channel. Available types are `mean`, `rms`, `ac_rms`, `std`,
`mean_abs_ac`, `peak_to_peak`, `min`, `max`, and `max_abs_ac`; remove entries
to use fewer time-domain features. Changing spectral settings requires
rerunning `prepare_detection_data`, `train_detection`, and `test_detection` so
the prepared band-power columns and model stay in sync.

```powershell
.\.venv\Scripts\python.exe tools\slip_detection\main.py
```

Stages always run in this order: GT generation, window labeling, data
preparation, training, model evaluation, then sensor-window plotting. When
model evaluation is selected, the sensor-window plots use only known windows
that were used to fit the models, showing the true label and each enabled
model's decision and slip probability. Test windows are not included in these
plots. These are in-sample predictions, not independent performance estimates.
Without model evaluation, the plots retain the existing label and GT details.
For example, to rerun only training and testing from previously prepared data:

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
`generate_ground_truth` when the configured GT CSV does not exist,
`label_sensor_windows` when the labeled CSV needed for plotting/preparation is
missing, or `prepare_detection_data` when the prepared data needed by training
or testing is missing.

By default, the pipeline plots 20 reproducibly selected windows from the
configured labeled dataset. When model evaluation is selected, it chooses
from known training windows used to fit the models; each PNG shows sensor
values, red window-edge lines, the true label, the existing GT details, and
the model decision(s).
Plots are saved under `tools/slip_detection/data/Window plots/`.
When running the plotter directly, pass
`--predictions <training-predictions.csv>` to add model decisions; only windows
present in that CSV can then be selected.
To select particular windows, set the config's plot section as shown below.
When model evaluation is selected, each requested window must be in the
training set used to fit the model.

```json
"plots": {
python tools\slip_detection\scripts\labeling\plot_sensor_windows.py `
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
The detector feature thresholds in `config.json` are in the selected feature's
units (`ac_rms` by default); for example, if you set `"ac_rms_threshold": 0.015`, the threshold value `0.015` is in the same units as the `ac_rms` feature (e.g., acceleration root mean square in g or m/s², depending on your sensor).
Adjust these thresholds when changing the sensor, condition, or feature.
The default ground-truth absolute threshold is `null`, so the
static-noise estimate is used; if it is zero, set
`ground_truth.threshold_dx_per_ms` to a calibrated non-zero value rather than
treating every measurable camera movement as slip. Ground-truth generation
processes all numbered captures in the configured capture folder, while
labeling, detection, and plots use the single condition configured under
`dataset`.
processes all numbered captures in the configured capture folder, while
labeling, detection, and plots use the single condition configured under
`dataset`.
