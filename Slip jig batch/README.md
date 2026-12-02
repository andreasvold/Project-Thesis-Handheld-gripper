# Handheld Gripper Slip Detection

This repository contains the firmware, data acquisition tools, camera
ground-truth workflow, sensor-window labeling, and machine-learning
experiments developed for detecting slippage in a handheld gripper setup.

The project combines two measurement sources:

1. **Visual motion measurements** from an ArUco/phone application, forwarded to
   the ESP32-C6 and used to estimate frame-to-frame object motion.
2. **Physical sensor measurements** from accelerometers and piezo devices,
   sampled by the ESP32-C6 and analyzed on a PC.

The resulting system does not claim that a sensor sample is slip only because
its raw value is large. It converts visual motion into ground-truth labels,
aligns those labels with sensor windows, trains detector models, and evaluates
them on trials held out as a group.

## Table of contents

- [Project objective](#project-objective)
- [System overview](#system-overview)
- [How the repository makes a slip decision](#how-the-repository-makes-a-slip-decision)
- [Design choices and rationale](#design-choices-and-rationale)
- [Camera and ArUco readout explained](#camera-and-aruco-readout-explained)
- [Artifacts and what they mean](#artifacts-and-what-they-mean)
- [Hardware and sensing](#hardware-and-sensing)
- [Firmware](#firmware)
- [Data acquisition](#data-acquisition)
- [Experimental dataset](#experimental-dataset)
- [Visual ground truth](#visual-ground-truth)
- [Sensor-window labeling](#sensor-window-labeling)
- [Slip-detection models](#slip-detection-models)
- [Experiment workflow](#experiment-workflow)
- [Repository structure](#repository-structure)
- [Setup](#setup)
- [Commands](#commands)
- [Testing](#testing)
- [Key findings and limitations](#key-findings-and-limitations)
- [Reproducing and extending the work](#reproducing-and-extending-the-work)

## Project objective

The aim is to determine whether a gripper object is slipping by analyzing
sensor signals recorded while the object and gripper interact.

The work addresses several difficult parts of that problem:

- Capturing synchronized visual and physical measurements.
- Correcting the camera timestamp for reported delivery latency.
- Converting irregular ArUco frames into slip/no-slip ground truth.
- Aligning noisy camera labels with fixed-size sensor windows.
- Preventing windows from the same trial from leaking into both training and test
  partitions.
- Comparing time-domain and frequency-domain models.
- Testing dry, wet, and ice-cube contact environments.
- Comparing multiple object surfaces, grip pads, sensor types, and window sizes.

## System overview

```text
ArUco/phone measurement
        |
        | $DLT frame line over TCP or UART
        v
ESP32-C6 firmware ------------------- Visual timestamped motion
        |
        | Accelerometer, piezo, piezodisk,
        | or capacitance sensor blocks
        v
USB debug capture (.txt)
        |
        v
PC plotting tools
        |
        v
ArUco-to-velocity ground truth
        |
        v
Sensor-window overlap labeling
        |
        v
Prepared features -> logistic regression
        |                 |
        |                 +-> spectral band-power model
        v
Whole-trial train/test evaluation
```

The board capture is the shared origin for sensor and visual timing. A capture
starts from an explicit `go` command, is stopped by `stop` or full buffers, and
then dumps all recorded sensor blocks over USB serial.

## How the repository makes a slip decision

The system uses a four-stage chain. None of the later stages changes or
corrects the earlier result; instead, it converts and evaluates the measurements
while preserving an audit trail.

```text
1. Capture
   Accelerometer/piezo/piezodisk and phone motion are saved together.

2. Generate camera ground truth
   Consecutive ArUco frames become signed dx velocity.
   Velocity magnitude is compared with a static-noise threshold.
   Unreliable positive/negative transitions are marked unknown.

3. Align camera labels to sensor windows
   Fixed-size non-overlapping sensor windows receive slip, no-slip, or unknown
   based on the ground-truth intervals intersecting that window.

4. Train and evaluate a detector
   Time-domain and optional spectral logistic regressions learn patterns from
   known windows. The final metric is calculated on whole trials never used for
   training.
```

The final model does **not** decide directly from a raw threshold stored in
`config.json`. The config threshold is one of the threshold values used during
ground-truth and window labeling. The detector learns the relationship between
sensor features and those labels.

For one window, the current chain is conceptually:

```text
Sensor samples
  -> AC-RMS and/or frequency-band power
  -> standardized feature vector
  -> logistic probability
  -> class prediction: no-slip or slip
```

The probability is a model score, not a physically calibrated probability or
a force measurement. The held-out confusion matrix and balanced accuracy show
how useful that score is for the recorded data.

## Design choices and rationale

### Camera motion as ground truth

The project does not assume that sensor vibration alone defines slip. A camera
or ArUco readout provides an external visual measurement of object motion.
This separates "physical sensor changed" from "the object actually moved".

The camera-derived quantity is still only a proxy for true slip:

- `dx` is a measured position change, not six-degree-of-freedom slip.
- ArUco delivery can be late or irregular.
- Latency subtraction is approximate.
- Negative `dx` changes are treated as invalid rather than as inverse slip.
- Slip and object movement are not guaranteed to be the same phenomenon.

The repository therefore preserves camera data and labels instead of converting
everything into a silent binary decision.

### Consecutive-frame velocity instead of absolute displacement

A slip label is based on frame-to-frame velocity:

```text
velocity = (dx_now - dx_previous) / (time_now - time_previous)
```

Absolute displacement was not used as the only label because:

- A trial can move for a longer or shorter time.
- The reference object can have a large initial position offset.
- A frame can be delivered late, changing the apparent displacement duration.
- Velocity expresses a transition or ongoing movement between two observations.

Using the interval makes the value sensitive to camera frame timing. That is why
non-positive intervals and negative position changes are marked unknown, and why
speed calculations are not smoothed silently.

### Static-camera threshold

The default automatic threshold is calculated from a `Static_*` capture:

```text
threshold = mean(static absolute velocity)
          + sigma_multiplier * sample standard deviation
```

This is more defensible than a universal physical threshold because static
camera noise is different for each sensor/configuration condition. The static
recording estimates the baseline produced by the camera and transport system
while the object is intended not to move.

The threshold multiplier defaults to 3.0. A larger multiplier makes slip harder
to detect. A smaller multiplier makes more frames slip. If static noise produces
a zero or unreliable threshold, the repository supports an absolute
`threshold_dx_per_ms` override. The override prevents invalid zero-threshold
behavior from labeling every measured camera movement as slip.

### Unknown labels instead of guessing

The camera pipeline does not manufacture a no-slip label when its measurement
is unusable. The explicit label `unknown`/`-1` is used for:

- The first frame, which has no previous frame.
- Non-positive camera intervals.
- Negative position changes.
- Repeated initial timestamp values likely caused by timestamp clamping.
- Large positive changes identified as pairwise spikes.

Unknowns are retained in ground-truth CSVs and timing statistics. They are only
excluded from detector fitting and final held-out metrics. This makes weak or
ambiguous observations visible rather than silently improving apparent accuracy.

### Fixed sensor windows

Fixed windows provide a direct one-row feature representation for logistic
regression. All compared models receive the same window boundaries within a run.

The repository experimented with N16, N32, N64, and N128 sensor readings.
The choice is a compromise:

- Short windows react faster but contain fewer frequency bins and less vibration
  history.
- Long windows contain more data but have greater temporal delay and can mix
  slip/no-slip phases.
- Long windows also reduce the number of independent window examples.

The final configured N16 setting in the active example is not asserted as the
globally best window. Batch results in `data/Detection results/` are run-specific
and must be compared using the complete experiment configuration.

### Window overlap labeling

Camera frames are irregular and slower than sensor windows. A window therefore
does not normally align exactly with one camera row. The overlap method assigns
each camera interval within the window a duration.

The label is then determined by how much of that considered interval belongs to
slip or no-slip:

- Slip overlap > 50% means slip in the one-GT-neighbor weighting case.
- No-slip overlap > 99% means no-slip in the current default.
- No single threshold is passed, or unknown overlap dominates, means unknown.
- Unknown camera intervals remain in the denominator, preventing them from being
  relabeled as a known class.

The strict 99% no-slip threshold was chosen to require almost complete no-slip
overlap. It is intentionally asymmetric with the 50% slip threshold, making
small slip episodes easier to generate while avoiding a high-confidence no-slip
classification unless the window is mostly within the no-slip interval.

The one-GT, two-GT, and many-GT rules are not separate models. They are fallback
labeling rules for sparse camera readings and are implemented in
`label_sensor_windows.py`.

### Spike rejection

The default spike multiplier is 100. It identifies a positive camera transition
whose signed velocity exceeds `threshold * 100` and marks the adjacent ground-
truth pair unknown. Any sensor window intersecting that pair is unknown.

This conservative rule was added because a very large isolated position change
can be caused by camera or timing errors rather than sustained slip. It prevents
a few corrupted transitions from becoming a large confident sensor-label region.

### Trial-level train/test split

Windows are correlated because they come from the same capture trial. Splitting
windows randomly would allow adjacent windows from one trial to appear in both
training and test data. That would leak trial-specific behavior.

The implementation therefore uses `GroupShuffleSplit` with `trial` as the group.
An entire numbered trial is assigned to either training or test. The default test
partition is 20% of the trials.

The split requires both classes in both partitions. It fails rather than silently
falling back to a window-level split. A held-out trial is kept unchanged.

### Training balance

Sensor windows are often dominated by no-slip labels. Training on every window
could bias the logistic regression toward the majority class.

The preparation stage can randomly sample both classes down to the same count.
It does not duplicate slip windows. The configuration option
`balance_override_noslipmax: true` uses the minority class count for both classes.
The prepared CSV and manifest show which training windows were removed.

Held-out test rows are never resampled. This is important: the test score reports
the natural held-out class distribution rather than an artificially balanced test.

### Logistic regression

Logistic regression was selected as an interpretable baseline:

- It can be trained with few windows.
- Feature scaling is straightforward.
- It exposes the relative feature response through model coefficients.
- It is much easier to reproduce and diagnose than a complex black-box network.
- The result can be compared across sensor, surface, pad, and environment runs.

The model pipeline uses `StandardScaler` followed by logistic regression. Scaling
does not alter the relative AC-RMS or spectral ordering; it prevents a larger-
magnitude feature unit from dominating the optimization.

L2 regularization is the scikit-learn default. The repository can configure
maximum iterations and random state. Time-domain and spectral models are
separate classifiers, not a hybrid model, so their performance is comparable
within the same prepared/held-out data.

### AC-RMS as the initial feature

AC-RMS was chosen as the initial slip feature because the experiment hypothesis
was that slip changes vibration variability without requiring the window's DC
offset to stay constant.

For one channel:

```text
AC-RMS = population standard deviation of the window
        = RMS after removing the window mean
```

It was favored over plain RMS because a changing sensor baseline or DC offset
could otherwise dominate a feature. It was favored over a single peak because
one spike could represent noise rather than sustained vibration.

For the accelerometer, one AC-RMS value is extracted for each axis. The three
values are separate columns in the feature vector. They are not averaged,
because axis orientation can carry physical meaning.

### Spectral power as a comparison

Spectral band power tests a different hypothesis: slip changes the distribution
of vibration energy across frequencies, rather than only its overall RMS
variation.

A Hann window reduces discontinuity at the window boundaries. Mean removal
prevents the DC component from dominating. Log transformation and a positive
power floor avoid values spanning many orders of magnitude. Sensor-specific
frequency bands respect the accelerometer's 400 Hz Nyquist limit.

The spectral model is intentionally a second logistic regression, not a
different classifier family. That makes a difference in score mainly attributable
to the representation (band power versus time-domain variability).

### Balanced accuracy

Balanced accuracy is the mean of no-slip recall and slip recall. It is 50% for
chance in a binary problem regardless of class balance.

The repository reports both normal accuracy and balanced accuracy because:

- Accuracy can look good if the detector predicts the dominant no-slip class.
- Slip recall shows whether the scarce slip windows are found.
- Precision distinguishes predicted slips that are actually slip.
- F1 combines slip precision and recall.

## Camera and ArUco readout explained

### What the phone sends

The firmware's ArUco implementation recognizes NMEA-like `$DLT` lines containing
camera measurements and reported latency:

```text
$DLT,<delta_mm>,<lat_ms>*<XOR_checksum>
$DLT,<dx>,<dy>,<dtheta>,<lat_ms>*<XOR_checksum>
```

The current two-field format uses only `dx` for ground truth; `dy` and
`dtheta` are available in the full format but are not used by the main velocity
generator. The full line includes:

- `dx`: horizontal or measured image/object position change.
- `dy`: orthogonal position change.
- `dtheta`: rotation change.
- `lat_ms`: reported delay between camera capture and delivery.

The line also includes an XOR checksum over the payload. A malformed line or
checksum mismatch is ignored. The same line parser can receive UART0 data or
process lines manually from the serial capture utility.

### Camera-to-board transport

The normal acquisition path is:

```text
Phone/ArUco application
  -> TCP stream
  -> capture.py optional bridge
  -> ESP32-C6 serial
  -> ArucoSensor
  -> capture dump
```

`tools/capture.py --aruco-tcp HOST:PORT` opens the TCP connection and forwards
only `$DLT,` lines while recording. The TCP bridge reconnects after connection
failures.

UART0 is enabled by default in `config.h`, while the native USB port remains
available for capture commands and dump output.

### Timestamp correction

The board records the time at which it receives a DLT line and the reported
camera latency. It computes an approximate exposure timestamp:

```text
received_ms - lat_ms
```

It then subtracts the board's capture-start millisecond time:

```text
t_ms = max(received_ms - lat_ms - capture_start_ms, 0)
```

The timestamps are therefore nominally relative to the same capture origin used
by sensor timestamps. The camera and sensor time origins are separate clocks,
not a single synchronized hardware timestamp source.

The resulting CSV stores:

- `t_ms`: latency-corrected camera time.
- `dx`: position change.
- `lat_ms`: reported delivery latency.
- `dt_ms`: interval from previous frame.
- `velocity_dx_per_ms`: signed frame-to-frame velocity.
- `abs_velocity_dx_per_ms`: magnitude used for slip comparison.
- `threshold_dx_per_ms`: threshold in the same velocity unit.
- `label`: `slip`, `no_slip`, or `unknown`.

The first row can have `velocity_dx_per_ms` equal to `null` because no previous
camera frame exists.

### Alignment to physical sensors

The firmware also records physical sensor timestamps in microseconds since
capture start. The labeling script converts sensor `t_us` values to milliseconds
and compares them directly with the ground-truth `time_ms`.

This alignment has no second latency correction. The ground-truth generator
already applies the correction in the captured ArUco block. Applying it again
would shift sensor windows by the camera latency.

The alignment is approximate by design. It assumes:

- The board capture starts before motion starts.
- Host and board recording barriers are close enough.
- TCP/UART delivery does not add an unreported delay.
- The reported latency represents the full relevant camera delay.
- Millisecond camera resolution is adequate for the selected window length.

If an experiment has repeated initial `t_ms=0` values, the labeling stage
recognizes that all initial unknown frames belong to the initial clamped
timestamp and marks a window containing that timestamp unknown.

## Artifacts and what they mean

The repository separates source measurements from generated experiment products.

### Raw capture files

`tools/captures/<environment>/*.txt` contain a serial capture transcript and
sensor dumps. They are the source evidence for later stages.

### Ground-truth CSV and summary

`data/GT */**/*.csv` contains one row per camera frame. It is not a sensor
dataset. `dataset_summary.json` records the static reference, threshold estimate,
trial count, and threshold source.

### Labeled window CSV

`data/Labeled */**/*.csv` contains one row per sensor window. Important columns:

- `trial`, `window_index`: trial identity and window position.
- `sensor`, `window_size`: sensor and window configuration.
- `timestamp_ms_sample_*`: sensor timestamps.
- `*_sample_*`: sensor readings.
- `label`: 1, 0, or -1.
- `inside_gt_label`, `next_future_gt_label`: camera labels used for auditing.
- `slip_overlap_fraction`, `no_slip_overlap_fraction`: overlap evidence.
- `gt_rows_inside`: number of camera rows inside the window.
- `label_method`: exact fallback or overlap rule used.

### Prepared detection CSV

The prepared CSV adds generated feature and split columns:

- `split`: `train`, `test`, `excluded_unknown`,
  `excluded_unknown_test`, or `excluded_training_sample`.
- Time-domain feature columns such as `ax__ac_rms`.
- Optional `*_spectral_power_*` band-power columns.
- Metadata retained from the labeled CSV.

Training uses only rows marked `train`. Test uses only known rows marked `test`.
Unknown test rows are retained in the file but marked excluded.

### Manifest and training summary

The `*_detection_manifest.json` records the prepared input, trial split, feature
names, class sampling, unknown counts, spectral settings, and ground-truth
threshold metadata.

The `*_detection_training.json` records the fitted feature names, trial list,
training accuracy, training class counts, convergence, and loss plot path.
The actual reusable model is stored in a corresponding `.joblib` file.

### Predictions and metrics

The `*_detection_predictions.csv` contains only held-out known windows by
default. It records the true label and each enabled model's prediction,
probability, and decision.

The `*_detection_training_predictions.csv` contains in-sample training decisions
for window review plots. These are useful for diagnosing fitting, but they are
not independent test performance.

The `*_detection_metrics.json` contains confusion matrices and metric values.
The associated PNG compares models and summarizes labeling and timing.

### Generated plots

- Window plots show raw sensor samples, window edges, true labels, and model
  decisions.
- Training-loss plots show regularized logistic-loss progression.
- Capture FFT/spectrogram plots support exploratory sensor analysis.
- Detection-comparison plots annotate held-out balanced accuracy.
- Run-summary workbooks combine multiple complete experiment folders.

## Hardware and sensing

### ESP32-C6

The firmware target is an Espressif ESP32-C6 development board using Arduino
through PlatformIO:

- Board: `esp32-c6-devkitm-1`
- Framework: Arduino
- Native USB CDC: enabled
- Serial baud: 115200
- Default capture length: 10,000 samples per sensor
- Capture timeout: 30 seconds
- Progress reporting: once per second

### Accelerometer

The accelerometer implementation supports the MMA8452Q and MMA8451Q on I2C.
The firmware automatically distinguishes the compatible devices.

Defaults:

- I2C address: `0x1D`
- I2C clock: 400 kHz
- Pins: SDA GPIO4, SCL GPIO5
- Output data rate: 800 Hz
- Range: +/-2 g
- High-pass filter: enabled
- Channels: `ax`, `ay`, and `az`

Accelerometer blocks are sampled into a ring buffer. The recorded timestamp is
the time the board reads the sample, rather than the exact hardware interrupt
time. This means it is accurate to approximately one poll interval.

### Piezo film

The piezo sensor is an ADC-based film measurement.

Defaults:

- ADC pin: GPIO1
- Sample rate: 2,000 Hz
- ADC resolution: 12-bit
- Reference voltage: 3.3 V
- Channel: `value`

Voltage values are approximate because the ESP32 ADC is not perfectly linear
and the selected scaling is based on `PIEZO_VREF_V`.

### Piezo disk

The piezodisk receiver uses a dedicated ADC implementation with the same nominal
configuration as the piezo sensor:

- ADC pin: GPIO1 by default
- Sample rate: 2,000 Hz
- ADC resolution: 12-bit
- Reference voltage: 3.3 V
- Channel: `value`

The separate sensor class allows piezo-film and piezodisk acquisitions to be
identified and processed independently.

### Capacitance sensor

The repository also contains a charge-amplifier capacitance sensor
implementation.

Defaults:

- Reset pin: GPIO7
- Cs pin: GPIO10
- Cref pin: GPIO11
- ADC input: GPIO2
- Sample rate: 3,000 Hz
- ADC resolution: 12-bit
- Measurements: two-polarity `stepB - stepA` value in ADC counts

The capacitance sensor is currently a configurable experimental peripheral. It
is not required by the principal slip-detection captures.

### ArUco/visual sensor

The ArUco sensor is a serial transport and timestamping component rather than a
physical sensor block.

The firmware accepts lines in these forms:

```text
$DLT,<delta_mm>,<lat_ms>*<checksum>
$DLT,<dx>,<dy>,<dtheta>,<lat_ms>*<checksum>
```

Its principal behavior is to:

- Verify an XOR checksum.
- Parse position change and reported camera latency.
- Timestamp the incoming frame on the ESP32.
- Subtract reported latency.
- Express time relative to the capture start.
- Clamp visual timestamps before capture start to zero.

The visual block is received through UART0 by default, or another configured
serial interface. The PC bridge can also forward a phone TCP stream to the
board.

## Firmware

The firmware uses a common `Sensor` interface and stores sensor data in RAM
during a capture.

Important firmware files:

- `include/config.h`: board pins, sensor enable flags, rates, ranges, and capture
  limits.
- `include/sensor.h`: sensor interface and sample-buffer abstraction.
- `include/debug_capture.h` / `src/debug_capture.cpp`: arm-record-dump state
  machine.
- `include/aruco_sensor.h`: serial protocol and camera timestamp correction.
- `include/accel_mma8452.h` / `src/accel_mma8452.cpp`: accelerometer driver.
- `include/piezo.h` / `src/piezo.cpp`: piezo-film ADC driver.
- `include/piezodisk.h` / `src/piezodisk.cpp`: piezodisk receiver driver.
- `include/capacitance_sensor.h` /
  `src/capacitance_sensor.cpp`: capacitance measurement.
- `src/main.cpp`: sensor registration and serial command handling.

### Source-level sensor readout

The sensor implementations follow the same execution path:

```text
main.cpp
  -> registerSensors()
  -> addSensor(new SensorType())
  -> Sensor::begin()

runDebugCapture()
  -> Sensor::arm(t0Us)
  -> repeated Sensor::update(nowUs)
  -> SensorT::record(nowUs, values)
  -> CaptureBuffer::push(nowUs - t0Us, values)

runDebugCapture()
  -> Sensor::dump(Serial)
  -> #SENSOR block plus t_us/channel values
```

`include/sensor.h` provides the common abstraction. `SensorT<CH>` owns the fixed
RAM buffer, relative timestamp, channel count, missed-sample count,
overwritten-sample count, and capture-dump format. A sensor implementation only
needs to initialize its hardware, decide when the next sample is due, read the
channels, and call `record()`.

The physical readout implementations are:

| Sensor | Source files | Hardware readout | Capture channels |
|---|---|---|---|
| Accelerometer | `accel_mma8452.h`, `accel_mma8452.cpp` | Poll the MMA8452Q/MMA8451Q status register over I2C, verify ZYX data-ready and overwrite flags, then read six bytes for X/Y/Z | `ax`, `ay`, `az` |
| Piezo film | `piezo.h`, `piezo.cpp` | Read the ESP32 ADC on the configured GPIO on a fixed-period schedule | `value` |
| Piezodisk | `piezodisk.h`, `piezodisk.cpp` | Read the separate piezodisk ADC pin on a fixed-period schedule | `value` |
| Capacitance | `capacitance_sensor.h`, `capacitance_sensor.cpp` | Drive/reset Cs and Cref pins, perform the two-polarity charge-amplifier cycle, subtract ADC step values, and optionally apply second-order filters | `raw_cycle` |
| ArUco visual readout | `aruco_sensor.h`, `main.cpp` | Receive checksum-verified `$DLT` lines from UART/USB, correct latency, and store timestamped `dx`, `dy`, `dtheta`, and latency | `t_ms`, `dx`, `dy`, `dtheta`, `lat_ms` |

### Accelerometer readout

`src/accel_mma8452.cpp` starts I2C on SDA GPIO4 and SCL GPIO5. It reads the
WHO_AM_I register to distinguish the 12-bit MMA8452Q and 14-bit MMA8451Q, sets
the selected range and output data rate, and enters active mode.

While recording, the driver polls the status register approximately four times
per output period. A ZYX data-ready flag permits the six-byte X/Y/Z read. The
shift and counts-per-g values convert the raw register data into signed integer
accelerometer counts. `overwritten_` is incremented if the device reports that
new data replaced unread data.

The dump metadata reports:

```text
rate_hz
range_g
hpf
scale
unit=g
```

At the default 800 Hz and +/-2 g settings, the scale is approximately
`0.0009765625 g/count`. The three axes are independent channels, not a vector
whose magnitude is averaged before feature extraction.

### Piezo and piezodisk readout

Both `src/piezo.cpp` and `src/piezodisk.cpp` use their own fixed-period
schedule. `onArm()` sets the first due time to capture start. `update()` waits
until the due time, calls `analogRead()`, and records the raw ADC count. It then
advances to the next slot and increments `missed_` for every scheduled slot
that the loop passed.

The firmware stores raw ADC counts. The metadata's `scale` and `unit=V` allow
the PC to interpret those counts approximately in volts using the configured
3.3 V reference and ADC resolution.

The physical piezo and piezodisk implementations are similar. The repository
keeps separate sensor names and classes so capture files can identify which
vibration receiver was used. Piezodisk ADC reads use the configured piezodisk
pin and 2 kHz default rate; piezo-film reads use the piezo pin and piezo rate.

### Capacitance readout

`src/capacitance_sensor.cpp` performs a complete charge-amplifier cycle for
every sample. It:

1. Sets Cs low, resets the amplifier, and reads `rA0`.
2. Sets Cs high, waits for settling, and reads `rA1`.
3. Calculates `stepA = rA1 - rA0`.
4. Resets, reads `rB0`, sets Cs low, and reads `rB1`.
5. Calculates `stepB = rB1 - rB0`.
6. Stores `stepB - stepA`.

The result is the unscaled `raw_cycle` value in ADC counts. An optional Butterworth
or Chebyshev band-pass filter can process the cycle before it is converted to an
`int16_t` value. The filter is disabled in the default configuration.

### ArUco readout

`include/aruco_sensor.h` implements an ArUco data receiver without using the
generic `SensorT` RAM buffer because it is asynchronous and uses millisecond
rather than microsecond time fields. It:

- Opens UART0 or the configured UART1/USB interface.
- Reads characters into a bounded line buffer.
- Finds a `$DLT,` payload and checksum suffix.
- Verifies the XOR checksum.
- Supports two-field and four-field DLT records.
- Subtracts reported latency from the board receive timestamp.
- Subtracts the capture-start millisecond timestamp.
- Clamps a negative result to zero.
- Stores at most `CAPTURE_SAMPLES` ArUco records.

The ArUco dump is a separate `#SENSOR aruco` block. The generic capture loop
does not wait for this slow stream to fill a hardware buffer; its update method
is processed continuously while the faster hardware sensor samples are
recording.

### Capture lifecycle

1. The PC sends `capture`.
2. The board arms the enabled sensors and waits for `go`.
3. The PC starts the experiment and sends `go`.
4. Each sensor records to its own RAM buffer.
5. Recording ends because all hardware buffers are full, `stop` is received, or
   the timeout expires.
6. The board dumps metadata and sensor blocks over serial.

ArUco delivery is asynchronous. For normal hardware sensors, the capture can end
when the hardware buffers are full instead of waiting indefinitely for a
camera stream.

### Capture format

Each capture contains:

- Host start/stop timestamps.
- Board capture start/end markers.
- A sensor metadata block.
- One timestamp column and one or more channel columns.
- An end marker for every sensor block.

For example:

```text
#SENSOR accel samples=10000 missed=0 overwritten=0 rate_hz=800 ...
t_us,ax,ay,az
#END accel
```

The sensor metadata includes scale and units, so plotting tools do not need to
infer every sensor format.

## Data acquisition

### Capturing a run

The interactive PC capture utility is `tools/capture.py`. It:

- Finds or accepts a serial port.
- Sends `capture`.
- Waits for the board to arm.
- Sends `go` when Enter is pressed.
- Optionally forwards an ArUco TCP stream to the board.
- Stops on Enter or Ctrl+C.
- Saves the complete serial transcript under `tools/captures/<condition>/`.

Example:

```powershell
python tools/capture.py --condition dry
python tools/capture.py --condition wet
python tools/capture.py --condition "ice cube"
python tools/capture.py --status
```

TCP bridging is available with:

```powershell
python tools/capture.py --aruco-tcp 127.0.0.1:5000 --condition dry
```

### Plotting captures

The general plotting tools support raw captures, FFT plots, spectrograms,
sensor selection, time-window selection, statistics, and comparison plots:

- `tools/plot_capture.py`
- `tools/plot_fft.py`
- `tools/plot_spectogram.py`
- `tools/plot_fft_spectogram_sep.py`
- `tools/plot_compare.py`
- `tools/plot_spectogram.py`

Captures are organized by condition, and plots are generated in matching
condition folders below `tools/plots/`. Use each tool's `--help` option for its
current command-line options.

## Experimental dataset

The repository contains 317 recorded `.txt` captures:

- Dry: 138 captures
- Wet: 132 captures
- Ice cube: 47 captures

The capture names encode the experimental factors:

- Motion trial: `Mov1`, `Mov2`, and so on.
- PLA type: grooved or smooth.
- Sensor: accelerometer, piezo film, or piezodisk.
- Grip pad: `5x8RuggedTPU`, `Silicone`, or `RuggedSilicone`.
- Grip thickness and backing: for example, 5 mm silicone or aluminium with
  double-sided tape.
- Static reference captures: `Static_<sensor configuration>.txt`.

The dry captures include 11 numbered motion trials for the principal sensor and
surface combinations. The wet captures include comparable combinations.
Additional ice-cube captures include 10 or more trials and extra piezodisk
measurements.

The generated image and Excel data are kept separately from the raw source
captures. This includes FFT plots, spectrograms, labeled windows, prepared
features, metrics, confusion matrices, training losses, and run comparisons.

## Visual ground truth

The ground-truth generator is
`tools/slip_detection/scripts/ground_truth/generate_ground_truth.py`.

For each frame, it calculates signed velocity:

```text
velocity = (current dx - previous dx)
           / (current time_ms - previous time_ms)
```

The unit is position-change units per millisecond.

A frame is normally classified by comparing absolute velocity to a threshold:

```text
threshold = mean(|static velocity|) +
            sigma_multiplier * sample_std(|static velocity|)
```

The default multiplier is 3.0. The implementation also supports an absolute
`threshold_dx_per_ms`, which overrides the static-noise-derived threshold.
The current dry configuration, for example, uses `0.001`.

Ground-truth rules include:

- Slip: absolute velocity is above the threshold.
- No-slip: absolute velocity is not above the threshold.
- Unknown: a frame has no positive interval to its preceding frame.
- Unknown: a negative position change is treated as unreliable.
- Missing or unavailable velocity is not silently invented.

Unknown camera frames are retained throughout the labeling stage. They are
marked `-1` and excluded from model fitting and test metrics, but they are not
silently removed from the records that document timing and labeling.

The camera latency-correction and ESP32 time origins are approximate:

- Camera times have millisecond resolution.
- Sensor and ArUco capture origins are established separately.
- Reported transport latency may contain residual error.
- A negative latency-corrected camera time is clamped to zero.
- This can cause multiple initial unknown frames at the same timestamp.

## Sensor-window labeling

`tools/slip_detection/scripts/labeling/label_sensor_windows.py` combines camera
ground truth with a sensor capture.

### Sensor extraction

The script:

- Reads the capture's sensor blocks.
- Ignores the ArUco block unless explicitly requested.
- Detects the sensor and channel names from the file.
- Converts sensor timestamps to milliseconds.
- Flattens sensor samples and timestamps into one wide CSV row per window.

The numeric label convention is:

- `1`: slip
- `0`: no-slip
- `-1`: unknown/ambiguous

### Window rules

The labeling stage uses non-overlapping windows and drops an incomplete final
window. The default window sizes used in experiments are 16, 32, 64, and 128
sensor readings.

The script first counts the ground-truth timestamps inside the sensor window.

- **Zero GT timestamps:** use the latest previous GT label or next future GT
  label, depending on configuration. Negative displacement or missing future
  data can create an unknown result.
- **One GT timestamp:** weight the overlapping intervals of the neighboring
  ground-truth rows. A window is slip if slip overlap is strictly greater than
  50%; it is no-slip if no-slip overlap is strictly greater than 99%; otherwise
  it is unknown.
- **Two GT timestamps:** use pairwise and transition checks, generally based on
  the second row after a spike/unknown check.
- **Three or more GT timestamps:** use the second and third ground-truth labels,
  unless an affecting unknown transition makes the window unknown.

Unknown overlap contributes to the denominator but to neither class fraction.
The output retains audit columns for:

- Middle GT label.
- Next GT label.
- Slip overlap fraction.
- No-slip overlap fraction.
- Slip threshold.
- No-slip threshold.

### Spike handling

By default, the labeler marks a pair of adjacent GT rows unknown when the
velocity of the transition exceeds the GT threshold by 100 times. Sensor
windows affected by that transition are also marked unknown.

This prevents isolated spikes or discontinuities from generating confident
labels based on unreliable camera data.

## Slip-detection models

### Time-domain model

The primary time-domain feature is AC-RMS for each sensor channel:

```text
mean = mean(window samples)
ac_rms = sqrt(sum((sample - mean)^2) / N)
```

AC-RMS is therefore the population standard deviation. It ignores the window
DC mean, unlike regular RMS.

For accelerometer windows, the feature vector is:

```text
[ax_ac_rms, ay_ac_rms, az_ac_rms]
```

For a single-channel piezo or piezodisk, the vector is:

```text
[value_ac_rms]
```

The implementation supports additional generated features:

- Mean
- RMS
- AC-RMS
- Standard deviation
- Mean absolute AC component
- Peak-to-peak
- Minimum
- Maximum
- Maximum absolute AC component

Before training, the logistic-regression pipeline standardizes the feature
columns with a scaler. It then fits L2-regularized logistic regression by
default. The current prepared-feature configuration uses AC-RMS, although
experiment batches also tested more feature combinations.

### Spectral-power model

The spectral model is a second standardized logistic-regression classifier.
For every sensor channel, it calculates FFT power inside configured frequency
bands.

The standard spectral settings are:

- Hann window.
- Remove the window mean.
- Log-transform band power.
- Power floor: `1e-20`.
- Default sample rate: 2,000 Hz for piezo/piezodisk captures.
- Seven default bands between 125 Hz and 1 kHz.

The accelerometer override uses:

- 800 Hz sample rate.
- Six bands from 100-150 Hz through 350-400 Hz.
- These stay below the 400 Hz accelerometer Nyquist frequency.

Spectral band bounds are generated at FFT-bin-aligned edges. They should be
tuned according to sample rate and window length.

### Evaluation metrics

The test script reports:

- Accuracy.
- Balanced accuracy.
- Precision for slip.
- Recall for slip.
- F1 for slip.
- A two-class confusion matrix.
- Per-model held-out predictions.
- In-sample training predictions.
- Training-loss plots.
- A model comparison plot.

Balanced accuracy is the mean of no-slip recall and slip recall. It is the
more useful headline metric in these experiments than raw accuracy, because
the window classes can be imbalanced.

### Trial-level leakage prevention

All windows from a trial are assigned to exactly one partition. The held-out
test size is 20% of trials by default, using `GroupShuffleSplit`.

Training sampling happens only after this trial split. Unknown windows are
excluded before fitting and metrics. Held-out test windows are never sampled or
resampled.

The preparation step can balance training classes by reducing both classes to
the minority class count. Slip is never oversampled. The manifest records:

- Trial assignments.
- Training and test row counts.
- Excluded unknown rows.
- Removed training rows.
- Sampled slip/no-slip counts.
- Ground-truth threshold metadata.

## Experiment workflow

The pipeline is implemented in `tools/slip_detection/main.py` and runs a selected
sequence of stages:

1. Generate visual ground truth.
2. Label sensor windows.
3. Plot selected windows.
4. Prepare detection features.
5. Train detector models.
6. Evaluate on held-out trials.

The stage order is fixed even if the configuration stores a different list:

```text
ground truth -> labeling -> plotting/prepared data -> training -> testing
```

The config is `tools/slip_detection/config.json`. It controls:

- Capture and output paths.
- Dataset condition.
- Expected trial count.
- Ground-truth threshold.
- Window size and overlap thresholds.
- Enabled detection features.
- Trial split ratio.
- Training sampling.
- Spectral bands and sensor overrides.
- Random state.
- Which windows to plot.

A complete pipeline run uses:

```powershell
.\.venv\Scripts\python.exe tools\slip_detection\main.py
```

### Batch experiments

`run_all_experiments.py` discovers complete numbered trials for a condition,
runs every matching sensor/surface combination, and writes run-specific output
under the selected environment and folder name.

It supports a prompt or timestamp-based folder name and creates:

- Ground-truth files.
- Labeled window CSVs.
- Prepared-feature CSVs.
- Joblib model artifacts.
- Metrics JSON.
- Predictions CSV.
- Window and comparison plots.
- Batch logs and a batch summary.

Useful commands:

```powershell
.\.venv\Scripts\python.exe tools\slip_detection\run_all_experiments.py --dry-run
.\.venv\Scripts\python.exe tools\slip_detection\run_all_experiments.py
```

The dry run verifies complete trial counts and reports configuration without
writing an experiment.

### Cross-run comparison

`summarize_detection_runs.py` compares complete folders for a single
environment:

- Pooled metrics combine condition-level confusion matrices.
- Macro metrics calculate a score per condition and then summarize mean,
  population standard deviation, and range.
- An Excel workbook contains run comparisons, condition results, charts, filters,
  and metric definitions.

Example:

```powershell
.\.venv\Scripts\python.exe tools\slip_detection\summarize_detection_runs.py --environment dry --details
.\.venv\Scripts\python.exe tools\slip_detection\summarize_detection_runs.py --environment "ice cube"
.\.venv\Scripts\python.exe tools\slip_detection\summarize_detection_runs.py --environment wet
```

The repository also stores generated workbooks:

- `data/Detection results/dry/dry_detection_analysis.xlsx`
- `data/Detection results/ice cube/ice_cube_detection_analysis.xlsx`
- `data/Detection results/wet/wet_detection_analysis.xlsx`

## Repository structure

```text
.
|-- platformio.ini                 PlatformIO ESP32-C6 environment
|-- include/                       Firmware sensor interfaces and configuration
|-- src/                           Firmware implementations and capture state machine
|-- test/                          PlatformIO test placeholder
|-- log/                           Development and experimental notes
|-- tools/
|   |-- capture.py                 Interactive serial acquisition and capture saving
|   |-- plot_capture.py            Raw sensor plotting
|   |-- plot_fft.py                FFT plotting
|   |-- plot_spectogram.py         Spectrogram plotting
|   |-- plot_compare.py            Capture comparison plotting
|   |-- captures/                  Raw dry/wet/ice-cube captures
|   |-- plots/                     Generated plots
|   `-- slip_detection/
|       |-- config.json            Main experiment configuration
|       |-- main.py                Configured six-stage pipeline
|       |-- run_pipeline.py        Single pipeline runner
|       |-- run_all_experiments.py Batch runner
|       |-- summarize_detection_runs.py
|       |-- spec_bins.py           FFT-band generation
|       |-- requirements.txt
|       |-- scripts/               Ground truth, labeling, and detection stages
|       |-- tests/                  Pipeline unit tests
|       `-- data/                  Generated GT, labeled windows, and results
`-- README.md                      This repository report
```

## Setup

### Firmware

Install PlatformIO, open this repository, and build/upload the `esp32c6`
environment:

```powershell
pio run
pio run -t upload
pio device monitor -b 115200
```

Configure sensors and pins in `include/config.h`. Sensor selection controls
both hardware initialization and capture RAM allocation.

### Python environment

Create or reuse a virtual environment from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install pyserial matplotlib numpy scipy scikit-learn openpyxl
python -m pip install -r tools\slip_detection\requirements.txt
```

The slip-detection dependencies are:

- matplotlib
- numpy
- scipy
- scikit-learn
- openpyxl

## Commands

### Board commands

Send these through the serial monitor or the capture utility:

- `capture`: arm and capture enabled sensors.
- `status`: print uptime, free heap, sensor count, and sensor settings.
- `help`: list commands.
- `go`: begin an armed capture.
- `stop`: stop recording early.
- `abort`: cancel before recording starts.

### Capture and plotting

```powershell
python tools/capture.py --condition dry
python tools/plot_capture.py --condition dry
python tools/plot_capture.py --sensors accel --window 0 2
python tools/plot_fft.py --help
python tools/plot_spectogram.py --help
```

### Slip-detection stages

Generate ground truth:

```powershell
python tools/slip_detection/scripts/ground_truth/generate_ground_truth.py
```

Label a sensor:

```powershell
python tools/slip_detection/scripts/labeling/label_sensor_windows.py `
  --gt-csv "tools/slip_detection/data/GT dry/example.csv" `
  --window-size 16
```

Prepare and train/evaluate:

```powershell
python tools/slip_detection/scripts/detection/clean_detection_data.py
python tools/slip_detection/scripts/detection/train_detection.py
python tools/slip_detection/scripts/detection/test_detection.py
```

The pipeline runner and batch runner should normally be preferred over invoking
individual stages because they validate paths and preserve run-specific
configuration.

## Testing

Python tests are in `tools/slip_detection/tests/`. They cover:

- Ground-truth generation and thresholds.
- Sensor block detection.
- Unknown GT preservation.
- Window overlap and spike labeling.
- Repeated initial camera timestamps.
- Window plotting.
- Trial-level splitting.
- Batch configuration and path isolation.
- Dry-run behavior.
- Frequency-band generation.
- Detection run summary workbooks.

Run the available suite from the repository root:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tools\slip_detection\tests -p "test_*.py"
```

No firmware unit tests are yet implemented in `test/`; that directory is the
PlatformIO test placeholder.

## Key findings and limitations

### Development observations

The development log records several sensor experiments:

- A piezo placed inside a PLA container behind sandpaper gave no response.
  The piezo had poor or uncontrolled contact with the transmitting surface.
- The piezo was moved to a position directly behind the sandpaper.
- Sandpaper against the smooth red tape-like surface did not show meaningful
  results in raw data or FFT plots.
- Increasing piezo sampling from 1 kHz to 4 kHz did not reveal clear
  frequency spikes or useful average-power differences.
- The later carpet-like/rugged surface experiments were intended to provide
  more continuous vibration transfer and reduce the effect of isolated stiff
  sandpaper grains.

These observations explain why the current dataset and experiments emphasize
the rugged TPU/silicone pad combinations and the accelerometer/piezodisk
comparison.

### Example evaluation results

The stored metrics show the difference between environments and sensor types.
They are examples from particular run folders and should not be treated as a
single final benchmark:

- In one dry N16 accelerometer groove-PLA run, time-domain AC-RMS achieved
  85.5% accuracy and 75.6% balanced accuracy on the held-out windows.
  The spectral model achieved 77.1% accuracy and 73.5% balanced accuracy.
- In one wet N16 piezo-film groove-PLA run, both models were near chance:
  AC-RMS had 48.6% accuracy and 49.7% balanced accuracy; the spectral model
  had 51.9% accuracy and 52.6% balanced accuracy.

These examples support careful, environment-specific conclusions. A result
near chance means the tested features could not distinguish the held-out visual
labels reliably, not that slip was absent.

### Data-alignment limitations

- ArUco camera timestamps and sensor timestamps share a nominal capture origin
  but do not come from one hardware clock.
- Reported latency correction is approximate.
- Frames may arrive irregularly or with a noisy interval.
- Position velocity divides change by short intervals, amplifying measurement
  noise.
- Camera ground truth is based on frame-to-frame position change and does not
  explicitly measure force or true material slip.
- Ground-truth and window-label quality therefore limit the detector quality.

### Sampling limitations

- Accelerometer timestamps reflect board reads, not interrupt timestamps.
- Piezo ADC readings are approximate in voltage.
- `analogRead` can be blocking and may prevent the configured ADC rate from being
  achieved exactly.
- Memory is allocated per sensor and capture.
- The default capture stores 10,000 samples per sensor.
- The status command reports free heap and missed/overwritten samples.
- Continuous streaming is not implemented; capture data becomes available only
  after recording ends.

### Evaluation limitations

- Some experiments have very few complete trials.
- Trial holdout is sensitive to which physical trials are assigned to test.
- Window-level metrics contain correlated windows from each trial.
- Balanced accuracy is more informative than raw accuracy, but it does not solve
  weak ground truth or poor camera alignment.
- In-sample training plots are diagnostics, not independent evidence of
  generalization.
- Existing metrics are stored from named experimental runs and may use slightly
  different windows, thresholds, or feature sets.

## Reproducing and extending the work

To reproduce the existing workflow:

1. Build and upload the ESP32 firmware.
2. Use `capture.py` to record a new dry/wet/ice-cube condition.
3. Verify the capture contains the expected sensor and ArUco blocks.
4. Set the condition and trial count in `config.json`.
5. Generate ground truth and inspect `dataset_summary.json`.
6. Label the sensor windows and inspect unknown counts and GT overlap statistics.
7. Prepare, train, and test both configured models.
8. Compare held-out metrics, confusion matrices, and plots.
9. Repeat as a complete batch and compare all conditions.

When changing a major setting, rerun every dependent stage:

- Change window size: rerun ground truth, labeling, preparation, training, and
  testing.
- Change spectral bands: rerun preparation, training, and testing.
- Change features: rerun preparation and training/testing.
- Change ground-truth thresholds: rerun ground truth through testing.
- Change trial holdout: rerun preparation, training, testing, and plotting.

Good extensions include:

- Interrupt-based accelerometer timestamps.
- A calibrated ADC or voltage reference.
- Time synchronization from a shared clock or capture signal.
- Camera smoothing and latency distributions.
- Intertrial and intersensor uncertainty analysis.
- Cross-condition evaluation.
- Additional window models such as recurrent or convolutional classifiers.
- On-device inference after an offline model is validated.
- Firmware unit tests for protocol parsing and capture completion.
