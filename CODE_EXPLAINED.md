# CODE EXPLAINED — files, responsibilities and libraries

`video2glove` turns plain hand **videos** (or **photos**) into synthetic **data-glove
datasets** — flex + IMU (accelerometer/gyroscope) + touch — calibrated to real
glove recordings, supporting **single-hand** (A3 format) and **dual-hand** output.

## Project layout

```
video2glove/
├── v2g                     # launcher: always uses the .venv312 Python 3.12 env
├── src/
│   ├── core.py             # constants, schemas, geometry, calibration transforms
│   ├── extract.py          # MediaPipe front-end: landmarks -> orientation/curl/touch
│   ├── sensors.py          # orientation/curl -> accel/gyro/flex/touch (single & dual)
│   ├── export.py           # build the CSV dataframes + metadata/plots
│   └── video2glove.py      # command-line interface, per-video / batch driver
├── build_calibration.py    # real dataset -> calibration/a3_stats.json (fixed params)
├── make_alphabet_dataset.py# external ASL photos -> English alphabet CSV (A-Y)
├── make_multi_person_alphabet.py # multiple source photos per letter -> A-Z CSV
├── make_dynamic_letters.py # dynamic J/Z videos -> A3 CSV
├── compare.py              # synthetic vs real statistics report
├── validate.py             # real-data grouped validation
├── build_signbridge_calibration.py  # SignBridge real stats
├── to_signbridge.py        # A3 CSV -> SignBridge raw format/units
├── compare_signbridge.py   # direct SignBridge-vs-SignBridge comparison
├── tests/test_pipeline.py  # single + dual self-test (./v2g test)
├── calibration/a3_stats.json
├── output/
│   ├── single_hand/        # A3 27-column CSVs (default single-hand mode)
│   └── dual_hand/          # 33-column CSVs (--dual mode)
├── METHOD.md               # the maths: sequence -> sensors, incl. gravity handling
└── CODE_EXPLAINED.md       # this file
```

## Libraries

| Library | Version | Used for |
|--------|---------|----------|
| **Python** | 3.12 (`.venv312`, via `uv`) | runtime. System Python 3.14 breaks MediaPipe; 3.12 is required. |
| **mediapipe** | 0.10.21 | `mp.solutions.hands` — 21 3-D hand landmarks per frame (the "eyes"). |
| **opencv-python-headless** | 4.11.0.86 | read video/image, BGR↔RGB, optional overlay rendering. |
| **numpy** | 1.26.4 | all vector/matrix math (orientation, curls, sensor arrays). |
| **scipy** | 1.17.1 | `spatial.transform.Rotation` (quaternions/rotvec/align) and `signal.savgol_filter` (low-pass smoothing). |
| **pandas** | 3.0.6 | assembling and writing the CSV dataframes. |
| **matplotlib** | — | optional `--plot` sensor plots. |

`v2g` is a thin bash launcher that sets `PYTHONPATH` and always runs
`.venv312/bin/python`, so the correct interpreter is used automatically.

## File-by-file

### `src/core.py` — constants & math
* **Constants**: MediaPipe indices, `MAX_CURL_DEG=170`, `GRAVITY=9.81`,
  `PALM_METERS=0.09` (wrist-motion scale).
* **Schemas**: `A3_COLUMNS` (27 columns, single hand) and `DUAL_COLUMNS`
  (33 columns, `sample_id, person_id, frame, time_s, label` + 10 flex + 2 IMU +
  touch + `R_present`/`L_present`).
* **Landmark constants**: MediaPipe indices, `FINGER_JOINTS` (base/mid/tip per
  finger), `MAX_CURL_DEG=170`, `GRAVITY=9.81`.
* **`Calibration`**: loads `a3_stats.json`; exposes `flex_range`, `gyro_std`,
  `accel_mean`, `output_map`, plus the **fixed** `gyro_gain_fixed`,
  `accel_align_quat`, `linear_accel_gain`, and optional `flex_curve`.
* **Geometry**: `hand_frame` (builds the hand rotation `R`), `quat_from_matrix`,
  `curl_angle_deg`, `angle_between`, `touch_from_distance`, `palm_size`.
* **Motion**: `angular_velocity_body` (body-frame deg/s between two orientations).
* **Transforms**: `map_flex` (linear **or** fitted polynomial curl→flex),
  `gravity_accel` (`Rᵀ·[0,0,−9.81]`), `align_accel_fixed` (ONE fixed mounting
  rotation, not per clip), `linear_accel_world` (wrist second derivative),
  `smooth_series` / `smooth_quats` (Savitzky–Golay low-pass), `resample`,
  `minmax_norm`.

### `src/extract.py` — MediaPipe front-end
* `FrameFeatures` / `MultiHandFeatures` dataclasses (quats, curls, touch, times,
  fps, validity mask).
* `_detections_by_label`: robust handedness for image **and** world landmarks —
  MediaPipe can drop or duplicate a side; missing sides are filled with leftovers.
* `extract_hands`: runs Hands over a video, returns per-frame landmarks.
* `extract_features`: landmarks → `FrameFeatures` (orientation, curls, touch,
  **wrist trajectory** for motion accel). Uses world landmarks when available.
* `extract_one_image`: same pipeline for a **single photo** (used by the alphabet
  generator).
* `interpolate_missing`: fills dropped frames before sensor synthesis.

### `src/sensors.py` — sensor synthesis
* `features_to_sensors` (single hand): low-passed quats; flex via `map_flex`;
  accel = `gravity_accel` + small `linear_accel_world` term + ONE
  `align_accel_fixed` rotation; gyro via `angular_velocity_body` times the ONE
  `gyro_gain_fixed` gain (static clips get a noise floor, moving clips are not
  re-scaled); optional `--match-alpha` statistical matching; returns 13 channels.
* `features_to_sensors_dual`: same per hand (`R_`/`L_`) with the same fixed
  gain/rotation; adds `present` flags (absent hand → zeroed channels); both hands
  share the same 5-flex reference because the gloves are identical.
* `_match_channel`, `resample_sensors`: helpers for alpha-matching and length.

### `src/export.py` — CSV assembly
* `build_dataframe`: single-hand A3 dataframe (gesture metadata, sensors,
  `Output` mapping or explicit `output=`, and the `*_norm` min-max columns).
* `build_dual_dataframe`: dual-hand dataframe (`sample_id/person_id/frame/time_s/
  label` + prefixed channels).
* `resample_times`, `write_outputs` (CSV + `.meta.json`), `save_plot`,
  `save_dual_plot`.

### `src/video2glove.py` — CLI
* Choices of mode (`--dual`), length (`--native`, `--fps`, `--frames`),
  hand (`--hand right|left|any`), calibration (`--match-alpha`, `--flex-invert`,
  `--gyro-gain`), output control (`--out`, `--outdir`), and a `--manifest` batch
  mode. Default output dir is `output/single_hand` (or `output/dual_hand`).

### `build_calibration.py`
* Reads the real `normalized_dataset.csv`, computes per-channel and per-label
  statistics, the mean accelerometer vector and label→`Output` map.
* Writes the **fixed** parameters used for all clips: `accel_align_quat`
  (`null` unless measured and supplied via `--accel-align-quat`),
  `gyro_gain_fixed` (default 0.3), `linear_accel_gain` (default 0.15), and
  optional `flex_curves` (fit with `--flex-samples CSV`).
* Options: `--gyro-gain-fixed`, `--linear-gain`, `--flex-samples`, `--flex-degree`.

### `make_alphabet_dataset.py`
* Downloads ASL letter **photos** from the public HuggingFace dataset
  `Marxulia/asl_sign_languages_alphabets_v03` (not our glove data), keeps the
  first photo per letter that MediaPipe can detect, converts each to a static
  100-frame recording through the same pipeline, and concatenates all letters
  into `output/single_hand/english_alphabet_single_hand.csv` (A–Y, no J/Z).

### `compare.py`
* Side-by-side statistics of a synthetic CSV vs the real A3 reference (min/max/
  mean/std per channel), with `--side R|L` for dual files.

### `to_signbridge.py` + `build_signbridge_calibration.py`
* Build stats from the real English `static_signs.csv`, then convert our A3 CSV
  into the exact SignBridge schema/units (`timestep, flex1..5, ax..az, gx..gz,
  label, session_id`) for direct comparison. Modes: `meanstd` (default) or
  `minmax`.

### `validate.py`
* Evaluates classifiers on REAL glove datasets only (E1, SignBridge, A3).
  Scalers are fit on the train split only and splits are grouped by real
  subject/session/person. Reports 10-run mean±std accuracy. Run with
  `./v2g validate --all --runs 10`.

### `tests/test_pipeline.py`
* Asserts single output = 100 rows × 27 A3 columns and dual output = 33 columns
  with 10 flex / 2 IMU / 4 touch and correct resampling. Run with `./v2g test`.

## Common commands

```bash
./v2g gen --input videos/alef.mp4 --label alef --person 0 --plot   # single -> output/single_hand
./v2g gen --input clip.mp4 --dual --label "hi"                     # dual   -> output/dual_hand
./v2g gen --input clip.mp4 --dual --fps 30 --label "hi"            # dual, resampled
./v2g calibrate                                                    # rebuild a3_stats.json
./v2g alphabet                                                     # English A-Y (no J/Z) CSV
./v2g compare --syn output/single_hand/alef_P0.csv --label alef
./v2g validate --all --runs 10
./v2g test
```

See **METHOD.md** for the mathematics (gravity projection, fixed mounting
rotation, motion accel, fixed gyro gain, smoothing, and validation).
