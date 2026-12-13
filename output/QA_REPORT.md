# QA Report — English Alphabet Single-Hand Dataset & Videos

**Project:** `/home/fisal/video2glove`
**Validator:** QA/validation agent (read-only; only this report was created)
**Interpreter:** `/home/fisal/video2glove/.venv312/bin/python` (numpy 1.26.4, pandas 3.0.6, opencv 4.11.0, mediapipe 0.10.21)
**Files checked (read-only):**
- CSV: `output/single_hand/english_alphabet_single_hand.csv` (BOM / utf-8-sig encoded)
- Meta: `output/single_hand/english_alphabet_single_hand.meta.json`
- Calibration: `calibration/a3_stats.json`
- Schema: `src/core.py` (`A3_COLUMNS`)
- Clips: `output/single_hand/alphabet_videos/*.mp4`
- Reel: `output/single_hand/alphabet_demo.mp4`
- Builder: `make_alphabet_dataset.py`

---

## Summary verdict

**PASS** — All required acceptance criteria pass.

- CSV: 27 columns, exact A3 column order, 2400 rows, 24 letters (A–Y without J,Z), 100 rows/letter, correct 0-based `Output`, no NaN/inf, flex within calibration range, all 8 `*_norm` columns in [0,1] and reproduced from raw + calibration min/max (max abs error ≈ 5e-10, tolerance 1e-3).
- Videos: 24 per-letter clips, each 48 frames / 640×480 / 30 fps / size > 0, MediaPipe green marks present in ≥47/48 frames for every clip; reel = 1212 frames / 640×480 / 30 fps.
- Provenance: source is the external HuggingFace dataset `Marxulia/asl_sign_languages_alphabets_v03` (not the user's glove datasets); `missing` empty; all 24 letters `ok:true`.

Two informational observations (not failures, see Issues): the synthetic `Accel_x` dips below the calibration channel minimum, and clip `T` has one frame without a strong-green mark (47/48, still above the 40 threshold).

---

## Per-check results

| # | Check | Result | Evidence |
|---|-------|--------|----------|
| 1.1 | CSV column count = 27 | **PASS** | 27 columns |
| 1.2 | Column ORDER == `A3_COLUMNS` | **PASS** | exact ordered match |
| 1.3 | Row count == 2400 | **PASS** | 2400 data rows (2401 lines incl. header) |
| 1.4 | 24 unique letters = A–Y excl. J,Z | **PASS** | 24 letters, correct set |
| 1.5 | Each letter == 100 rows | **PASS** | min=100, max=100 across all 24 |
| 1.6 | `Output` = 0-based index, 24 distinct, J=9/Z=25 absent | **PASS** | A=0…I=8, K=10…Y=24; {9,25} absent |
| 1.7 | `Output` constant within each letter | **PASS** | 1 unique Output value per letter |
| 1.8 | No NaN / inf in any column | **PASS** | NaN=0, inf=0 |
| 1.9 | F0..F4 within calibration min/max (±1e-6) | **PASS** | all 5 flex channels within range |
| 1.10 | Accel/Gyro plausible | **PASS*** | see sensor ranges; `Accel_x` min below calib (informational) |
| 1.11 | `*_norm` recompute matches minmax (tol 1e-3) | **PASS** | max abs err = 4.97e-10 |
| 1.12 | `*_norm` all in [0,1] | **PASS** | all 8 norm columns in [0,1] |
| 1.13 | No gyro norm columns | **PASS** | norm only F0–F4 + Accel_x/y/z (8 cols) |
| 2.1 | 24 per-letter clips A–Y (no J,Z) | **PASS** | 24 files; 0 extra clips |
| 2.2 | Each clip 48 frames | **PASS** | all = 48 |
| 2.3 | Each clip 640×480 | **PASS** | all = 640×480 |
| 2.4 | Each clip fps 30 | **PASS** | all report 30.0 |
| 2.5 | Each clip size > 0 | **PASS** | min 182,498 bytes |
| 2.6 | MediaPipe green present, flag <40/48 | **PASS** | min 47/48, max 48/48; none below 40 |
| 2.7 | Reel = 1212 frames | **PASS** | 1212 frames (=60 title + 24×48) |
| 2.8 | Reel 640×480 / 30 fps | **PASS** | 640×480, 30.0 fps, 5,760,373 bytes |
| 3.1 | Source = external HF dataset (not glove sets) | **PASS** | `Marxulia/asl_sign_languages_alphabets_v03` |
| 3.2 | Meta `note` disclaims glove datasets | **PASS** | "external photos (not our glove datasets)" |
| 3.3 | All 24 letters `ok:true` | **PASS** | 24/24 ok |
| 3.4 | `missing` is empty | **PASS** | `[]` |
| 3.5 | All 24 `src` URLs reference HF dataset | **PASS** | 24/24 |

`*` Flex calibration check is the explicit pass criterion; accel/gyro plausibility is reported and discussed below.

---

## Flex range vs calibration

| Channel | CSV min | CSV max | Calib min | Calib max | Within |
|---|---|---|---|---|---|
| F0 | 337.171288 | 499.905060 | 326.0 | 670.0 | ✅ |
| F1 | 565.168710 | 819.096437 | 559.0 | 853.0 | ✅ |
| F2 | 538.223978 | 840.781104 | 536.0 | 856.0 | ✅ |
| F3 | 504.426931 | 835.000000 | 503.0 | 835.0 | ✅ |
| F4 | 516.534124 | 833.000000 | 500.0 | 833.0 | ✅ |

Note: F3/F4 maxima equal the calibration maxima because flex mapping clamps to the channel top (their `_norm` max is exactly 1.0). Expected.

## Accel / Gyro ranges (plausibility)

| Channel | CSV min | CSV max | Calib min | Calib max | Within calib |
|---|---|---|---|---|---|
| Accel_x | -4.143923 | 9.775466 | 0.894824 | 19.530615 | ❌ (below min) |
| Accel_y | -1.375379 | 9.629270 | -4.983740 | 10.273730 | ✅ |
| Accel_z | -6.970500 | 1.387678 | -10.115820 | 8.225684 | ✅ |
| Gyro_x | -1.648637 | 1.419546 | -8.526717 | 3.961832 | ✅ |
| Gyro_y | -1.294501 | 1.253777 | -10.167939 | 3.725191 | ✅ |
| Gyro_z | -1.235414 | 1.177889 | -2.946565 | 9.557252 | ✅ |

All magnitudes are physically plausible (gravity ±9.81 m/s² range; gyro within calibration envelope). `Accel_x` going slightly negative is a gravity-projection artifact (fixed mounting rotation), not a data-integrity error; not a stated failure criterion.

## `*_norm` recomputation (from CSV raw + calibration min/max)

| Norm col | Raw | got min | got max | max abs err | in [0,1] | match |
|---|---|---|---|---|---|---|
| F0_norm | F0 | 0.032475 | 0.505538 | 4.85e-10 | ✅ | ✅ |
| F1_norm | F1 | 0.020982 | 0.884682 | 4.76e-10 | ✅ | ✅ |
| F2_norm | F2 | 0.006950 | 0.952441 | 4.72e-10 | ✅ | ✅ |
| F3_norm | F3 | 0.004298 | 1.000000 | 4.97e-10 | ✅ | ✅ |
| F4_norm | F4 | 0.049652 | 1.000000 | 4.95e-10 | ✅ | ✅ |
| norm_ax | Accel_x | 0.000000 | 0.476537 | 4.59e-10 | ✅ | ✅ |
| norm_ay | Accel_y | 0.236498 | 0.957761 | 4.93e-10 | ✅ | ✅ |
| norm_az | Accel_z | 0.171486 | 0.627184 | 4.51e-10 | ✅ | ✅ |

Gyro has no `*_norm` columns (confirmed). All within tolerance 1e-3 (actual errors are float round-off only).

---

## Per-letter 100-row and video-frame details

| Letter | CSV rows | Output | Clip frames | Res | FPS | Green frames / 48 | Clip bytes |
|---|---|---|---|---|---|---|---|
| A | 100 | 0 | 48 | 640×480 | 30 | 48 | 235,154 |
| B | 100 | 1 | 48 | 640×480 | 30 | 48 | 182,498 |
| C | 100 | 2 | 48 | 640×480 | 30 | 48 | 195,652 |
| D | 100 | 3 | 48 | 640×480 | 30 | 48 | 247,244 |
| E | 100 | 4 | 48 | 640×480 | 30 | 48 | 207,910 |
| F | 100 | 5 | 48 | 640×480 | 30 | 48 | 208,962 |
| G | 100 | 6 | 48 | 640×480 | 30 | 48 | 200,996 |
| H | 100 | 7 | 48 | 640×480 | 30 | 48 | 203,593 |
| I | 100 | 8 | 48 | 640×480 | 30 | 48 | 209,703 |
| K | 100 | 10 | 48 | 640×480 | 30 | 48 | 193,184 |
| L | 100 | 11 | 48 | 640×480 | 30 | 48 | 188,343 |
| M | 100 | 12 | 48 | 640×480 | 30 | 48 | 251,193 |
| N | 100 | 13 | 48 | 640×480 | 30 | 48 | 236,621 |
| O | 100 | 14 | 48 | 640×480 | 30 | 48 | 224,916 |
| P | 100 | 15 | 48 | 640×480 | 30 | 48 | 238,802 |
| Q | 100 | 16 | 48 | 640×480 | 30 | 48 | 214,566 |
| R | 100 | 17 | 48 | 640×480 | 30 | 48 | 327,227 |
| S | 100 | 18 | 48 | 640×480 | 30 | 48 | 249,212 |
| T | 100 | 19 | 48 | 640×480 | 30 | **47** | 445,506 |
| U | 100 | 20 | 48 | 640×480 | 30 | 48 | 252,273 |
| V | 100 | 21 | 48 | 640×480 | 30 | 48 | 321,652 |
| W | 100 | 22 | 48 | 640×480 | 30 | 48 | 240,144 |
| X | 100 | 23 | 48 | 640×480 | 30 | 48 | 292,175 |
| Y | 100 | 24 | 48 | 640×480 | 30 | 48 | 276,217 |

- Per-letter CSV rows: all exactly 100 (2400 total). ✅
- All 24 clips present; no extra clips. ✅
- Green-mark detection criterion: BGR with G>200, B<90, R<90, ≥1 px per frame. Strong-green originates from the MediaPipe overlay (wrist "L"/"R" label drawn `(0,255,0)` and default landmark/connection styles). All clips ≥47/48, so none fall below the 40/48 flag threshold. ✅
- Reel `alphabet_demo.mp4`: 1212 frames, 640×480, 30.0 fps, 5,760,373 bytes. ✅ (Green present in 1211/1212 frames; the reel green check was not a required pass criterion, only dimensions/frames/fps were.)

---

## Provenance

- `source_dataset`: `Marxulia/asl_sign_languages_alphabets_v03` — external HuggingFace dataset. ✅
- `note`: "English ASL static letters from external photos (not our glove datasets)." ✅
- Confirmed the builder (`make_alphabet_dataset.py`) fetches photos via the HuggingFace datasets-server (`DATASET = "Marxulia/asl_sign_languages_alphabets_v03"`); it does **not** read `~/sign_language_glove_Data_sets`. ✅
- `missing`: `[]`. ✅
- All 24 letters have `ok:true` (24/24), and all 24 `src` URLs reference the HF dataset. ✅
- `letters` in meta = A–Y excluding J,Z; `rows`=2400; `frames_per_letter`=100. ✅

---

## Issues found

| Severity | Issue | Detail |
|---|---|---|
| Low (informational) | `Accel_x` below calibration minimum | CSV `Accel_x` min = -4.143923 vs calibration min 0.894824. Physically plausible (gravity projection); `norm_ax` correctly clips to 0.0 for those rows. Not a stated failure criterion. |
| Info | Clip `T` has one non-green frame | 47/48 frames contain strong-green marks (still ≥ 40 threshold → PASS). |

No blocking or data-integrity failures were found. All mandated acceptance criteria pass.

---

### Environment / method notes
- CSV read with `pandas.read_csv(..., encoding="utf-8-sig")` to handle the UTF-8 BOM (`\ufeff`) prefix on `Gesture_id`.
- Norm recomputation used `clip((raw - lo)/(hi - lo), 0, 1)` with `lo/hi` from `calibration/a3_stats.json` channels, compared to the CSV `*_norm` columns.
- Green detection sampled every decoded frame of each clip; resolution/frame-count/fps read from `cv2.VideoCapture` properties after full decode.
- No source code or existing data files were modified; this report is the only file created.
