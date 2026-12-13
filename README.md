# video2glove

Generate **glove-style sensor datasets** from a plain **hand video**, so you can
produce large sign-language training data **without wearing the glove**.

Two output modes:

| Mode | Flag | Sensors | Use |
|---|---|---|---|
| **Single hand** | *(default)* | 5 flex + 1 IMU + 2 touch, A3 format | letters / one-hand signs |
| **Dual hand** | `--dual` | **10 flex + 2 IMU** + 4 touch + presence | **words & sentences** (both hands) |

```
video ──► MediaPipe Hands (up to 2 hands) ──► geometry/math ──► glove CSV ──► compare vs real
```

## Can you have 10 flex + 2 IMU without a 10-flex dataset?

**Yes.** Generation does not need a matching dataset — you only need a reference to
calibrate the *scale* of each channel. We calibrate **each hand independently to the
same 5-flex reference** (A3), assuming the glove hardware is identical on both hands.
So `R_F0..R_F4` and `L_F0..L_F4` share the same per-finger ranges as the real 5-flex
data. The missing 10-flex dataset only limits how well you can *validate* a real
two-glove build — it does **not** block generating the data.

> When you eventually build the real two-hand glove, record a little paired data to
> fine-tune calibration; until then the symmetry assumption is the correct default.

## What it does

1. **Detect** 21 landmarks per hand per frame (up to 2 hands).
2. **Fingers**: joint curl angle per finger → raw flex value.
3. **IMU per hand**: hand orientation → quaternion → gyroscope (angular velocity) and
   accelerometer (gravity projected into the hand frame).
4. **Contacts**: thumb-to-index / thumb-to-middle distance → touch bits.
5. **Time axis**: single-hand letters → 100 frames (A3); dual-hand words/sentences →
   **variable length by default** (`--native`), or `--fps F` / `--frames N` to resample.
6. **Calibrate** to the real data: per-channel ranges, optional per-label mean/std.
7. **Compare** generated CSVs against the real A3 data (per hand).

This is *cross-modal / synthetic sensor-data generation*. Best for **pretraining /
augmentation**; keep a small real-glove set to close the domain gap.

## Why a Python 3.12 venv

System Python here is 3.14; `mediapipe==1.3.0` (LiteRT build) gets `SIGKILL`ed on this
machine. The project runs on **Python 3.12.16** in `.venv312` with classic
`mediapipe==0.10.21`. `./v2g` always uses that venv.

## Dual-hand output columns (33)

```
sample_id, person_id, frame, time_s, label,
R_F0..R_F4, L_F0..L_F4,                        # 10 flex
R_Accel_x/y/z, L_Accel_x/y/z,                  # 2 accelerometers
R_Gyro_x/y/z,  L_Gyro_x/y/z,                   # 2 gyroscopes
R_Index_Touch, R_Middle_Touch,                 # 4 touch bits
L_Index_Touch, L_Middle_Touch,
R_present, L_present                           # mask: 1 = hand was detected
```

`X_present = 0` means that hand was not visible on that frame (channels keep an
interpolated value; mask them in training). A hand never seen in the clip is all-zero.

Single-hand A3 mode keeps the original 27-column A3 schema (with `*_norm` columns).

## Quick start

```bash
cd ~/video2glove
./v2g test                     # math self-test (single + dual, no camera)
./v2g calibrate                # (re)build stats from the real A3 dataset

# one-hand letter -> A3 CSV (100 frames)
./v2g gen --input videos/alef.mp4 --label alef --person 0 --plot

# TWO hands, word/sentence, keep full length (10 flex + 2 IMU)
./v2g gen --input videos/sentence.mp4 --dual --label "good morning" --plot

# TWO hands, resampled to a fixed rate / length
./v2g gen --input videos/word.mp4 --dual --fps 30 --label hello
./v2g gen --input videos/word.mp4 --dual --frames 120 --label hello

# webcam (record 6 s, both hands)
./v2g gen --input cam --seconds 6 --dual --label test --plot

# batch a folder (label = filename stem) -> output/dual_hand by default
./v2g gen --input-dir videos --dual

# manifest: video,label[,person_id[,gesture_id[,sample_id]]]
./v2g gen --manifest clips.csv --dual

# English alphabet CSV (A-I and K-Y; J/Z are dynamic) from external ASL photos
./v2g alphabet

# MediaPipe overlay demo: animated hand + 21 landmarks / finger joints (detected frames)
./v2g videos                 # -> output/single_hand/alphabet_videos/*.mp4 + alphabet_demo.mp4
./v2g videos --letters ABLY  # just a subset

# convert that A3 CSV to SignBridge format (to compare with the English SignBridge dataset)
./v2g signbridge --syn output/single_hand/english_alphabet_single_hand.csv
# -> output/single_hand/english_alphabet_signbridge.csv
# direct SignBridge-format comparison (same schema/units)
./v2g cmp-sb --syn output/single_hand/english_alphabet_signbridge.csv \
             --real ~/sign_language_glove_Data_sets/english/03_SignBridge-ASL-FlexIMU/SignBridge/static_signs.csv

# train on synthetic, test on real, report the domain gap
./v2g validate --train output/single_hand/english_alphabet_single_hand.csv \
               --test  ~/sign_language_glove_Data_sets/english/03_SignBridge-ASL-FlexIMU/SignBridge/static_signs.csv

# match a letter's real statistics, then compare (per hand)
./v2g gen --input videos/alef.mp4 --label alef --match-alpha 1.0
./v2g compare --syn output/single_hand/alef_P0.csv --label alef
./v2g compare --syn output/dual_hand/two_evens_dual.csv --side R   # validate one hand
```

Outputs are routed automatically: single-hand -> `output/single_hand/`,
dual-hand -> `output/dual_hand/`. Override with `--outdir` or `--out`.

See **[METHOD.md](METHOD.md)** for the conversion math (including how gravity is
handled) and **[CODE_EXPLAINED.md](CODE_EXPLAINED.md)** for the file-by-file code
and libraries used.

Record **one clip per sign/word/sentence**, keep both hands in frame, decent light.
Letters are ~1–2 s; words/sentences can be any length (use `--dual --native`).

## Key options (`./v2g gen --help`)

| Option | Meaning |
|---|---|
| `--dual` | both hands → 10 flex + 2 IMU (+4 touch, +presence) |
| `--native` | keep original frame count (best for sentences) |
| `--fps F` | resample the time axis to F fps |
| `--frames N` | fixed output length (single default 100; dual default native) |
| `--hand right\|left\|any` | which hand in single mode |
| `--match-alpha 0..1` | **default 0** = faithful pose; 1 = copy label's real mean/std (comparison only) |
| `--flex-invert` | flip flex direction if straight/bent looks reversed |
| `--gyro-gain` | extra user gain; multiplies the ONE fixed calibration gain |
| `--linear-gain G` | gain for wrist-motion acceleration (default from calibration, 0.15) |
| `--no-linear-accel` | disable motion acceleration (gravity only) |
| `--overlay` | mp4 with landmarks drawn |
| `--plot` | per-channel signal PNG |
| `--seed` | RNG seed for the gyro noise floor |

## The math

**Flex** (per finger): `angle = arccos((v1·v2)/(|v1||v2|))` with `v1=PIP-MCP`,
`v2=TIP-PIP` (0 = straight); `flex_norm = angle/170°`. Default mapping to the real
per-finger range is linear; if calibration contains `flex_curves` (fitted from your
own glove samples) a polynomial is used instead.

**Orientation**: build an orthonormal hand frame (wrist→index, wrist→pinky, palm
normal) → R. Uses MediaPipe **world landmarks** when available (less perspective
noise) and is **low-pass filtered (Savitzky–Golay)** before differentiation.

**Gyro**: body-frame `ΔR = R_prevᵀR_cur`, `ω = rotvec(ΔR)/Δt` (deg/s), multiplied by
**one fixed gain for all clips** (`gyro_gain_fixed`, default 0.3) so fast and slow
signs stay different. Static clips get a small noise floor; moving clips are **not**
re-scaled per clip.

**Accel**: `Rᵀ·[0,0,−g]` (gravity) **plus** small wrist-motion acceleration
(`linear_accel_gain`, from a smoothed wrist trajectory second derivative). One
**fixed mounting rotation** from calibration is applied to every clip (no per-clip
mean fitting).

**Contacts**: `1` if `|thumb_tip − finger_tip| / palm_size < 0.45`.

**Per-label matching** (`--match-alpha`, default 0): blends each channel toward
`real_mean + (real_std/syn_std)(x − syn_mean)`. Keep it at **0 to generate new data**;
use 1 only to see how close you can mimic the real set (it copies statistics, not pose).

**Validation** (`./v2g validate`): trains a nearest-centroid classifier on synthetic
data, tests on synthetic holdout and on a real dataset, and prints the accuracy gap.

## Layout

```
video2glove/
├── v2g                     # launcher (uses .venv312)
├── build_calibration.py    # real A3 CSV -> calibration/a3_stats.json
├── make_alphabet_dataset.py# external ASL photos -> English A-I,K-Y CSV
├── make_alphabet_videos.py # letter photos -> MediaPipe overlay clips + demo reel
├── compare.py              # synthetic vs real stats (+ per-hand for dual)
├── validate.py             # train-on-synthetic / test-on-real accuracy gap
├── build_signbridge_calibration.py  # real SignBridge stats
├── to_signbridge.py        # A3 CSV -> SignBridge format/units
├── src/{core,extract,sensors,export,video2glove}.py
├── tests/test_pipeline.py  # single + dual self-test
├── calibration/a3_stats.json
├── METHOD.md               # conversion math + gravity handling
├── CODE_EXPLAINED.md       # file-by-file code + libraries
├── videos/                 # input clips (+ alphabet_src/ cached letter photos)
└── output/
    ├── single_hand/        # A3 27-column CSVs (incl. english_alphabet_single_hand.csv)
    │   ├── alphabet_videos/# one MediaPipe-overlay mp4 per letter
    │   └── alphabet_demo.mp4  # labeled reel: hand + finger landmarks over A-I,K-Y
    └── dual_hand/          # 33-column CSVs
```

## Honest limitations

- Video→glove is an **approximation**: MediaPipe depth (`z`) is noisy, flex-resistance
  is non-linear, occlusion/two-hand overlap hurts.
- **Camera tilt** is still assumed upright: gravity is taken along the world −z axis.
  Record on a **fixed, level tripod** in a standard position; a phone-IMU tilt estimate
  is future work.
- **Landmark noise**: world landmarks + quaternion low-pass filtering reduce it, but
  differentiating still amplifies jitter; wrist motion accel is clipped and added with a
  small gain.
- **Raw accelerometer range**: projecting gravity can push an axis outside the A3
  min/max at some hand orientations (e.g. `Accel_x` can go negative). `*_norm` clips to
  `[0,1]`; raw columns are left physically faithful rather than clamped.
- **Flex mapping** is linear unless you fit `flex_curves` from samples recorded with your
  own glove (`build_calibration.py --flex-samples samples.csv`).
- MediaPipe handedness is occasionally wrong or duplicated (e.g. both "Left"); the code
  falls back to filling missing sides, but verify R/L labels if they matter.
- No public **10-flex + 2-IMU** dataset exists; dual channels are calibrated by
  symmetry to the 5-flex reference. Validate on a real two-glove recording when available.
- **Fixed** gyro gain and accel rotation intentionally do not copy each clip's real
  statistics, so generated data stays honest for new signs; expect a domain gap on real
  sensor units (see `./v2g validate`).
- `--match-alpha 1.0` copies *statistics*, not pose; keep it at 0 to generate new data.
- Synthetic data is ideal for **pretraining/augmentation**; mix in a small real set.

## Reference (the data you calibrate to)

`~/sign_language_glove_Data_sets/arabic/03_ArSL-Glove-GraduationProject-GP-Codes/normalized_dataset.csv`
— 29 letters × 10 people × 100 readings, 5 flex + accel + gyro + 2 touch.
