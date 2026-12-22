# video2glove

Turn plain hand **photos or videos** into glove-style sensor CSVs (5 flex + IMU + touch), so you can pretrain/augment sign-language models without wearing the glove.

Two output modes:

| Mode | Flag | Sensors | Use |
|---|---|---|---|
| Single hand | *(default)* | 5 flex + 1 IMU + 2 touch, **27-column A3 format** | letters / one-hand signs |
| Dual hand | `--dual` | **10 flex + 2 IMU** + 4 touch + presence, **33 columns** | words / sentences |

```
video/photo -> MediaPipe Hands (21 landmarks, up to 2 hands) -> multi-joint curl + hand frame -> sensor CSV -> compare vs real
```

Generated data is **synthetic sensor data**, not glove recordings. Keep real glove data in the training mix.

## Real-data validation (10 grouped runs)

`validate.py` evaluates **real glove datasets only**. Scalers are fit on the training split only; splits are grouped by real `subject` / `session_id` / `person_id` so no signer leaks across train and test. No synthetic holdout accuracy is reported.

| Real dataset | Split | Groups | Classes | Samples | Best classifier | Accuracy (mean ± std) | Min / Max | >=90% mean |
|---|---|---:|---:|---:|---|---:|---:|:---:|
| A3 ArSL (`normalized_dataset.csv`) | `person_id` | 10 | 29 | 290 | shrinkage LDA | **97.41% ± 1.93%** | 94.83% / 100.00% | yes |
| ASL-Sensor-DataGlove E1 (`ASL_E1_all.csv`) | `subject` | 25 | 40 | 1000 | shrinkage LDA | 86.08% ± 1.50% | 83.75% / 88.75% | no |
| SignBridge static (`static_signs.csv`) | `session_id` | 7 | 24 | 168 | shrinkage LDA | 65.00% ± 9.45% | 47.92% / 75.00% | no |
| SignBridge dynamic (`dynamic_signs.csv`) | `session_id` | 22 | 54 | 8345 | shrinkage LDA | 61.83% ± 9.49% | 43.68% / 75.83% | no |

**Only A3 ArSL crosses 90% mean** under a strict person-held-out split. E1 is ~86% across unseen subjects; SignBridge dynamic is structurally hard because 31 of 54 labels appear in only one session. See [output/REAL_VALIDATION.md](output/REAL_VALIDATION.md) and [output/validation_results.json](output/validation_results.json).

## Setup

Python 3.12 is required (`mediapipe==0.10.21` uses the classic `mp.solutions.hands` API; MediaPipe 1.3.0 on Python 3.14 crashes on Linux here).

```bash
python3.12 -m venv .venv312
.venv312/bin/pip install -r requirements.txt
./v2g test
```

`./v2g` prefers `.venv312`, then `.venv`, then system `python3`. No external `.task` model file is needed.

Real datasets are **not committed**. Put them under `~/sign_language_glove_Data_sets/` or point `V2G_DATASETS_ROOT` at your copy:

```bash
export V2G_DATASETS_ROOT=~/sign_language_glove_Data_sets
./v2g validate --all --runs 10
```

## Commands

```bash
./v2g test                                  # single + dual pipeline self-tests (10x)

./v2g validate --all --runs 10               # real grouped validation -> output/REAL_VALIDATION.md
./v2g validate --real <csv> --group-col person_id --runs 10

./v2g multi-person --per-letter 4            # A-Z, 4 distinct source photos/letter + augmentation
./v2g dynamic                                # dynamic J/Z from real videos
./v2g alphabet                               # legacy 24 static letters (A-I, K-Y)
./v2g videos --dynamic --letters JZ          # MediaPipe overlay clips for J/Z

./v2g gen --input videos/alef.mp4 --label alef --person 0 --plot
./v2g gen --input videos/sentence.mp4 --dual --label "good morning" --plot
./v2g gen --input cam --seconds 6 --dual --label test

./v2g calibrate                              # rebuild calibration/a3_stats.json from A3 CSV
./v2g compare --syn output/single_hand/x.csv --label alef
./v2g signbridge --syn output/single_hand/english_alphabet_single_hand.csv
./v2g cmp-sb --syn output/single_hand/english_alphabet_signbridge.csv \
             --real ~/sign_language_glove_Data_sets/english/03_SignBridge-ASL-FlexIMU/SignBridge/static_signs.csv
```

`multi-person` downloads multiple distinct rows per letter from HuggingFace `Marxulia/asl_sign_languages_alphabets_v03` (10,873 photos, A-Z), applies mild rotation/scale/shift/brightness augmentation, and writes `output/single_hand/multi_person_alphabet.csv`. The source has **no person IDs**, so this means multiple source photos, not verified distinct signers; J/Z there are static photo proxies.

`dynamic` uses the two included Spread the Sign clips in `videos/dynamic_letters/` (`letter_J_en.mp4`, `letter_Z_en.mp4`) to synthesize motion for J and Z into `output/single_hand/dynamic_letters_JZ.csv`.

## What changed from the old version

- **Real validation** replaced synthetic-holdout accuracy; scalers fit on real train splits only, grouped by signer/session.
- **Multi-joint flex**: `core.FINGER_CHAINS` averages 2–3 adjacent joint bends per finger instead of one PIP angle; thumb uses CMC/MCP/IP/TIP.
- **Handedness**: `core.hand_frame(points, side)` mirrors the left palm normal so left/right gravity projections are consistent; `extract.py` passes the detected side.
- **No guessed mounting rotation**: `calibration/a3_stats.json` sets `accel_align_quat: null` (identity) instead of a quaternion derived from mean acceleration across all letters. Supply `--accel-align-quat` only from a measured static paired pose.
- **Removed dead code** `scale_gyro_to_real`.
- **Repo hygiene**: `.gitignore` excludes venvs, caches, generated CSVs/MP4s/PNGs; committed `.pyc`, media, and unused 7.5 MB `hand_landmarker.task` removed from tracking; no hardcoded `/home/fisal` paths in source.

## Schema

Single-hand A3 (27 columns):

```
Gesture_id, person_id, Count_signals, TimeStamp, Gesture_label,
F0..F4, Accel_x/y/z, Gyro_x/y/z, Index_Touch, Middle_Touch, Output,
F0_norm..F4_norm, norm_ax, norm_ay, norm_az
```

Dual-hand (33 columns):

```
sample_id, person_id, frame, time_s, label,
R_F0..R_F4, L_F0..L_F4,
R_Accel_x/y/z, L_Accel_x/y/z,
R_Gyro_x/y/z,  L_Gyro_x/y/z,
R_Index_Touch, R_Middle_Touch, L_Index_Touch, L_Middle_Touch,
R_present, L_present
```

`X_present = 0` means that hand was not detected on that frame; mask those channels in training.

## Honest limitations

- Video/photo -> glove is an approximation. MediaPipe depth (`z`) is noisy, real flex sensors are non-linear, and occlusion hurts.
- No paired video+glove calibration exists yet, so flex mapping is linear and the accel mounting rotation is identity. A real paired static/paired-motion recording is needed to fit either.
- `multi-person` has multiple source photos per letter but no labelled signer identities; `dynamic` uses only two J/Z videos, and ~50% of their frames have no MediaPipe detection and are linearly interpolated.
- Camera tilt is assumed upright (gravity along world `-z`); record on a fixed, level tripod.
- SignBridge dynamic labels are highly imbalanced across sessions, so <90% there is a dataset property, not just a model issue.
- No public 10-flex + 2-IMU dataset exists; dual channels are calibrated by symmetry to the 5-flex A3 reference. Validate on a real two-glove recording when available.

## Layout

```
video2glove/
├── v2g                            # portable launcher
├── validate.py                    # real grouped validation
├── build_calibration.py           # real A3 CSV -> calibration/a3_stats.json
├── make_multi_person_alphabet.py  # A-Z multi-source photo generator
├── make_dynamic_letters.py        # dynamic J/Z video generator
├── make_alphabet_dataset.py       # legacy 24-letter photo generator
├── make_alphabet_videos.py        # MediaPipe overlay clips / demo reel
├── compare.py, to_signbridge.py, compare_signbridge.py
├── src/{core,extract,sensors,export,video2glove}.py
├── tests/test_pipeline.py
├── calibration/{a3_stats,signbridge_stats}.json
├── videos/dynamic_letters/        # two small J/Z source videos
├── output/REAL_VALIDATION.md, output/validation_results.json
├── METHOD.md, CODE_EXPLAINED.md, VIDEOS.md
└── requirements.txt
```
