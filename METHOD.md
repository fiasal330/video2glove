# METHOD — How a video/image sequence becomes a glove dataset

This explains how a plain camera sequence (or a single photo) becomes rows of
accelerometer / gyroscope / flex sensor readings that behave like a real data
glove, and in particular **how gravity is handled** and **which approximations
are fixed globally vs per clip**.

```
image/video frame
      │  MediaPipe Hands (image + world landmarks)
      ▼
21 3-D landmarks per hand
      │  geometry (core.py)
      ▼
orientation quaternion + wrist trajectory + 5 curls + 2 touch   (per frame)
      │  smoothing + sensor synthesis (sensors.py) + calibration
      ▼
Accel(x,y,z) Gyro(x,y,z) F0..F4 Touch   (per frame)
      │  assembly (export.py)
      ▼
CSV rows in A3 (single) or 10-flex/2-IMU (dual) schema
```

---

## 1. Landmarks → hand orientation

MediaPipe returns 21 points. Orientation and finger geometry use **world
landmarks** when present (metric, less perspective/depth noise), falling back to
image landmarks. We build a right-handed hand frame (`core.hand_frame`):

```
x̂ = normalize(INDEX_MCP − WRIST)
ŷ = normalize(PINKY_MCP − WRIST)
ẑ = normalize(x̂ × ŷ)        # palm normal
ŷ = normalize(ẑ × x̂)
ẑ = normalize(x̂ × ŷ)
R = [x̂ ŷ ẑ]                  # body axes in camera/world space
```

For `side == 'Left'`, the palm normal `ẑ` is mirrored so equivalent left/right
poses give consistent gravity projections (`core.hand_frame(points, side)`).

`R` → quaternion `(w,x,y,z)`. Before use, quaternions are **low-pass filtered**
with a Savitzky–Golay filter and sign-continuity fixed (`core.smooth_quats`),
which reduces landmark jitter that would otherwise explode when differentiated
for the gyro.

## 2. Landmarks → flex and touch

**Flex.** Multi-joint curl: average the bend angles over 2–3 adjacent joint
chains per finger (`core.FINGER_CHAINS`, `core.finger_curl_deg`):

- F1–F4: `MCP→PIP→TIP` and `PIP→DIP→TIP`
- F0 (thumb): `CMC→MCP→IP`, `MCP→IP→TIP`, and `CMC→MCP→TIP` proxy

`0°` straight → `170°` fully curled:

```
curl_norm = clip(mean_angle / 170, 0, 1)
```

Default mapping to the real glove scale is linear per finger (`core.map_flex`):

| finger | real range (A3) |
|-------:|----------------:|
| F0 (thumb)  | 326 – 670 |
| F1 (index)  | 559 – 853 |
| F2 (middle) | 536 – 856 |
| F3 (ring)   | 503 – 835 |
| F4 (pinky)  | 500 – 833 |

**Non-linear option.** Real flex sensors bend non-linearly. If the calibration
file contains `flex_curves` (polynomial coefficients per finger), `map_flex`
uses them instead of the straight line. You can fit them from your own glove
samples: `build_calibration.py --flex-samples samples.csv` where the CSV has a
`curl_norm` column and `F0..F4` columns.

**Touch.** `Index_Touch` / `Middle_Touch` = 1 when the thumb tip is within
`0.45 × palm_width` of that fingertip.

## 3. Orientation → accelerometer, and **gravity**

A real accelerometer at rest reads gravity as a **≈ 9.81 m/s² vector whose
direction in the sensor axes depends on hand orientation**. We project gravity
from the world into the hand frame (`core.gravity_accel`):

```
g_world   = [0, 0, −9.81]        # downward
accel_body = Rᵀ · g_world        # gravity in hand axes, |a| stays 9.81
```

### Mounting rotation

`calibration/a3_stats.json` sets `accel_align_quat: null` by default, so
`core.align_accel_fixed` applies the identity rotation. A previous quaternion
estimated from the dataset mean accelerometer vector was removed because it mixed
all letters and was not a valid mounting calibration.

If you record a paired static flat-hand pose with the real glove, measure the
rotation once and pass `--accel-align-quat W X Y Z` to `build_calibration.py` or
set it directly in `calibration/a3_stats.json`.

## 4. Motion acceleration (gravity **+** movement)

Static hands are the main case, but dynamic words also contain linear motion.
We estimate it from the **wrist trajectory** (image wrist normalized by palm
size → meters, `PALM_METERS=0.09`), smooth it (`core.smooth_series`), and take
the second derivative (`core.linear_accel_world`):

```
a_world = d²(wrist)/dt²        # clipped to ±15 m/s², NaNs zeroed
a_body  = Rᵀ · a_world
accel   = Rᵀ·g_world  +  linear_accel_gain · a_body
```

`linear_accel_gain` (default **0.15**) keeps this noisy estimate small. Disable
with `--no-linear-accel`, or tune with `--linear-gain G`.

## 5. Orientation → gyroscope (no gravity here)

A gyroscope measures **angular velocity** (deg/s). Gravity never enters this
sensor — a resting gyro reads ≈ 0 (bias/noise), never 9.81. We compute body-frame
angular velocity between consecutive (smoothed) orientations:

```
ΔR     = R_prevᵀ · R_cur
rotvec = ΔR.as_rotvec()
gyro   = degrees(rotvec) / dt        # deg/s
```

Then a **single fixed gain for all clips** is applied:

```
gyro *= user_gyro_gain * gyro_gain_fixed     # gyro_gain_fixed default 0.3
```

This is the key change from the old behaviour: we **do not** rescale each clip to
the real gyro std, which would make fast and slow signs look identical. For a
static clip (true ω = 0) we add a small **noise floor** from the real per-axis
std so a held pose still looks like a live sensor; moving clips keep their true
shape and magnitude.

## 6. Normalised columns

The A3 format ships extra `*_norm` columns. We reproduce them exactly with
per-channel min-max using the **real** min/max (`core.minmax_norm`):

```
F0_norm = clip((F0 − min)/(max − min), 0, 1)
norm_ax = clip((Accel_x − min)/(max − min), 0, 1)
...
```

`norm` means normalized 0–1, **not** vector magnitude. Gyro has no norm columns
in this A3 format.

## 7. Time, resampling and output

* **Single hand (default):** 100 frames → 27 A3 columns.
* **Dual hand (`--dual`):** 10 flex + 2×accel + 2×gyro + 4 touch + presence →
  33 columns; native length by default (`--native`) or `--fps F` / `--frames N`.
  Each hand uses the same 5-flex reference (identical gloves per hand); an absent
  hand gets zeroed channels and `present = 0`.
* Outputs go to `output/single_hand/` or `output/dual_hand/`.

## 8. Camera tilt (still an assumption)

Gravity is taken along world `−z`. Keep the camera **level on a tripod** in a
standard position for every recording. Estimating tilt from a phone's own IMU is
possible future work; without it, a tilted camera tilts the gravity vector.

## 9. `--match-alpha` (comparison only)

`--match-alpha 1` blends each channel toward the real label's mean/std
(`real_mean + (real_std/syn_std)(x − syn_mean)`). That **copies the real
statistics**, so it is for checking "how close can I get", not for creating new
data. For generation keep the default **0**.

## 10. Validation (real data only)

`./v2g validate --all --runs 10` evaluates shrinkage LDA / kNN / nearest-centroid
on real glove datasets (E1 ASL, SignBridge, A3 ArSL) with all scalers fit on the
train split only and group splits by real subject/session/person. Synthetic
holdout accuracy is not reported; results go to `output/REAL_VALIDATION.md`.

---

### Worked example (letter "A", static)

1. Photo → world landmarks → smoothed orientation `R`.
2. Fingers curled → `F1..F4` high on their ranges; thumb partly bent.
3. `accel_body = Rᵀ·[0,0,−9.81]` (magnitude 9.81, direction = palm orientation);
   one fixed rotation applied. No motion term (static wrist).
4. Gyro true ω = 0 → small noise floor (not 9.81), scaled by the fixed gain.
5. Replicated 100 frames, `*_norm` added → one 27-column A3 CSV.
