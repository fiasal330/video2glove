# Alphabet Demo Videos

`make_alphabet_videos.py` turns external **ASL letter photographs** into short
**MediaPipe-annotated demo videos**. Each video shows a hand gently moving while
the **21 MediaPipe landmarks, the hand skeleton and the finger joints** are drawn
on detected frames.

These videos are **demos, not new sensor data**. The script animates a still photo
and overlays landmarks so you can *see* what the video → glove pipeline is keying
on. The sensor CSV for the alphabet is produced separately by
`make_alphabet_dataset.py` (`./v2g alphabet`).

## Outputs

| Artifact | Path |
|---|---|
| One clip per letter | `output/single_hand/alphabet_videos/<L>.mp4` (`A`–`I`, `K`–`Y`; `J`/`Z` are dynamic) |
| Labeled reel | `output/single_hand/alphabet_demo.mp4` |

The reel starts with a **2-second title card**, then plays each letter clip in
turn with a **letter badge** and caption.

## Pipeline

```
videos/alphabet_src/<L>.jpg
        │  letterbox to 640x480 (0.12 margin, grey background)
        ▼
  synthetic gentle sway  (rotation + zoom + translation)
        │  wrist position & palm orientation change per frame
        ▼
  temporary mp4  (frames × 640x480 @ fps)
        │  ./v2g gen --overlay  →  src.video2glove._process_single
        ▼
  MediaPipe Hands (static_image_mode=False, 21 landmarks)
        │  skeleton drawn per detected frame; handedness letter near wrist
        ▼
  output/single_hand/alphabet_videos/<L>.mp4
        │  concat title card + all clips
        ▼
  output/single_hand/alphabet_demo.mp4  (badge + caption per letter)
```

1. **Source image** — `videos/alphabet_src/<L>.jpg`.
2. **Letterbox** (`_letterbox`) — the photo is scaled to fit a 640×480 canvas with a
   12% margin and centred on a light‑grey (`245,245,245`) background.
3. **Synthetic sway** (`_make_clip`) — a slow animation is applied to the still:
   - rotation: `3.0° · sin(2πt)`
   - zoom: `1 + 0.02 · sin(2πt + π/2)`
   - translation: `dx = 7·sin(πt)`, `dy = 2.8·cos(2πt)` px

   Because the whole canvas is warped around its centre, the **wrist position and
   palm orientation change frame to frame**. This is deliberate: it exercises the
   gyroscope (from orientation deltas) and accelerometer (from wrist motion) when
   the same clip is fed through the sensor pipeline.
4. **Temporary mp4** — the swaying frames are written with the `mp4v` codec.
5. **Single‑hand pipeline with `--overlay`** (`_run_overlay`) — runs
   `python -m src.video2glove --input <clip> --label <L> --hand any --frames <N>
   --fps <F> --out <tmp>.csv --overlay --calib calibration/a3_stats.json
   --min-detection-confidence 0.4 --seed 0`. This uses MediaPipe Hands
   (`static_image_mode=False`, up to 2 hands, 21 landmarks) and draws the skeleton
   on detected frames. The pipeline also writes a temp CSV, but the script discards it
   and keeps only the overlay mp4 (`<tmp>.overlay.mp4`).
6. **Copy** — the overlay mp4 is copied to `output/single_hand/alphabet_videos/<L>.mp4`.
7. **Stitch** (`_stitch`) — a title card (`_title_card`) followed by every clip,
   each frame decorated with a letter badge (`_badge`), is concatenated into
   `output/single_hand/alphabet_demo.mp4`.

## Commands

```bash
# All 24 letters -> per-letter clips + reel
./v2g videos

# Only a subset (must be valid letters, upper or lower case)
./v2g videos --letters ABLY

# Direct invocation (must use the venv python, see Environment below)
.venv312/bin/python make_alphabet_videos.py --help
```

| Flag | Default | Meaning |
|---|---|---|
| `--letters` | all 24 | subset of letters to render (invalid letters ignored) |
| `--frames` | `48` | frames per letter clip |
| `--fps` | `30.0` | frames per second for clips and reel |
| `--src` | `videos/alphabet_src` | folder of `<L>.jpg` source photos |
| `--outdir` | `output/single_hand/alphabet_videos` | per-letter clip destination |
| `--reel` | `output/single_hand/alphabet_demo.mp4` | stitched reel destination |
| `--skip-existing` | off | keep clips already present in `--outdir` |
| `--no-reel` | off | render clips only, skip the reel |

`--calib` (default `calibration/a3_stats.json`) is also accepted and must exist.

| Command | Result |
|---|---|
| `./v2g videos` | 24 clips + `alphabet_demo.mp4` (1212 frames) |
| `./v2g videos --letters ABLY` | `A/B/L/Y.mp4` + a 4-letter reel |
| `./v2g videos --no-reel` | 24 clips only |
| `./v2g videos --skip-existing` | only renders missing clips, then the reel |

## How the overlay is drawn

Overlay drawing lives in `src/extract.py` (`extract_hands`). When `overlay_path`
is set:

- **Skeleton** — `draw_landmarks(frame, lms, HAND_CONNECTIONS,
  get_default_hand_landmarks_style(), get_default_hand_connections_style())` from
  `mp.solutions.drawing_utils` / `mp.solutions.drawing_styles`. This draws the 21
  landmark points (the finger joints) and the connecting bone lines.
- **Handedness letter** — for each detected hand a single green (`0,255,0`)
  letter is drawn near the wrist (landmark 0): `R` or `L`, i.e. the first character
  of the detected side (`"Right"`/`"Left"`), from the MediaPipe handedness label.
- **No-detection frames** — the writer writes a frame for *every* input frame
  regardless of detection. If MediaPipe finds no hand, the skeleton/letter are
  simply absent and the plain swaying photo is written.

## Verified facts

- **24 clips**, one per letter: A–Z **excluding J and Z** (i.e. A–I and K–Y).
- Each clip is **48 frames**, **640×480**, **30 fps**, `mp4v`.
- The reel is **1212 frames** = 60-frame title card (2 s @ 30 fps) + 24 × 48.

## Environment

Use the project venv **`.venv312` (Python 3.12)** — always via `./v2g`. The system
**Python 3.14** MediaPipe build (`mediapipe==1.3.0` LiteRT) is **unusable** on this
machine (it gets `SIGKILL`ed). `.venv312` runs classic `mediapipe==0.10.21`.
`./v2g` sets `PYTHONPATH` and `sys.executable` so the internal
`python -m src.video2glove` subprocess also uses `.venv312`.

## Reproduce from scratch

```bash
cd ~/video2glove

# 1. Ensure calibration exists (builds from the real A3 dataset)
./v2g calibrate

# 2. Confirm source photos are present (one <L>.jpg per letter)
ls videos/alphabet_src/

# 3. Render all clips + reel
./v2g videos

# 4. Check the artifacts
ls output/single_hand/alphabet_videos/   # 24 <L>.mp4 files
ls -l output/single_hand/alphabet_demo.mp4
```

The **source photos are external** — they come from the HuggingFace dataset
`Marxulia/asl_sign_languages_alphabets_v03` (the same photos used by
`make_alphabet_dataset.py`), **not** from this project's glove datasets. This
script never reads or writes glove data.

## See also

- [METHOD.md](METHOD.md) — the sensor conversion math (flex, gyro, gravity).
- [CODE_EXPLAINED.md](CODE_EXPLAINED.md) — file-by-file code and library walkthrough.
- [README.md](README.md) — project overview and `./v2g` usage.
