# Code review: `make_alphabet_videos.py` + `v2g videos` integration

Reviewer: senior code review (read-only). No source files were modified.

## Scope reviewed

- **New:** `make_alphabet_videos.py` (primary focus).
- **Integration:** `v2g` (`videos` subcommand + help range), `README.md` (video section + layout).
- **Context:** `make_alphabet_dataset.py`, `src/video2glove.py`, `src/extract.py`, `src/export.py`.
- **Artifacts:** `output/single_hand/alphabet_videos/` (24 clips) and `output/single_hand/alphabet_demo.mp4`.

## Verification performed (read-only)

- `./v2g test` → **exit 0**, both checks pass:
  - `PASS: single-hand pipeline OK` (rows=100, cols=27)
  - `PASS: dual-hand pipeline OK` (rows=50, cols=33, flex=10, imu=2, touch=4, resampled=30)
- OpenCV inspection (`/home/fisal/video2glove/.venv312/bin/python`):
  - 24 per-letter clips present, exactly `A–I, K–Y` (no `J`, `Z`).
  - Each clip: **48 frames, 30.0000 fps, 640x480** (matches `--frames 48 --fps 30`).
  - `alphabet_demo.mp4`: **1212 frames @ 30 fps**, 640x480. 1212 = 60-frame title card + 24 × 48, so the reel frame math is correct.
  - Reel frame 0–59 is the dark title card, frame 60+ is the letter content.
  - Landmark-color (pure green) pixels are present on all frames of all 24 clips except **1 frame of `T.mp4`** (a benign MediaPipe tracking dropout, see Minor "per frame" doc claim).
- Confirmed the no-detection path on a synthetic blank clip: pipeline emits `error: no hand detected...`, exits `1`, **but still writes `blank_out.overlay.mp4`** (see Major).
- Confirmed `sys.executable` is `.venv312/bin/python` when launched via `./v2g`, `cwd=ROOT`, and `-m src.video2glove` resolves (PYTHONPATH exported by `v2g`; cwd also covers `-m`). `--fps` **is** a valid single-hand CLI flag (`src/video2glove.py:186`).

## Verdict

**Approve with nits.** The shipped artifacts are correct (frame counts, fps, resolution, 24 letters, reel length all verified). No blocker. There is one **Major latent** error-handling bug (silent acceptance of a failed/no-detection subprocess) that should be fixed before regenerating from any new/changed source images; it did not affect the current 24 clips, which all contain landmarks.

---

## Blocker

None.

---

## Major

### M1. Subprocess return code is ignored, so a failed / no-detection render is reported as success
`make_alphabet_videos.py:95-99` (`_run_overlay`)

```python
proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
overlay = out_csv.with_suffix(".overlay.mp4")
if not overlay.exists():
    ...
raise RuntimeError(...)
return overlay
```

Why it matters: the single-hand pipeline writes the overlay mp4 **before** it validates detection (`src/extract.py:208-217` writes frames even when no hand is found; `src/video2glove.py:78-79` then raises `RuntimeError` and returns exit code 1 without writing the CSV). `_run_overlay` only checks that the overlay file exists, not `proc.returncode`, so a clip with **no landmarks** (or any other pipeline failure that still leaves an overlay) is copied to `--outdir`, added to `done`, and stitched into the reel — while printing no error. I reproduced this: a blank clip exits `1` yet leaves a valid `*.overlay.mp4`.

This defeats the README/docstring promise of "21 landmarks … drawn on every frame" and can silently ship (and include in the reel) a landmark-less video. It is latent only because all 24 current source photos detect successfully.

Suggested fix:
```python
if proc.returncode != 0 or not overlay.exists():
    sys.stderr.write(proc.stdout + proc.stderr)
    raise RuntimeError(f"overlay failed for {letter} (rc={proc.returncode})")
```
Optionally also parse the pipeline's `hand_detected=N` line and require `N > 0`.

---

## Minor

### m1. `_badge()` is dead code — per-letter clips / reel are never letter-labeled
`make_alphabet_videos.py:103-117` (defined), never called in `main` (156-228) or `_stitch` (136-153)

Why it matters: `_badge` draws a "translucent letter badge + caption", but nothing invokes it. Verified: the top-left badge area of A/R/Y frames is plain light background (mean ≈ 235, zero badge-green pixels). The reel is labeled only by the opening title card, not per letter, which contradicts the module docstring ("one annotated clip per letter … labeled reel") and the README wording (`README.md:196` "labeled reel"). Not a crash and the hand shape still identifies the letter, but the implemented labeling feature is not wired up.

Suggested fix: either call `_badge(frame, letter, idx, total)` for every frame in `_stitch` (pass the letter + index alongside each part), or delete `_badge` and soften the "labeled"/"annotated" wording.

### m2. Title-card line 2 is clipped at the right edge
`make_alphabet_videos.py:126-127`

```python
cv2.putText(frame, "Video -> MediaPipe Hands -> glove sensors",
            (40, 245), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (235, 235, 235), 2, cv2.LINE_AA)
```

Why it matters: verified on reel frame 0 — this line's glyphs reach `x=639` (the last column) and are cut off at `W=640` (other lines end at x=545/561/586). Cosmetic, but visible in the shipped reel.

Suggested fix: reduce the scale (e.g. `0.7`) or the left inset (e.g. `x=24`), or shorten the string.

### m3. `_stitch()` silently drops unreadable parts and does not check the writer
`make_alphabet_videos.py:136-153`

`cap.read()` failure just `break`s (140-143) with no warning, `VideoWriter` is created without `isOpened()` check (146-149), and `cap`/`writer` are not released in a `finally`. If a target clip is corrupt/zero-byte (e.g. reused via `--skip-existing`), the reel silently omits it while the final message still reports `len(done)` letters.

Suggested fix: `if not cap.isOpened(): raise RuntimeError(part)`, warn/raise when a part yields 0 frames, check `writer.isOpened()`, and wrap the loop in `try/finally` for `cap.release()` / `writer.release()`. Also consider counting written frames and comparing to the expected total.

### m4. Writer lifecycle is not exception-safe; `_make_clip` failures abort the whole run
`make_alphabet_videos.py:59-75`, `120-133`, `203-208`

`_make_clip` and `_title_card` release the writer only on the happy path (`75`, `133`); an exception during `writer.write`/`warpAffine` leaks the writer. More importantly, only `_run_overlay` is wrapped in the per-letter `try/except` (204-208); `_make_clip(...)` at line 203 is outside it, so an invalid `--fps`/`--frames` or an unwritable temp file raises an uncaught traceback and aborts all remaining letters (inconsistent with the per-letter error handling used for overlays).

Suggested fix: use `try/finally` around writer creation/release in both helpers, and move `_make_clip` into the per-letter `try` (or validate `frames >= 1` and `1 <= fps <= 240` up front, see n4).

### m5. `--skip-existing` trusts existing clips blindly
`make_alphabet_videos.py:193-196`

Any pre-existing `out_dir/<L>.mp4` is appended to `done` and stitched into the reel without opening/validating it. A stale, truncated, or wrong-resolution file is silently reused and may then be silently dropped by `_stitch` (m3), yielding a reel that is missing that letter with no warning.

Suggested fix: open the existing target with `cv2.VideoCapture`, require it to be readable and 640x480 with the expected frame count (and optionally `mtime >= src.mtime`); otherwise re-render. At minimum print a warning when validation fails.

### m6. "landmarks … drawn on every frame" is not guaranteed
`make_alphabet_videos.py:8-9`, `README.md:96`

Overlay landmark drawing is per-frame and conditional on detection (`src/extract.py:195-206`); it interpolates features for the CSV but cannot draw a hand it did not detect. Spot check found `T.mp4` has 1 of 48 frames with no landmark pixels. The claim is essentially true but too absolute; MediaPipe tracking can drop isolated frames during the sway.

Suggested fix: soften to "landmarks drawn on detected frames" (or note it in limitations). Not a code defect.

---

## Nit

### n1. "A-Y (no J, Z)" is redundant / slightly wrong
`make_alphabet_videos.py:1,37,124`; `README.md:93,181-182`; `v2g:8`

`A-Y` already excludes `Z`; the intended set is `A–Y excluding J` (24 letters). "A-Y (no J, Z)" reads as `A–Z` minus `J,Z`. Prefer "A–I, K–Y (24 static letters; J and Z are dynamic)".

### n2. Docstring says fingers "actually move"; flex is static
`make_alphabet_videos.py:7-8`

The animation rotates/zooms/translates the *whole* still; finger curl (flex) is unchanged. Gyro/accel are exercised by whole-hand motion, but fingers do not articulate. Reword to "so the hand sways and the gyro/accelerometer are exercised".

### n3. Subset runs still show the full-alphabet title card
`make_alphabet_videos.py:120-131`, `216-223`

A `--letters ABLY` run still renders the title "ASL Alphabet A-Y (no J, Z)" over a 4-letter reel (and, with `_badge` unused, there is no per-letter index/label to compensate). Minor UX/accuracy issue; consider deriving the title from `len(letters)` or list the subset.

### n4. `--fps` / `--frames` are not validated; extreme `--fps` diverges from the pipeline's clamp
`make_alphabet_videos.py:161-162`; `src/extract.py:88-89`; `src/video2glove.py:52-53`

`extract._iter_frames` clamps source fps to `(1, 240]` (else 30), but `_target_frames` resamples using the raw `--fps`. For `--fps > 240` the CSV row count and the overlay frame count diverge. Harmless for the emitted mp4 (only the overlay is used) but surprising. Also `--fps 0` / `--frames 0` produce an unopenable `VideoWriter` and an uncaught traceback (m4). Validate `frames >= 1` and `1 <= fps <= 240`.

### n5. `--letters` silently drops unknown letters and does not de-duplicate
`make_alphabet_videos.py:171`

`[c for c in args.letters if c.upper() in TARGET]` silently ignores unknown chars (e.g. `J`, `Z`, digits) and keeps duplicates (`--letters AA` renders/overwrites A twice and includes it twice in the reel). Consider warning on dropped characters and de-duplicating while preserving order.

### n6. Hard-coded help line range in `v2g`
`v2g:43,46` (`sed -n '2,14p'`)

The help/usage text is pinned to physical lines 2–14. Adding another command before line 14 silently drops it from help. Prefer printing the leading comment block until the first non-comment line (e.g. `awk '/^#!/{next} /^#/{sub(/^# ?/,""); print; next} {exit}'`).

---

## Positives / things that are correct

- Letterbox math is correct: aspect-preserving scale with margin, centered on a `BG`-filled 640x480 canvas (`make_alphabet_videos.py:42-52`).
- Rotation/zoom (about the canvas centre) + post-translation is composed correctly with `warpAffine`, and the border is filled with the same `BG` (`62-73`).
- Subprocess uses the right interpreter and context: `sys.executable` = `.venv312/bin/python` via `v2g`, `cwd=str(ROOT)`, PYTHONPATH exported by `v2g` (`v2g:17-18`, `make_alphabet_videos.py:83,95`); `--fps` is a valid single-hand flag.
- Temp dir is created with `mkdtemp` and always removed in `finally` (`185`, `224-225`).
- Frame accounting is consistent: 48 frames/letter at 30 fps → 48-frame overlays; reel = 60 title + 24×48 = 1212 frames (all verified).
- Source photos are the same `videos/alphabet_src/<L>.jpg` used by `make_alphabet_dataset.py` (`make_alphabet_dataset.py:99,114`), as the docstring states.
- Output naming (`<L>.mp4`, `alphabet_demo.mp4`) and README layout (`README.md:181-182,194-196`) match reality.

---

## Resolution (applied after this review)

- **M1 fixed**: `_run_overlay` now raises when `proc.returncode != 0` (not just when the
  overlay is missing), so a no-detection/failed render is never silently accepted.
- **m1 fixed**: `_stitch` now applies `_badge(letter, idx, total)` per letter; the reel
  has badges on all 24×48 letter frames (verified 1152/1152).
- **m2 fixed**: title line shortened/re-scaled; no right-edge clipping.
- **m3 fixed**: `_stitch` checks `cap.isOpened()`, `writer.isOpened()`, and releases in
  `finally`.
- **m4 fixed**: writer release is `try/finally` in `_make_clip`/`_title_card`; `_make_clip`
  moved inside the per-letter `try`.
- **m5 fixed**: `--skip-existing` validates an existing clip (opens, 640×480, expected
  frame count) and re-renders if invalid (`_clip_ok`).
- **m6/n1/n2/n3 fixed**: wording softened to "on detected frames" / "A-I, K-Y"; title card
  adapts to subsets.
- **n4 fixed**: `--frames >= 1` and `--fps in [1, 240]` validated up front.
- **n5 fixed**: unknown letters are reported, duplicates de-duplicated (order kept).
- **n6 fixed**: `v2g` help prints the leading comment block via `awk` instead of a fixed
  `sed` line range.

