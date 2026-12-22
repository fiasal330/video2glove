"""Generate MediaPipe overlay demo videos for the English ASL alphabet.

Target letters: A-I and K-Y (24 static letters; J and Z are dynamic, so skipped
unless --dynamic is passed, which uses videos/dynamic_letters/letter_[JZ]_en.mp4).

For every external letter photo in ``videos/alphabet_src/<L>.jpg`` we:

1. letterbox the still onto a fixed 640x480 canvas,
2. animate a gentle sway (rotation + zoom + translation) so the hand sways and
   the gyro/accelerometer are exercised,
3. run the normal single-hand pipeline with ``--overlay`` so the 21 MediaPipe
   landmarks, the hand skeleton and the finger joints are drawn on detected
   frames,
4. save one annotated clip per letter and stitch them into one labeled reel.

Nothing here touches the glove data.  The source photos are the same external
ASL-letter photos used by ``make_alphabet_dataset.py``.

Outputs (defaults):
    output/single_hand/alphabet_videos/<L>.mp4      per-letter overlay clip
    output/single_hand/alphabet_demo.mp4            labeled reel (all letters)

Usage:
    ./v2g videos                 # all 24 static letters
    ./v2g videos --letters ABLY  # a subset
    python make_alphabet_videos.py --dynamic --letters JZ  # dynamic J/Z overlay
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
TARGET = [c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if c not in ("J", "Z")]  # 24
DYNAMIC_TARGET = ("J", "Z")
DYNAMIC_DIR = ROOT / "videos/dynamic_letters"
W, H = 640, 480
BG = (245, 245, 245)


def _letterbox(img: np.ndarray, margin: float = 0.12) -> np.ndarray:
    ih, iw = img.shape[:2]
    max_w, max_h = int(W * (1 - 2 * margin)), int(H * (1 - 2 * margin))
    scale = min(max_w / iw, max_h / ih)
    nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    resized = cv2.resize(img, (nw, nh), interpolation=interp)
    canvas = np.full((H, W, 3), BG, np.uint8)
    x, y = (W - nw) // 2, (H - nh) // 2
    canvas[y:y + nh, x:x + nw] = resized
    return canvas


def _make_clip(img: np.ndarray, path: Path, frames: int, fps: float,
               amp_deg: float = 3.0, amp_zoom: float = 0.02, amp_px: float = 7.0) -> None:
    """Animate the still with a slow sway and write an mp4."""
    canvas = _letterbox(img)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    if not writer.isOpened():
        raise RuntimeError(f"could not open VideoWriter for {path}")
    cx, cy = W / 2.0, H / 2.0
    try:
        for i in range(frames):
            t = i / max(frames, 1)
            angle = amp_deg * np.sin(2 * np.pi * t)
            zoom = 1.0 + amp_zoom * np.sin(2 * np.pi * t + np.pi / 2)
            dx = amp_px * np.sin(np.pi * t)
            dy = amp_px * 0.4 * np.cos(2 * np.pi * t)
            m = cv2.getRotationMatrix2D((cx, cy), angle, zoom)
            m[0, 2] += dx
            m[1, 2] += dy
            frame = cv2.warpAffine(canvas, m, (W, H), borderMode=cv2.BORDER_CONSTANT,
                                   borderValue=BG)
            writer.write(frame)
    finally:
        writer.release()


def _run_overlay(letter: str, clip: Path, work: Path, calib: Path,
                 frames: int, fps: float) -> Path:
    """Run the single-hand pipeline with --overlay; return the overlay mp4."""
    out_csv = work / f"{letter}.csv"
    cmd = [
        sys.executable, "-m", "src.video2glove",
        "--input", str(clip),
        "--label", letter,
        "--hand", "any",
        "--frames", str(frames),
        "--fps", str(fps),
        "--out", str(out_csv),
        "--overlay",
        "--calib", str(calib),
        "--min-detection-confidence", "0.4",
        "--seed", "0",
    ]
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    overlay = out_csv.with_suffix(".overlay.mp4")
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout + proc.stderr)
        raise RuntimeError(f"pipeline failed for {letter} (rc={proc.returncode})")
    if not overlay.exists():
        sys.stderr.write(proc.stdout + proc.stderr)
        raise RuntimeError(f"overlay not produced for {letter}")
    return overlay


def _badge(frame: np.ndarray, letter: str, idx: int, total: int,
           caption: str = "ASL static letter") -> None:
    """Draw a translucent letter badge + caption on an overlay frame."""
    pad = 14
    box_w, box_h = 150, 64
    overlay = frame.copy()
    cv2.rectangle(overlay, (pad, pad), (pad + box_w, pad + box_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    cv2.putText(frame, letter, (pad + 18, pad + 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.9, (80, 255, 120), 4, cv2.LINE_AA)
    cv2.putText(frame, f"{idx}/{total}", (pad + 92, pad + 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, caption, (pad + 92, pad + 52),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(frame, "MediaPipe Hands - 21 landmarks/frame",
                (pad, H - pad), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 2, cv2.LINE_AA)


def _title_card(frames: int, fps: float, path: Path, letters: list[str] | None = None) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    if not writer.isOpened():
        raise RuntimeError(f"could not open VideoWriter for {path}")
    if letters and letters != TARGET:
        head = "ASL letters: " + " ".join(letters)
    else:
        head = "ASL Alphabet A-I, K-Y (24 static)"
    try:
        for _ in range(frames):
            frame = np.full((H, W, 3), 18, np.uint8)
            cv2.putText(frame, head, (40, 190),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (80, 255, 120), 3, cv2.LINE_AA)
            cv2.putText(frame, "Video > MediaPipe > glove sensors", (40, 245),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (235, 235, 235), 2, cv2.LINE_AA)
            cv2.putText(frame, "21 landmarks + finger joints on detected frames",
                        (40, 295), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180, 180, 180), 1,
                        cv2.LINE_AA)
            cv2.putText(frame, "synthetic flex / accelerometer / gyroscope data",
                        (40, 335), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 180), 1,
                        cv2.LINE_AA)
            writer.write(frame)
    finally:
        writer.release()


def _stitch(parts: list[Path], path: Path, fps: float, badges=None) -> None:
    """Concatenate clips; ``badges[i]`` is ``(letter, idx, total)`` or None."""
    badges = badges or [None] * len(parts)
    writer = None
    try:
        for part, badge in zip(parts, badges):
            cap = cv2.VideoCapture(str(part))
            if not cap.isOpened():
                print(f"    cannot read {part}, skip")
                cap.release()
                continue
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame.shape[1] != W or frame.shape[0] != H:
                    frame = cv2.resize(frame, (W, H))
                if badge is not None:
                    _badge(frame, *badge)
                if writer is None:
                    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                                             fps, (W, H))
                    if not writer.isOpened():
                        raise RuntimeError(f"could not open VideoWriter for {path}")
                writer.write(frame)
            cap.release()
    finally:
        if writer is not None:
            writer.release()
    if writer is None:
        raise RuntimeError("no frames stitched")


def _clip_ok(path: Path, frames: int) -> bool:
    """True if ``path`` opens and is WxH with the expected frame count."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return False
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return w == W and h == H and n == frames


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--letters", default=None,
                    help="subset of letters to render (default: all 24 static, or 26 with --dynamic)")
    ap.add_argument("--dynamic", action="store_true",
                    help="allow dynamic J/Z from videos/dynamic_letters/")
    ap.add_argument("--frames", type=int, default=48, help="frames per letter")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--src", default=str(ROOT / "videos/alphabet_src"))
    ap.add_argument("--outdir", default=str(ROOT / "output/single_hand/alphabet_videos"))
    ap.add_argument("--reel", default=str(ROOT / "output/single_hand/alphabet_demo.mp4"))
    ap.add_argument("--calib", default=str(ROOT / "calibration/a3_stats.json"))
    ap.add_argument("--no-reel", action="store_true")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args(argv)

    allowed = set(TARGET) | (set(DYNAMIC_TARGET) if args.dynamic else set())
    letters_arg = ("".join(TARGET) + "".join(DYNAMIC_TARGET) if args.dynamic
                   else "".join(TARGET)) if args.letters is None else args.letters
    letters: list[str] = []
    for c in letters_arg.upper():
        if c not in allowed:
            print(f"ignoring {c!r} (not a target letter)", file=sys.stderr)
        elif c not in letters:
            letters.append(c)
    if not letters:
        print("no valid letters requested", file=sys.stderr)
        return 2
    if args.frames < 1 or not (1 <= args.fps <= 240):
        print("--frames must be >= 1 and --fps in [1, 240]", file=sys.stderr)
        return 2

    src_dir = Path(args.src)
    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)
    calib = Path(args.calib)
    if not calib.exists():
        print(f"calibration not found: {calib}", file=sys.stderr)
        return 2

    done: list[Path] = []
    done_labels: list[str] = []
    work = Path(tempfile.mkdtemp(prefix="v2g_videos_"))
    try:
        for i, letter in enumerate(letters, 1):
            dynamic = args.dynamic and letter in DYNAMIC_TARGET
            src = DYNAMIC_DIR / f"letter_{letter}_en.mp4" if dynamic else src_dir / f"{letter}.jpg"
            target = out_dir / f"{letter}.mp4"
            if not src.exists():
                print(f"[{i}/{len(letters)}] {letter}: missing {src}, skip")
                continue
            if args.skip_existing and target.exists() and (dynamic or _clip_ok(target, args.frames)):
                print(f"[{i}/{len(letters)}] {letter}: exists")
                done.append(target)
                done_labels.append(letter)
                continue
            if dynamic:
                print(f"[{i}/{len(letters)}] {letter}: dynamic video + MediaPipe overlay")
                try:
                    overlay = _run_overlay(letter, src, work, calib, args.frames, args.fps)
                except Exception as exc:
                    print(f"    failed: {exc}")
                    continue
            else:
                if args.skip_existing:
                    print(f"[{i}/{len(letters)}] {letter}: existing clip invalid, re-rendering")
                print(f"[{i}/{len(letters)}] {letter}: animating + MediaPipe overlay")
                img = cv2.imread(str(src), cv2.IMREAD_COLOR)
                if img is None:
                    print(f"    cannot read {src}")
                    continue
                clip = work / f"{letter}_src.mp4"
                try:
                    _make_clip(img, clip, args.frames, args.fps)
                    overlay = _run_overlay(letter, clip, work, calib, args.frames, args.fps)
                except Exception as exc:
                    print(f"    failed: {exc}")
                    continue
            shutil.copyfile(overlay, target)
            done.append(target)
            done_labels.append(letter)

        if not done:
            print("nothing rendered", file=sys.stderr)
            return 1

        if not args.no_reel:
            reel = Path(args.reel)
            reel.parent.mkdir(parents=True, exist_ok=True)
            title = work / "title.mp4"
            _title_card(int(args.fps * 2), args.fps, title, letters)
            parts = [title] + done
            badges = [None] + [
                (L, k, len(done_labels),
                 "ASL dynamic letter" if (args.dynamic and L in DYNAMIC_TARGET)
                 else "ASL static letter")
                for k, L in enumerate(done_labels, 1)
            ]
            _stitch(parts, reel, args.fps, badges)
            print(f"\nreel -> {reel}  ({len(done)} letters)")
    finally:
        shutil.rmtree(work, ignore_errors=True)

    print(f"clips -> {out_dir}  ({len(done)} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
