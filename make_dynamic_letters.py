"""Build an A3-format CSV for dynamic ASL letters J and Z from real videos.

Sources: videos/dynamic_letters/letter_J_en.mp4 and letter_Z_en.mp4
(Spread the Sign videos, not our glove data). Each video goes through
extract.extract_features(hand='any') -> interpolate_missing ->
sensors.features_to_sensors -> resample to 60 frames -> export.build_dataframe.

These are dynamic-motion samples derived from video, NOT glove-recorded J/Z.
J and Z require motion, so static photos cannot represent them properly.

Output: output/single_hand/dynamic_letters_JZ.csv (+ .meta.json)
Usage:  python make_dynamic_letters.py [--frames 60]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from src import core, export, extract, sensors

ROOT = Path(__file__).resolve().parent
VIDEO_DIR = ROOT / "videos/dynamic_letters"
LETTERS = ["J", "Z"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--min-detection-confidence", type=float, default=0.4)
    ap.add_argument("--out", default="output/single_hand/dynamic_letters_JZ.csv")
    ap.add_argument("--calib", default="calibration/a3_stats.json")
    args = ap.parse_args()
    if args.frames < 1:
        raise SystemExit("--frames must be >= 1")

    calib_path = Path(args.calib)
    if not calib_path.is_absolute():
        calib_path = ROOT / calib_path
    calib = core.Calibration.load(str(calib_path))
    frames: list[pd.DataFrame] = []
    details: dict = {}
    skipped: list[dict] = []

    for letter in LETTERS:
        path = VIDEO_DIR / f"letter_{letter}_en.mp4"
        ci = ord(letter) - ord("A")
        if not path.exists():
            skipped.append({"letter": letter, "video": str(path), "reason": "missing video"})
            print(f"[{letter}] missing {path}")
            continue
        feat = extract.extract_features(str(path), hand="any",
                                        min_detection_confidence=args.min_detection_confidence)
        det = int(feat.valid.sum())
        if det == 0:
            skipped.append({"letter": letter, "video": str(path),
                            "reason": "no hand detected"})
            print(f"[{letter}] no hand detected")
            continue
        feat = extract.interpolate_missing(feat)
        sens = sensors.features_to_sensors(feat, calib, seed=ci)
        sens = sensors.resample_sensors(sens, args.frames)
        df = export.build_dataframe(sens, calib, label=letter, person_id=0,
                                    gesture_id=ci, output=ci)
        frames.append(df)
        details[letter] = {
            "source_video": str(path.relative_to(ROOT)),
            "native_frames": int(len(feat.times)),
            "fps": float(feat.fps),
            "hand_detected_frames": det,
            "hands_seen": feat.meta.get("hands"),
            "requested_hand": feat.meta.get("requested"),
            "frames": int(len(df)),
            "gesture_id": ci,
            "output": ci,
        }
        print(f"[{letter}] native_frames={len(feat.times)} detected={det} "
              f"hands={feat.meta.get('hands')} -> {len(df)} frames")

    if not frames:
        print("ERROR: no dynamic letters generated")
        return 1

    combined = pd.concat(frames, ignore_index=True)
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    export.write_outputs(combined, out, {
        "created": int(time.time()),
        "letters": LETTERS,
        "frames_per_letter": args.frames,
        "rows": int(len(combined)),
        "columns": list(combined.columns),
        "calibration": args.calib,
        "hand": "any",
        "source": "Spread the Sign letter_J_en.mp4 / letter_Z_en.mp4 (videos/dynamic_letters/)",
        "note": ("Dynamic-motion J/Z samples extracted from real Spread the Sign videos, "
                 "not glove-recorded J/Z; sensor channels are synthetic, calibrated with "
                 "calibration/a3_stats.json. Missing frames are linearly interpolated "
                 "before sensor synthesis."),
        "skipped": skipped,
        "details": details,
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
