"""video2glove: generate glove sensor CSV from a hand video.

Two output modes:
  * default (single hand, A3 format: 5 flex + 1 IMU + 2 touch)
  * --dual (both hands: 10 flex + 2 IMU + 4 touch), for words and sentences

Sequences are variable length by default in dual mode, so longer word/sentence
videos are kept whole (use --frames N or --fps F to resample).

Examples
--------
Single-hand letter (A3):
    python -m src.video2glove --input videos/alef.mp4 --label alef --person 0

Dual-hand word/sentence (10 flex + 2 IMU), keep native length:
    python -m src.video2glove --input videos/sentence.mp4 --dual --label "good morning"

Dual-hand, resampled to 30 fps:
    python -m src.video2glove --input videos/word.mp4 --dual --fps 30 --label hello

Webcam (record 6 s, dual):
    python -m src.video2glove --input cam --seconds 6 --dual --label test

Batch:  --input-dir videos  (label = filename stem)   or   --manifest clips.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import pandas as pd

from . import core, export, extract, sensors

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CALIB = ROOT / "calibration/a3_stats.json"


def _is_cam(value: str) -> bool:
    return value.lower() in ("cam", "webcam") or value.isdigit()


def _target_frames(args, times, default: int | None) -> int | None:
    """Decide output frame count: --native > --fps > --frames > default."""
    if args.native:
        return None
    n = len(times)
    dur = float(times[-1] - times[0]) if n > 1 else 0.0
    if args.fps:
        return max(2, int(round(dur * args.fps)) + 1)
    if args.frames:
        return int(args.frames)
    return default


def _out_path(args, label: str, person: int, outdir: Path) -> Path:
    suffix = "_dual" if args.dual else ""
    return outdir / f"{label}_P{person}{suffix}.csv"


def _process_single(source, label, args, calib, person, gesture_id, out_csv):
    src = int(source) if source.isdigit() else source
    seconds = args.seconds if _is_cam(source) else None
    overlay = str(out_csv.with_suffix(".overlay.mp4")) if (args.overlay and out_csv) else None

    print(f"[video2glove] single {source} -> label={label} person={person}")
    feat = extract.extract_features(
        src, hand=args.hand, model_complexity=args.model_complexity,
        min_detection_confidence=args.min_detection_confidence,
        min_tracking_confidence=args.min_tracking_confidence,
        seconds=seconds, overlay_path=overlay,
    )
    det = int(feat.valid.sum())
    print(f"  frames={len(feat.times)} hand_detected={det} hands={feat.meta.get('hands')}")
    if det == 0:
        raise RuntimeError(f"no hand detected in {source!r}. Try --hand any, better light.")

    feat = extract.interpolate_missing(feat)
    sens = sensors.features_to_sensors(
        feat, calib, flex_invert=args.flex_invert, gyro_gain=args.gyro_gain,
        seed=args.seed, label=label, match_alpha=args.match_alpha,
        linear_gain=args.linear_gain,
    )
    target = _target_frames(args, feat.times, default=100)
    if target and target != len(feat.times):
        sens = sensors.resample_sensors(sens, target)
        times = export.resample_times(feat.times, target)
    else:
        times = feat.times

    df = export.build_dataframe(sens, calib, label=label, person_id=person, gesture_id=gesture_id)
    meta = {
        "mode": "single", "source": str(source), "label": label, "person_id": person,
        "gesture_id": gesture_id, "frames": int(len(df)), "native_frames": det,
        "hand": args.hand, "calibration": str(args.calib),
        "match_alpha": args.match_alpha, "flex_invert": args.flex_invert,
        "gyro_gain": args.gyro_gain, "gyro_gain_fixed": calib.gyro_gain_fixed,
        "linear_gain": args.linear_gain, "seed": args.seed,
        "output": int(calib.output_map.get(label, -1)),
    }
    export.write_outputs(df, out_csv, meta)
    if args.plot:
        export.save_plot(df, Path(out_csv).with_suffix(".png"))
    return df


def _process_dual(source, label, args, calib, person, sample_id, out_csv):
    src = int(source) if source.isdigit() else source
    seconds = args.seconds if _is_cam(source) else None
    overlay = str(out_csv.with_suffix(".overlay.mp4")) if (args.overlay and out_csv) else None

    print(f"[video2glove] dual {source} -> label={label} person={person}")
    multi = extract.extract_hands(
        src, sides=tuple(core.HAND_SIDES), model_complexity=args.model_complexity,
        min_detection_confidence=args.min_detection_confidence,
        min_tracking_confidence=args.min_tracking_confidence,
        seconds=seconds, overlay_path=overlay,
    )
    det = dict(multi.detected)
    print(f"  frames={len(multi.times)} detected={det}")
    if sum(det.values()) == 0:
        raise RuntimeError(f"no hand detected in {source!r}.")

    sens = sensors.features_to_sensors_dual(
        multi, calib, flex_invert=args.flex_invert, gyro_gain=args.gyro_gain,
        seed=args.seed, label=label, match_alpha=args.match_alpha,
        linear_gain=args.linear_gain,
    )
    target = _target_frames(args, multi.times, default=None)
    if target and target != len(multi.times):
        sens = sensors.resample_sensors(sens, target)
        times = export.resample_times(multi.times, target)
    else:
        times = multi.times

    df = export.build_dual_dataframe(sens, times, label=label,
                                     sample_id=sample_id, person_id=person)
    meta = {
        "mode": "dual", "source": str(source), "label": label, "person_id": person,
        "sample_id": sample_id, "frames": int(len(df)),
        "detected": det, "calibration": str(args.calib),
        "channels": {"flex": len(core.DUAL_FLEX), "imu": 2,
                     "accel": len(core.DUAL_ACCEL), "gyro": len(core.DUAL_GYRO)},
        "match_alpha": args.match_alpha, "flex_invert": args.flex_invert,
        "gyro_gain": args.gyro_gain, "gyro_gain_fixed": calib.gyro_gain_fixed,
        "linear_gain": args.linear_gain, "seed": args.seed,
    }
    export.write_outputs(df, out_csv, meta)
    if args.plot:
        export.save_dual_plot(df, Path(out_csv).with_suffix(".png"))
    return df


def process_one(source, label, args, calib, person=0, gid=0, sid=0, out_csv=None):
    if out_csv is None:
        sub = "dual_hand" if args.dual else "single_hand"
        out_csv = _out_path(args, label, person, ROOT / "output" / sub)
    out_csv = Path(out_csv)
    if args.dual:
        return _process_dual(source, label, args, calib, person, sid, out_csv)
    return _process_single(source, label, args, calib, person, gid, out_csv)


def _read_manifest(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", help="video file, or 'cam'/'0' for webcam")
    src.add_argument("--input-dir", help="folder of videos; label = filename stem")
    src.add_argument("--manifest", help="CSV: video,label[,person_id[,gesture_id[,sample_id]]]")
    ap.add_argument("--label", help="class label (any text; required for single/webcam)")
    ap.add_argument("--dual", action="store_true", help="two hands: 10 flex + 2 IMU")
    ap.add_argument("--person", type=int, default=0)
    ap.add_argument("--gesture-id", type=int, default=0)
    ap.add_argument("--sample-id", type=int, default=0)
    ap.add_argument("--frames", type=int, default=None,
                    help="fixed frames per output (single default 100; dual default native)")
    ap.add_argument("--fps", type=float, default=None,
                    help="resample the time axis to this fps (good for words/sentences)")
    ap.add_argument("--native", action="store_true", help="keep the original frame count")
    ap.add_argument("--hand", default="right", choices=["right", "left", "any"],
                    help="single-hand mode only")
    ap.add_argument("--calib", default=str(DEFAULT_CALIB))
    ap.add_argument("--out")
    ap.add_argument("--outdir", default=None,
                    help="default: output/single_hand or output/dual_hand")
    ap.add_argument("--overlay", action="store_true")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--seconds", type=float, default=6.0, help="webcam capture seconds")
    ap.add_argument("--model-complexity", type=int, default=1, choices=[0, 1])
    ap.add_argument("--min-detection-confidence", type=float, default=0.5)
    ap.add_argument("--min-tracking-confidence", type=float, default=0.5)
    ap.add_argument("--flex-invert", action="store_true")
    ap.add_argument("--gyro-gain", type=float, default=1.0,
                    help="extra user gain; multiplies the fixed calibration gain")
    ap.add_argument("--linear-gain", type=float, default=None,
                    help="gain for wrist-motion acceleration (default from calibration)")
    ap.add_argument("--no-linear-accel", action="store_true",
                    help="disable wrist-motion acceleration (gravity only)")
    ap.add_argument("--match-alpha", type=float, default=0.0,
                    help="0=faithful pose, 1=match the label's real statistics")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.no_linear_accel:
        args.linear_gain = 0.0

    if not Path(args.calib).exists():
        print(f"calibration not found: {args.calib}\nrun: ./v2g calibrate", file=sys.stderr)
        return 2
    calib = core.Calibration.load(args.calib)
    if args.outdir:
        outdir = Path(args.outdir)
    else:
        outdir = ROOT / "output" / ("dual_hand" if args.dual else "single_hand")

    try:
        if args.manifest:
            for i, row in enumerate(_read_manifest(args.manifest)):
                label = row["label"]
                person = int(row.get("person_id") or 0)
                gid = int(row.get("gesture_id") or i)
                sid = int(row.get("sample_id") or i)
                process_one(row["video"], label, args, calib, person, gid, sid,
                            _out_path(args, label, person, outdir))

        elif args.input_dir:
            exts = (".mp4", ".mov", ".avi", ".mkv", ".webm")
            vids = sorted(p for p in Path(args.input_dir).iterdir() if p.suffix.lower() in exts)
            if not vids:
                print(f"no videos in {args.input_dir}", file=sys.stderr)
                return 2
            for i, vid in enumerate(vids):
                process_one(str(vid), vid.stem, args, calib, args.person, i, i,
                            _out_path(args, vid.stem, args.person, outdir))

        else:
            if not args.label:
                print("--label is required for single/webcam input", file=sys.stderr)
                return 2
            out = Path(args.out) if args.out else _out_path(args, args.label, args.person, outdir)
            process_one(args.input, args.label, args, calib, args.person,
                        args.gesture_id, args.sample_id, out)

    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
