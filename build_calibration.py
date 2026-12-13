"""Build calibration statistics from a real glove dataset (default: A3 GP-Codes).

Usage:
    python build_calibration.py [--csv PATH] [--out PATH]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

A3_DEFAULT = Path.home() / "sign_language_glove_Data_sets/arabic/03_ArSL-Glove-GraduationProject-GP-Codes/normalized_dataset.csv"

CHANNELS = [
    "F0", "F1", "F2", "F3", "F4",
    "Accel_x", "Accel_y", "Accel_z",
    "Gyro_x", "Gyro_y", "Gyro_z",
    "Index_Touch", "Middle_Touch",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(A3_DEFAULT))
    ap.add_argument("--out", default=str(Path(__file__).parent / "calibration/a3_stats.json"))
    ap.add_argument("--gyro-gain-fixed", type=float, default=0.3,
                    help="ONE gain applied to every clip's gyro (tune once, keep fixed)")
    ap.add_argument("--linear-gain", type=float, default=0.15,
                    help="small gain for wrist-motion acceleration added to gravity")
    ap.add_argument("--flex-samples", default=None,
                    help="optional CSV with curl_norm,F0..F4 to fit non-linear flex curves")
    ap.add_argument("--flex-degree", type=int, default=2)
    args = ap.parse_args()

    df = pd.read_csv(args.csv, encoding="utf-8-sig")

    channels = {}
    for c in CHANNELS:
        s = df[c].astype(float)
        channels[c] = {
            "min": float(s.min()),
            "max": float(s.max()),
            "mean": float(s.mean()),
            "std": float(s.std()),
            "p05": float(s.quantile(0.05)),
            "p95": float(s.quantile(0.95)),
        }

    accel_mean = [channels[c]["mean"] for c in ["Accel_x", "Accel_y", "Accel_z"]]

    # ONE fixed mounting rotation: align canonical gravity direction to real mean.
    # Applied to every clip; does NOT re-fit per clip. Identity if degenerate.
    accel_align_quat = None
    tgt = np.array(accel_mean, dtype=float)
    if np.linalg.norm(tgt) > 1e-6:
        src = np.array([0.0, 0.0, -1.0])
        rot, _ = Rotation.align_vectors(src[None, :], tgt[None, :] / np.linalg.norm(tgt))
        q = rot.as_quat()  # x,y,z,w
        accel_align_quat = [float(q[3]), float(q[0]), float(q[1]), float(q[2])]

    # optional non-linear flex curves (curl_norm -> raw flex), one poly per finger
    flex_curves = {}
    if args.flex_samples:
        fs = pd.read_csv(args.flex_samples, encoding="utf-8-sig")
        if "curl_norm" not in fs.columns:
            raise SystemExit("--flex-samples needs a 'curl_norm' column")
        for name in ["F0", "F1", "F2", "F3", "F4"]:
            if name in fs.columns:
                m = fs[["curl_norm", name]].dropna()
                if len(m) > args.flex_degree:
                    coeffs = np.polyfit(m["curl_norm"].to_numpy(float),
                                        m[name].to_numpy(float), args.flex_degree)
                    flex_curves[name] = [float(x) for x in coeffs]

    # per-label statistics: lets generated clips match each letter's real stats
    per_label = {}
    for label, g in df.groupby("Gesture_label"):
        entry = {}
        for c in CHANNELS:
            s = g[c].astype(float)
            entry[c] = {"mean": float(s.mean()), "std": float(s.std())}
        entry["accel_mean"] = [entry[c]["mean"] for c in ["Accel_x", "Accel_y", "Accel_z"]]
        per_label[str(label)] = entry

    # label -> integer Output (stable across rows in A3)
    pairs = df.groupby("Gesture_label")["Output"].agg(lambda s: int(s.mode().iloc[0]))
    output_map = {str(k): int(v) for k, v in pairs.items()}
    output_to_label = {str(v): k for k, v in output_map.items()}

    data = {
        "dataset": "A3-ArSL-GP-Codes",
        "source_csv": str(args.csv),
        "rows": int(len(df)),
        "classes": int(df["Gesture_label"].nunique()),
        "channels": channels,
        "accel_mean": accel_mean,
        "accel_align_quat": accel_align_quat,   # fixed (w,x,y,z), or None
        "gyro_gain_fixed": float(args.gyro_gain_fixed),
        "linear_accel_gain": float(args.linear_gain),
        "flex_curves": flex_curves,             # optional non-linear mapping
        "output_map": output_map,          # label -> int
        "output_to_label": output_to_label,
        "per_label": per_label,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out}  ({len(df)} rows, {data['classes']} classes)")
    for c in CHANNELS:
        s = channels[c]
        print(f"  {c:12s} [{s['min']:.2f}, {s['max']:.2f}] mean={s['mean']:.2f} std={s['std']:.2f}")


if __name__ == "__main__":
    main()
