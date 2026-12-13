"""Convert A3-format synthetic CSVs to SignBridge raw sensor format/units.

This is a FORMAT conversion for direct comparison with the English SignBridge
dataset. It maps each A3 channel onto the SignBridge channel using the real
SignBridge stats (default: mean/std matching, clipped to its observed range).

Output columns: timestep, flex1..5, ax..az, gx..gz, label, session_id
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
A3_TO_SB = {
    "F0": "flex1", "F1": "flex2", "F2": "flex3", "F3": "flex4", "F4": "flex5",
    "Accel_x": "ax", "Accel_y": "ay", "Accel_z": "az",
    "Gyro_x": "gx", "Gyro_y": "gy", "Gyro_z": "gz",
}
SB_COLUMNS = ["timestep", "flex1", "flex2", "flex3", "flex4", "flex5",
              "ax", "ay", "az", "gx", "gy", "gz", "label", "session_id"]


def _load(path: Path) -> pd.DataFrame:
    if path.is_dir():
        files = sorted(path.glob("*.csv"))
        if not files:
            raise SystemExit(f"no CSVs in {path}")
        return pd.concat([pd.read_csv(f, encoding="utf-8-sig") for f in files], ignore_index=True)
    return pd.read_csv(path, encoding="utf-8-sig")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--syn", required=True, help="A3 CSV or folder to convert")
    ap.add_argument("--a3-calib", default=str(ROOT / "calibration/a3_stats.json"))
    ap.add_argument("--sb-calib", default=str(ROOT / "calibration/signbridge_stats.json"))
    ap.add_argument("--mode", choices=["meanstd", "minmax"], default="meanstd",
                    help="unit mapping: mean/std match (default) or min/max map")
    ap.add_argument("--out", default=str(ROOT / "output/single_hand/english_alphabet_signbridge.csv"))
    ap.add_argument("--session-prefix", default="syn")
    args = ap.parse_args()

    df = _load(Path(args.syn))
    a3 = json.loads(Path(args.a3_calib).read_text(encoding="utf-8"))["channels"]
    sb = json.loads(Path(args.sb_calib).read_text(encoding="utf-8"))["channels"]

    missing = [c for c in A3_TO_SB if c not in df.columns]
    if missing:
        raise SystemExit(f"input is missing A3 columns: {missing}")
    if "Gesture_label" not in df.columns:
        raise SystemExit("input is missing Gesture_label")

    out = {}
    out["timestep"] = df["Count_signals"].astype(int) if "Count_signals" in df.columns \
        else np.arange(1, len(df) + 1)
    for src, dst in A3_TO_SB.items():
        x = df[src].astype(float).to_numpy()
        s = a3[src]
        t = sb[dst]
        if args.mode == "minmax":
            lo, hi = float(s["min"]), float(s["max"])
            if hi - lo < 1e-9:
                norm = np.zeros_like(x)
            else:
                norm = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
            y = float(t["min"]) + norm * (float(t["max"]) - float(t["min"]))
        else:
            ss, ts = float(s["std"]), float(t["std"])
            if ss < 1e-6 or ts < 1e-6:
                lo, hi = float(s["min"]), float(s["max"])
                norm = np.clip((x - lo) / (hi - lo), 0.0, 1.0) if hi > lo else np.zeros_like(x)
                y = float(t["min"]) + norm * (float(t["max"]) - float(t["min"]))
            else:
                y = float(t["mean"]) + (ts / ss) * (x - float(s["mean"]))
        out[dst] = np.clip(np.rint(y), t["min"], t["max"]).astype(int)

    out["label"] = df["Gesture_label"].astype(str).to_numpy()
    p = df["person_id"].astype(int) if "person_id" in df.columns else np.zeros(len(df), dtype=int)
    out["session_id"] = np.array([f"{args.session_prefix}_P{int(i)}" for i in p])

    result = pd.DataFrame(out)[SB_COLUMNS]
    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(dest, index=False, encoding="utf-8-sig")
    meta = {
        "source": str(args.syn), "rows": int(len(result)), "mode": args.mode,
        "a3_calib": args.a3_calib, "signbridge_calib": args.sb_calib,
        "output_columns": SB_COLUMNS, "mapping": A3_TO_SB,
        "note": "Format/unit conversion for direct comparison; pose shape is preserved.",
    }
    dest.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                                              encoding="utf-8")
    print(f"wrote {dest} ({len(result)} rows, {result['label'].nunique()} letters, mode={args.mode})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
