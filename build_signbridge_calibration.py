"""Build stats from the real SignBridge English glove dataset.

Used by to_signbridge.py to convert A3-units synthetic data into SignBridge
raw sensor units before direct comparison.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

DEFAULT_REAL = Path.home() / "sign_language_glove_Data_sets/english/03_SignBridge-ASL-FlexIMU/SignBridge/static_signs.csv"
CHANNELS = ["flex1", "flex2", "flex3", "flex4", "flex5",
            "ax", "ay", "az", "gx", "gy", "gz"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(DEFAULT_REAL))
    ap.add_argument("--out", default=str(Path(__file__).parent / "calibration/signbridge_stats.json"))
    args = ap.parse_args()

    df = pd.read_csv(args.csv, encoding="utf-8-sig")
    channels = {}
    for c in CHANNELS:
        s = df[c].astype(float)
        channels[c] = {
            "min": float(s.min()), "max": float(s.max()),
            "mean": float(s.mean()), "std": float(s.std()),
        }
    data = {
        "dataset": "SignBridge-ASL-FlexIMU static_signs",
        "source_csv": str(args.csv),
        "rows": int(len(df)),
        "labels": sorted({str(x) for x in df["label"].unique()}),
        "channels": channels,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out}  ({len(df)} rows, {len(data['labels'])} labels)")
    for c in CHANNELS:
        s = channels[c]
        print(f"  {c:8s} [{s['min']:.0f}, {s['max']:.0f}] mean={s['mean']:.1f} std={s['std']:.1f}")


if __name__ == "__main__":
    main()
