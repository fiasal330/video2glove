"""Compare generated (synthetic) glove CSVs against the real A3 dataset.

Shows per-channel statistics side by side, an error score, and saves overlaying
histograms so you can visually confirm the synthetic data "looks like" the real
data and tune calibration.

Examples
--------
    python compare.py --syn output/alef_P0.csv --real <a3 csv> --label alef
    python compare.py --syn output --real <a3 csv>        # whole output folder
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src import core

DEFAULT_REAL = Path.home() / "sign_language_glove_Data_sets/arabic/03_ArSL-Glove-GraduationProject-GP-Codes/normalized_dataset.csv"
CHANNELS = core.A3_FLEX + core.A3_ACCEL + core.A3_GYRO + ["Index_Touch", "Middle_Touch"]


def load_synthetic(path: Path) -> pd.DataFrame:
    if path.is_dir():
        files = sorted(path.glob("*.csv"))
        if not files:
            raise SystemExit(f"no CSVs in {path}")
        return pd.concat([pd.read_csv(f, encoding="utf-8-sig") for f in files], ignore_index=True)
    return pd.read_csv(path, encoding="utf-8-sig")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--syn", required=True, help="synthetic CSV or folder")
    ap.add_argument("--real", default=str(DEFAULT_REAL))
    ap.add_argument("--label", help="filter the real data to this label")
    ap.add_argument("--side", choices=["R", "L"], default="R",
                    help="for dual-hand CSVs, which hand to compare (default R)")
    ap.add_argument("--plot", default=None, help="output histogram PNG")
    args = ap.parse_args()

    syn = load_synthetic(Path(args.syn))
    if "R_F0" in syn.columns or "L_F0" in syn.columns:
        side = args.side
        remap = {f"{side}_F{i}": f"F{i}" for i in range(5)}
        remap.update({f"{side}_Accel_{a}": f"Accel_{a}" for a in "xyz"})
        remap.update({f"{side}_Gyro_{a}": f"Gyro_{a}" for a in "xyz"})
        remap.update({f"{side}_Index_Touch": "Index_Touch",
                      f"{side}_Middle_Touch": "Middle_Touch"})
        syn = syn.rename(columns=remap)
        print(f"[dual] comparing hand side={side} against the 5-flex reference")
    real = pd.read_csv(args.real, encoding="utf-8-sig")
    if args.label:
        real = real[real["Gesture_label"] == args.label]
        if real.empty:
            raise SystemExit(f"label {args.label!r} not found in real data")

    print(f"synthetic rows={len(syn)}   real rows={len(real)}"
          + (f"   (label={args.label})" if args.label else ""))

    hdr = f"{'channel':12s} {'syn_mean':>10s} {'real_mean':>10s} {'syn_std':>9s} {'real_std':>9s} {'|dmean|/std':>11s}"
    print(hdr)
    print("-" * len(hdr))
    worst = 0.0
    for c in CHANNELS:
        s = syn[c].astype(float)
        r = real[c].astype(float)
        denom = r.std() if r.std() > 1e-9 else 1.0
        err = abs(s.mean() - r.mean()) / denom
        worst = max(worst, err)
        print(f"{c:12s} {s.mean():10.3f} {r.mean():10.3f} {s.std():9.3f} {r.std():9.3f} {err:11.3f}")
    print("-" * len(hdr))
    print(f"worst normalised mean error: {worst:.3f}   (0 = identical means)")

    out = Path(args.plot) if args.plot else Path(args.syn).with_suffix(".compare.png") \
        if Path(args.syn).is_file() else Path("compare.png")
    _plot(syn, real, out)
    print(f"wrote {out}")
    return 0


def _plot(syn: pd.DataFrame, real: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(CHANNELS)
    ncol = 4
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.4 * nrow))
    axes = np.array(axes).reshape(-1)
    for ax, c in zip(axes, CHANNELS):
        s = syn[c].astype(float)
        r = real[c].astype(float)
        lo = min(s.min(), r.min())
        hi = max(s.max(), r.max())
        bins = np.linspace(lo, hi, 30) if hi > lo else 10
        ax.hist(r, bins=bins, alpha=0.55, label="real", density=True, color="tab:blue")
        ax.hist(s, bins=bins, alpha=0.55, label="syn", density=True, color="tab:orange")
        ax.set_title(c, fontsize=9)
        ax.tick_params(labelsize=7)
    for ax in axes[n:]:
        ax.axis("off")
    axes[0].legend(fontsize=7)
    fig.suptitle("real vs synthetic channel distributions", fontsize=11)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
