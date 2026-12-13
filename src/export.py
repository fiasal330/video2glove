"""Assemble the A3-format dataframe and write CSV/metadata."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import core


def build_dataframe(
    sensors: dict[str, np.ndarray],
    calib: core.Calibration,
    label: str,
    person_id: int = 0,
    gesture_id: int = 0,
    timestamp: int | None = None,
    output: int | None = None,
) -> pd.DataFrame:
    n = len(next(iter(sensors.values())))
    ts = int(time.time()) if timestamp is None else int(timestamp)
    out_map = calib.data.get("output_map", {})

    data = {
        "Gesture_id": np.full(n, gesture_id, dtype=int),
        "person_id": np.full(n, person_id, dtype=int),
        "Count_signals": np.arange(1, n + 1, dtype=int),
        "TimeStamp": np.full(n, ts, dtype=int),
        "Gesture_label": np.full(n, label, dtype=object),
    }
    for name in core.A3_FLEX + core.A3_ACCEL + core.A3_GYRO:
        data[name] = np.asarray(sensors[name], dtype=float)
    data["Index_Touch"] = np.asarray(sensors["Index_Touch"], dtype=int)
    data["Middle_Touch"] = np.asarray(sensors["Middle_Touch"], dtype=int)

    out_val = int(out_map.get(label, -1)) if output is None else int(output)
    data["Output"] = np.full(n, out_val, dtype=int)

    # per-channel min-max normalisation exactly like A3 (*_norm columns)
    for raw, norm_name in core.A3_NORM_OF.items():
        lo, hi = calib.rng(raw)
        data[norm_name] = core.minmax_norm(np.asarray(sensors[raw], dtype=float), lo, hi)

    df = pd.DataFrame(data)[core.A3_COLUMNS]
    return df


def resample_times(times: np.ndarray, n: int) -> np.ndarray:
    times = np.asarray(times, dtype=float)
    if len(times) == n:
        return times.copy()
    src = np.linspace(0.0, 1.0, len(times))
    dst = np.linspace(0.0, 1.0, n)
    return np.interp(dst, src, times)


def build_dual_dataframe(
    sensors: dict[str, np.ndarray],
    times: np.ndarray,
    label: str,
    sample_id: int = 0,
    person_id: int = 0,
) -> pd.DataFrame:
    """Assemble the dual-hand (10 flex + 2 IMU) dataframe."""
    n = len(np.asarray(times))
    data = {
        "sample_id": np.full(n, sample_id, dtype=int),
        "person_id": np.full(n, person_id, dtype=int),
        "frame": np.arange(n, dtype=int),
        "time_s": np.asarray(times, dtype=float),
        "label": np.full(n, label, dtype=object),
    }
    for name in core.DUAL_FLEX + core.DUAL_ACCEL + core.DUAL_GYRO:
        data[name] = np.asarray(sensors[name], dtype=float)
    for name in core.DUAL_TOUCH + core.DUAL_PRESENT:
        data[name] = np.asarray(sensors[name], dtype=int)
    return pd.DataFrame(data)[core.DUAL_COLUMNS]


def write_outputs(
    df: pd.DataFrame,
    out_csv: str | Path,
    meta: dict,
    write_bom: bool = True,
) -> None:
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig" if write_bom else "utf-8",
              float_format="%.9f")
    meta_path = out_csv.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out_csv} ({len(df)} rows) and {meta_path.name}")


def save_dual_plot(df: pd.DataFrame, png_path: str | Path) -> None:
    """Plot dual-hand signals for a quick sanity check."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = df["frame"]
    fig, axes = plt.subplots(5, 1, figsize=(11, 11), sharex=True)
    for side, p in (("Right", "R"), ("Left", "L")):
        for i in range(5):
            axes[0].plot(x, df[f"{p}_F{i}"], label=f"{p}_F{i}")
        for a in "xyz":
            axes[1].plot(x, df[f"{p}_Accel_{a}"], label=f"{p}_a{a}")
            axes[2].plot(x, df[f"{p}_Gyro_{a}"], label=f"{p}_g{a}")
        axes[3].plot(x, df[f"{p}_Index_Touch"], label=f"{p}_idx")
        axes[3].plot(x, df[f"{p}_Middle_Touch"], label=f"{p}_mid")
        axes[4].plot(x, df[f"{p}_present"], label=f"{p}_present")
    axes[0].set_ylabel("flex (10)"); axes[0].legend(ncol=5, fontsize=6)
    axes[1].set_ylabel("accel (2 IMU)"); axes[1].legend(ncol=6, fontsize=6)
    axes[2].set_ylabel("gyro (2 IMU)"); axes[2].legend(ncol=6, fontsize=6)
    axes[3].set_ylabel("touch"); axes[3].legend(ncol=4, fontsize=6)
    axes[4].set_ylabel("present"); axes[4].legend(ncol=2, fontsize=6)
    axes[4].set_xlabel("frame")
    axes[0].set_title(f"dual-hand glove signals: {df['label'].iloc[0]}")
    fig.tight_layout()
    png_path = Path(png_path)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=110)
    plt.close(fig)
    print(f"wrote {png_path}")


def save_plot(df: pd.DataFrame, png_path: str | Path) -> None:
    """Quick sanity plot of the generated signals."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
    for f in core.A3_FLEX:
        axes[0].plot(df[f], label=f)
    axes[0].set_ylabel("flex raw"); axes[0].legend(ncol=5, fontsize=7)
    for a in core.A3_ACCEL:
        axes[1].plot(df[a], label=a)
    axes[1].set_ylabel("accel"); axes[1].legend(ncol=3, fontsize=7)
    for g in core.A3_GYRO:
        axes[2].plot(df[g], label=g)
    axes[2].set_ylabel("gyro"); axes[2].legend(ncol=3, fontsize=7)
    axes[3].plot(df["Index_Touch"], label="index_touch")
    axes[3].plot(df["Middle_Touch"], label="middle_touch")
    axes[3].set_ylabel("touch"); axes[3].set_xlabel("frame"); axes[3].legend(fontsize=7)
    axes[0].set_title(f"synthetic glove signals: {df['Gesture_label'].iloc[0]}")
    fig.tight_layout()
    png_path = Path(png_path)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=110)
    plt.close(fig)
    print(f"wrote {png_path}")
