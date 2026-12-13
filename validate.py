"""Train on synthetic glove data, test on real data, report the accuracy gap.

Uses a dependency-free nearest-centroid classifier (standardised features) so it
runs with the existing venv. This is a *sanity* check of domain gap, not a final
model.

Examples
--------
    ./v2g validate --train output/single_hand/english_alphabet_single_hand.csv \
                   --test  ~/sign_language_glove_Data_sets/english/03_SignBridge-ASL-FlexIMU/SignBridge/static_signs.csv
    ./v2g validate --train output/single_hand --test <A3 normalized_dataset.csv>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = ["F0", "F1", "F2", "F3", "F4",
            "Accel_x", "Accel_y", "Accel_z", "Gyro_x", "Gyro_y", "Gyro_z"]
SIGNBRIDGE_MAP = {"flex1": "F0", "flex2": "F1", "flex3": "F2", "flex4": "F3",
                  "flex5": "F4", "ax": "Accel_x", "ay": "Accel_y", "az": "Accel_z",
                  "gx": "Gyro_x", "gy": "Gyro_y", "gz": "Gyro_z", "label": "Gesture_label"}
DEFAULT_REAL = Path.home() / "sign_language_glove_Data_sets/english/03_SignBridge-ASL-FlexIMU/SignBridge/static_signs.csv"


def _load(path: Path) -> pd.DataFrame:
    if path.is_dir():
        return pd.concat([pd.read_csv(f, encoding="utf-8-sig") for f in sorted(path.glob("*.csv"))],
                         ignore_index=True)
    return pd.read_csv(path, encoding="utf-8-sig")


def _normalise_schema(df: pd.DataFrame) -> pd.DataFrame:
    if "R_F0" in df.columns or "L_F0" in df.columns:
        remap = {}
        for side in ("R", "L"):
            remap.update({f"{side}_F{i}": f"F{i}" for i in range(5)})
            remap.update({f"{side}_Accel_{a}": f"Accel_{a}" for a in "xyz"})
            remap.update({f"{side}_Gyro_{a}": f"Gyro_{a}" for a in "xyz"})
        df = df.rename(columns=remap)
    df = df.rename(columns=SIGNBRIDGE_MAP)
    if "label" in df.columns and "Gesture_label" not in df.columns:
        df = df.rename(columns={"label": "Gesture_label"})
    df["Gesture_label"] = df["Gesture_label"].astype(str)
    return df


def _centroids(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, list[str]]:
    classes = sorted(set(y))
    C = np.array([X[y == c].mean(axis=0) for c in classes])
    return C, classes


def _predict(X: np.ndarray, C: np.ndarray, classes: list[str]) -> np.ndarray:
    d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
    return np.array(classes)[d.argmin(axis=1)]


def _accuracy(X, y, C, classes):
    pred = _predict(X, C, classes)
    return float((pred == y).mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True, help="synthetic CSV or folder")
    ap.add_argument("--test", default=str(DEFAULT_REAL), help="real CSV to test on")
    ap.add_argument("--holdout", type=float, default=0.2, help="synthetic holdout fraction")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tr = _normalise_schema(_load(Path(args.train)))
    te = _normalise_schema(_load(Path(args.test)))
    labels = sorted(set(tr.Gesture_label) & set(te.Gesture_label))
    if not labels:
        raise SystemExit("no shared labels between synthetic and real data")
    tr = tr[tr.Gesture_label.isin(labels)]
    te = te[te.Gesture_label.isin(labels)]

    miss_tr = [c for c in FEATURES if c not in tr.columns]
    miss_te = [c for c in FEATURES if c not in te.columns]
    if miss_tr or miss_te:
        raise SystemExit(f"missing features train={miss_tr} test={miss_te}")

    rng = np.random.default_rng(args.seed)
    idx = rng.permutation(len(tr))
    n_hold = max(1, int(len(tr) * args.holdout))
    hold, fit_idx = idx[:n_hold], idx[n_hold:]

    mu = tr.iloc[fit_idx][FEATURES].to_numpy(float).mean(axis=0)
    sd = tr.iloc[fit_idx][FEATURES].to_numpy(float).std(axis=0)
    sd[sd < 1e-9] = 1.0

    def prep(df):
        return (df[FEATURES].to_numpy(float) - mu) / sd

    Xf = prep(tr.iloc[fit_idx]); yf = tr.iloc[fit_idx].Gesture_label.to_numpy()
    C, classes = _centroids(Xf, yf)
    acc_syn = _accuracy(prep(tr.iloc[hold]), tr.iloc[hold].Gesture_label.to_numpy(), C, classes)
    acc_real = _accuracy(prep(te), te.Gesture_label.to_numpy(), C, classes)

    print(f"synthetic train rows={len(fit_idx)}  holdout={len(hold)}  real test rows={len(te)}")
    print(f"labels ({len(labels)}): {''.join(labels)}")
    print(f"synthetic holdout accuracy : {acc_syn:.3f}")
    print(f"real test accuracy         : {acc_real:.3f}")
    print(f"accuracy gap (syn - real)  : {acc_syn - acc_real:+.3f}")
    print("note: nearest-centroid sanity check; different sensor units make this a lower bound.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
