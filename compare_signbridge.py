"""Compare two SignBridge-format CSVs (synthetic vs real) directly.

Both files must have columns: timestep, flex1..5, ax..az, gx..gz, label, session_id.

Examples
--------
    ./v2g cmp-sb --syn output/single_hand/english_alphabet_signbridge.csv \
                 --real ~/sign_language_glove_Data_sets/english/03_SignBridge-ASL-FlexIMU/SignBridge/static_signs.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CHANNELS = ["flex1", "flex2", "flex3", "flex4", "flex5",
            "ax", "ay", "az", "gx", "gy", "gz"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--syn", required=True)
    ap.add_argument("--real", required=True)
    ap.add_argument("--letters-only", action="store_true", default=True,
                    help="compare single-letter labels only (default on)")
    args = ap.parse_args()

    syn = pd.read_csv(args.syn, encoding="utf-8-sig")
    real = pd.read_csv(args.real, encoding="utf-8-sig")
    if list(syn.columns) != list(real.columns):
        raise SystemExit(f"schema mismatch:\n syn={list(syn.columns)}\n real={list(real.columns)}")

    syn["label"] = syn["label"].astype(str)
    real["label"] = real["label"].astype(str)
    if args.letters_only:
        m = lambda d: d[d.label.str.fullmatch(r"[A-Za-z]")]
        syn, real = m(syn), m(real)

    labels = sorted(set(syn.label) & set(real.label))
    if not labels:
        raise SystemExit("no shared labels")
    print(f"synthetic rows={len(syn)}  real rows={len(real)}  shared letters={''.join(labels)}")

    print(f"\n{'channel':8s} {'syn_mean':>12s} {'real_mean':>12s} {'syn_std':>10s} {'real_std':>10s} {'err/std':>8s}")
    print("-" * 66)
    errs = []
    for c in CHANNELS:
        s = syn[c].astype(float)
        r = real[c].astype(float)
        err = abs(s.mean() - r.mean()) / (r.std() if r.std() > 1e-9 else 1.0)
        errs.append(err)
        print(f"{c:8s} {s.mean():12.1f} {r.mean():12.1f} {s.std():10.1f} {r.std():10.1f} {err:8.3f}")
    print("-" * 66)
    print(f"overall mean |dmean|/real_std: {np.mean(errs):.3f}\n")

    print(f"{'letter':6s} {'mean_err/std':>12s} {'flex':>8s} {'accel':>8s} {'gyro':>8s}")
    print("-" * 46)
    for L in labels:
        es, er = syn[syn.label == L], real[real.label == L]
        def e(cols):
            out = []
            for c in cols:
                s, r = es[c].astype(float), er[c].astype(float)
                out.append(abs(s.mean() - r.mean()) / (r.std() if r.std() > 1e-9 else 1.0))
            return float(np.mean(out))
        fe, ae, ge = e(CHANNELS[:5]), e(CHANNELS[5:8]), e(CHANNELS[8:])
        print(f"{L:6s} {np.mean([fe,ae,ge]):12.3f} {fe:8.3f} {ae:8.3f} {ge:8.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
