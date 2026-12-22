"""Build an A3-format alphabet CSV from multiple distinct source photos per letter.

Source: HuggingFace `Marxulia/asl_sign_languages_alphabets_v03` (10,873 rows,
~420 per letter, A-Z). For each letter we pick distinct dataset rows with a
deterministic seed, apply mild augmentation to the downloaded photo, extract
hand geometry with extract.extract_one_image, and run the same geometry ->
sensor -> dataframe pipeline used for videos. J and Z are STATIC PHOTO PROXIES,
not the dynamic ASL motions. The dataset has no person IDs, so the CSV contains
multiple source photos with person identity not labelled.

Output: output/single_hand/multi_person_alphabet.csv (+ .meta.json)

Usage:
    python make_multi_person_alphabet.py [--per-letter 4] [--seed 0] [--frames 100]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src import core, export, extract, sensors

ROOT = Path(__file__).resolve().parent
DATASET = "Marxulia/asl_sign_languages_alphabets_v03"
LETTERS = [chr(c) for c in range(ord("A"), ord("Z") + 1)]


def _get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as fh:
        return json.load(fh)


def _download(url: str) -> np.ndarray:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    data = urllib.request.urlopen(req, timeout=60).read()
    return np.frombuffer(data, np.uint8)


def _class_start(label: int) -> int:
    q = urllib.parse.quote(DATASET)
    where = urllib.parse.quote(f'"label"={label}')
    d = _get_json(f"https://datasets-server.huggingface.co/filter?dataset={q}"
                  f"&config=default&split=train&where={where}&offset=0&length=1")
    return int(d["rows"][0]["row_idx"]), int(d["num_rows_total"])


def _class_rows(start: int, length: int) -> list[dict]:
    q = urllib.parse.quote(DATASET)
    return _get_json(f"https://datasets-server.huggingface.co/rows?dataset={q}"
                     f"&config=default&split=train&offset={start}&length={length}").get("rows", [])


def _augment(im: np.ndarray, p: dict) -> np.ndarray:
    h, w = im.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), p["angle_deg"], p["scale"])
    m[0, 2] += p["dx_frac"] * w
    m[1, 2] += p["dy_frac"] * h
    out = cv2.warpAffine(im, m, (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REFLECT_101)
    return cv2.convertScaleAbs(out, alpha=p["brightness"])


def _sample_params(rng: np.random.Generator) -> dict:
    return {
        "angle_deg": round(float(rng.uniform(-8.0, 8.0)), 3),
        "scale": round(float(rng.uniform(0.94, 1.06)), 4),
        "dx_frac": round(float(rng.uniform(-0.04, 0.04)), 4),
        "dy_frac": round(float(rng.uniform(-0.04, 0.04)), 4),
        "brightness": round(float(rng.uniform(0.90, 1.10)), 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-letter", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--pool", type=int, default=100,
                    help="candidate rows fetched from the start of each class block")
    ap.add_argument("--max-attempts", type=int, default=30)
    ap.add_argument("--out", default="output/single_hand/multi_person_alphabet.csv")
    ap.add_argument("--calib", default="calibration/a3_stats.json")
    args = ap.parse_args()
    if args.per_letter < 1 or args.frames < 1:
        raise SystemExit("--per-letter and --frames must be >= 1")

    calib_path = Path(args.calib)
    if not calib_path.is_absolute():
        calib_path = ROOT / calib_path
    calib = core.Calibration.load(str(calib_path))
    T = args.frames
    fps = 100.0
    frames: list[pd.DataFrame] = []
    summary: dict = {}
    sample_index = 0
    skipped: list[dict] = []

    for ci, letter in enumerate(LETTERS):
        start, count = _class_start(ci)
        n_rows = min(args.pool, count)
        rows = _class_rows(start, n_rows)
        rows = [r for r in rows if r["row"].get("label") == ci]
        rng = np.random.default_rng(args.seed * 100 + ci)
        order = rng.permutation(len(rows))
        attempts = 0
        got = []
        for j in order:
            if len(got) >= args.per_letter or attempts >= args.max_attempts:
                break
            attempts += 1
            row = rows[int(j)]
            src = row["row"]["image"]["src"]
            row_idx = int(row["row_idx"])
            params = _sample_params(rng)
            try:
                im = cv2.imdecode(_download(src), cv2.IMREAD_COLOR)
            except Exception as exc:
                skipped.append({"letter": letter, "source_row": row_idx,
                                "image_url": src, "reason": f"download: {exc}"})
                continue
            if im is None:
                skipped.append({"letter": letter, "source_row": row_idx,
                                "image_url": src, "reason": "decode failed"})
                continue
            feats = extract.extract_one_image(_augment(im, params),
                                              min_detection_confidence=0.4)
            if feats is None:
                skipped.append({"letter": letter, "source_row": row_idx,
                                "image_url": src, "reason": "no hand detected"})
                continue

            ff = extract.FrameFeatures(
                quats=np.tile(np.array(feats["quat"], float), (T, 1)),
                flex_norm=np.tile(np.array(feats["flex"], float), (T, 1)),
                touch=np.tile(np.array(feats["touch"], float), (T, 1)),
                times=np.arange(T, dtype=float) / fps,
                fps=fps,
                valid=np.ones(T, bool),
                meta={"source": src, "side": feats["side"]},
            )
            sens = sensors.features_to_sensors(ff, calib, seed=args.seed * 1000 + sample_index)
            df = export.build_dataframe(sens, calib, label=letter, person_id=0,
                                        gesture_id=ci, output=ci)
            frames.append(df)
            got.append({
                "sample_index": sample_index,
                "source_row": row_idx,
                "image_url": src,
                "detected_side": feats["side"],
                "augmentation": params,
                "frames": T,
            })
            sample_index += 1

        summary[letter] = {"ok": len(got), "requested": args.per_letter,
                           "class_rows": count, "attempts": attempts, "samples": got}
        print(f"[{ci:02d}] {letter}: {len(got)}/{args.per_letter} photos "
              f"(attempts={attempts}, class_rows={count})")

    if not frames:
        print("ERROR: no samples generated", file=sys.stderr)
        return 1

    combined = pd.concat(frames, ignore_index=True)
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    export.write_outputs(combined, out, {
        "source_dataset": DATASET,
        "created": int(time.time()),
        "seed": args.seed,
        "frames_per_sample": T,
        "per_letter_requested": args.per_letter,
        "letters": LETTERS,
        "samples": sample_index,
        "rows": int(len(combined)),
        "columns": list(combined.columns),
        "calibration": args.calib,
        "note": ("Multiple source photos per letter, mild augmentation, person identity "
                 "not labelled (the dataset provides no person IDs). J and Z are static "
                 "photo proxies, not dynamic ASL motions; synthetic sensor data, not "
                 "glove recordings."),
        "augmentation": {"rotation_deg": [-8, 8], "scale": [0.94, 1.06],
                         "shift_frac": [-0.04, 0.04], "brightness": [0.90, 1.10]},
        "less_than_requested": [l for l in LETTERS
                                if summary[l]["ok"] < args.per_letter],
        "skipped_photos": skipped,
        "details": summary,
    })
    print(f"labels={combined['Gesture_label'].nunique()} samples={sample_index} "
          f"skipped_photos={len(skipped)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
