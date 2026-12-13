"""Build one English-alphabet (A-Y, no J/Z) single-hand CSV from external ASL photos.

Source: HuggingFace dataset `Marxulia/asl_sign_languages_alphabets_v03` (real hand
photos of ASL letters), fetched on demand via the datasets-server. NOT our glove
datasets. Each letter photo is turned into a 100-frame static recording through the
same geometry -> sensor pipeline used for videos, then all letters are concatenated.

Output: output/single_hand/english_alphabet_single_hand.csv  (+ .meta.json)

Usage:
    python make_alphabet_dataset.py [--frames 100] [--out PATH]
    ./v2g alphabet
"""

from __future__ import annotations

import argparse
import json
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
NUM_CLASSES = 26
TARGET = [chr(c) for c in range(ord("A"), ord("Z") + 1) if chr(c) not in ("J", "Z")]  # 24


def _get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as fh:
        return json.load(fh)


def _download(url: str) -> np.ndarray:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    data = urllib.request.urlopen(req, timeout=60).read()
    return np.frombuffer(data, np.uint8)


def _rows(offset: int, length: int) -> list[dict]:
    q = urllib.parse.quote(DATASET)
    url = (f"https://datasets-server.huggingface.co/rows?dataset={q}"
           f"&config=default&split=train&offset={offset}&length={length}")
    return _get_json(url).get("rows", [])


def _total_rows() -> int:
    q = urllib.parse.quote(DATASET)
    d = _get_json(f"https://datasets-server.huggingface.co/size?dataset={q}")
    return int(d["size"]["dataset"]["num_rows"])


def _detect_from_row(row: dict, image_dir: Path):
    """Download a row's image, return (bgr, features) if a hand is detected."""
    src = row["row"]["image"]["src"]
    try:
        im = cv2.imdecode(_download(src), cv2.IMREAD_COLOR)
    except Exception:
        return None
    if im is None:
        return None
    feats = extract.extract_one_image(im, min_detection_confidence=0.4)
    if feats is None:
        return None
    return im, feats, src


def _find_letter_image(letter: str, idx: int, total: int, image_dir: Path,
                       max_candidates: int):
    """Scan the class region of the dataset for a detectable photo of `letter`."""
    per = total / NUM_CLASSES
    class_start = int(idx * per)
    tried = 0
    for page in range(4):
        offset = class_start + 5 + page * 40
        length = 40
        try:
            rows = _rows(offset, length)
        except Exception as exc:
            print(f"    [{letter}] rows {offset} failed: {exc}")
            continue
        for row in rows:
            if row["row"].get("label") not in (idx, letter):
                continue
            tried += 1
            if tried > max_candidates:
                return None
            got = _detect_from_row(row, image_dir)
            if got:
                im, feats, src = got
                path = image_dir / f"{letter}.jpg"
                cv2.imwrite(str(path), im)
                return {"image": str(path), "src": src, "features": feats}
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--max-candidates", type=int, default=20)
    ap.add_argument("--out", default=str(ROOT / "output/single_hand/english_alphabet_single_hand.csv"))
    ap.add_argument("--calib", default=str(ROOT / "calibration/a3_stats.json"))
    args = ap.parse_args()

    calib = core.Calibration.load(args.calib)
    image_dir = ROOT / "videos/alphabet_src"
    image_dir.mkdir(parents=True, exist_ok=True)

    total = _total_rows()
    print(f"dataset rows={total}  target letters={''.join(TARGET)}")

    frames = []
    summary = {}
    for idx, letter in enumerate(TARGET):
        class_idx = ord(letter) - ord("A")
        print(f"[{class_idx:02d}] letter {letter}: searching...")
        picked = _find_letter_image(letter, class_idx, total, image_dir, args.max_candidates)
        if not picked:
            print(f"    !! no detectable photo found for {letter}, skipping")
            summary[letter] = {"ok": False}
            continue

        feats = picked["features"]
        T = args.frames
        ff = extract.FrameFeatures(
            quats=np.tile(np.array(feats["quat"], float), (T, 1)),
            flex_norm=np.tile(np.array(feats["flex"], float), (T, 1)),
            touch=np.tile(np.array(feats["touch"], float), (T, 1)),
            times=np.arange(T, dtype=float) / 100.0,
            fps=100.0,
            valid=np.ones(T, bool),
            meta={"source": picked["src"], "side": feats["side"]},
        )
        sens = sensors.features_to_sensors(ff, calib, seed=class_idx)
        df = export.build_dataframe(
            sens, calib, label=letter, person_id=0,
            gesture_id=class_idx, output=class_idx,
        )
        frames.append(df)
        summary[letter] = {
            "ok": True, "image": picked["image"], "src": picked["src"],
            "side": feats["side"],
            "flex": [round(float(x), 1) for x in feats["flex"]],
            "touch": [int(x) for x in feats["touch"]],
        }
        print(f"    ok side={feats['side']} flex={summary[letter]['flex']}")

    if not frames:
        print("ERROR: no letters generated (network/detection problem)")
        return 1

    combined = pd.concat(frames, ignore_index=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out, index=False, encoding="utf-8-sig", float_format="%.9f")
    meta = {
        "source_dataset": DATASET,
        "created": int(time.time()),
        "letters": TARGET,
        "missing": [l for l in TARGET if not summary.get(l, {}).get("ok")],
        "rows": int(len(combined)),
        "frames_per_letter": args.frames,
        "note": "English ASL static letters from external photos (not our glove datasets).",
        "details": summary,
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                                             encoding="utf-8")
    print(f"\nwrote {out} ({len(combined)} rows, {combined['Gesture_label'].nunique()} letters)")
    if meta["missing"]:
        print("missing letters:", meta["missing"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
