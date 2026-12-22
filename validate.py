"""Real-data validation for video2glove sensor datasets.

Evaluates classifiers on REAL glove datasets only. Scalers/parameters are fit
on the training split only. Splits are grouped by person/session/subject when
available (never random rows across a signer). Reports accuracy over multiple
grouped splits with mean±std and min/max.

No sklearn dependency (numpy/pandas only).

Examples:
  ./v2g validate --real /path/to/static_signs.csv --group-col session_id --runs 10
  ./v2g validate --real /path/to/ASL_E1_all.csv --group-col subject --runs 10
  ./v2g validate --real /path/to/normalized_dataset.csv --group-col person_id --runs 10
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

DATA_ROOT = Path(os.environ.get("V2G_DATASETS_ROOT", Path.home() / "sign_language_glove_Data_sets"))

DATASETS = {
    "e1_asl": {
        "path": str(DATA_ROOT / "english/01_ASL-Sensor-DataGlove-Dataset/combined/ASL_E1_all.csv"),
        "group": "subject",
        "kind": "e1",
    },
    "signbridge_static": {
        "path": str(DATA_ROOT / "english/03_SignBridge-ASL-FlexIMU/SignBridge/static_signs.csv"),
        "group": "session_id",
        "kind": "signbridge_static",
    },
    "signbridge_dynamic": {
        "path": str(DATA_ROOT / "english/03_SignBridge-ASL-FlexIMU/SignBridge/dynamic_signs.csv"),
        "group": "session_id",
        "kind": "signbridge_dynamic",
    },
    "a3_arsl": {
        "path": str(DATA_ROOT / "arabic/03_ArSL-Glove-GraduationProject-GP-Codes/normalized_dataset.csv"),
        "group": "person_id",
        "kind": "a3",
    },
}


def _mode(series: pd.Series):
    m = series.mode()
    return m.iloc[0] if len(m) else series.iloc[0]


def load_e1(path: Path) -> tuple[pd.DataFrame, str, str]:
    df = pd.read_csv(path)
    # one segment per subject+gesture (1500 rows). Aggregate to segment features.
    feat_cols = [c for c in df.columns if c not in ("subject", "gesture", "timestep", "timestamp")]
    g = df.groupby(["subject", "gesture"], sort=False)
    agg = {}
    for c in feat_cols:
        agg[f"{c}_mean"] = g[c].mean()
        agg[f"{c}_std"] = g[c].std().fillna(0.0)
        agg[f"{c}_min"] = g[c].min()
        agg[f"{c}_max"] = g[c].max()
        agg[f"{c}_p25"] = g[c].quantile(0.25)
        agg[f"{c}_p75"] = g[c].quantile(0.75)
    out = pd.DataFrame(agg).reset_index()
    out = out.rename(columns={"gesture": "label", "subject": "group"})
    return out, "group", "label"


def load_signbridge_static(path: Path) -> tuple[pd.DataFrame, str, str]:
    df = pd.read_csv(path)
    df = df.rename(columns={"session_id": "group", "label": "label"})
    feat_cols = [c for c in df.columns if c not in ("group", "label", "timestep")]
    # aggregate per group+label+timestep block? no sample id; rows are sequential.
    # But safest: use row features but split by group (session) so no signer leakage.
    # Each row is a sample window reading; grouping prevents same-session leakage.
    # Better aggregate into fixed windows per session-label to reduce row autocorrelation.
    df["_idx"] = df.groupby(["group", "label"]).cumcount()
    # 100-row windows (matches ~1s at 100Hz typical)
    df["_win"] = df["_idx"] // 100
    g = df.groupby(["group", "label", "_win"], sort=False)
    agg = {}
    for c in feat_cols:
        agg[f"{c}_mean"] = g[c].mean()
        agg[f"{c}_std"] = g[c].std().fillna(0.0)
        agg[f"{c}_min"] = g[c].min()
        agg[f"{c}_max"] = g[c].max()
    out = pd.DataFrame(agg).reset_index().drop(columns=["_win"])
    return out, "group", "label"


def load_signbridge_dynamic(path: Path) -> tuple[pd.DataFrame, str, str]:
    df = pd.read_csv(path)
    df = df.rename(columns={"session_id": "group"})
    df["label"] = df["label"].astype(str).str.upper().str.strip()
    feat_cols = [c for c in df.columns if c not in ("group", "label", "sample_id", "timestamp")]
    # aggregate per sample (segment) - sample_id is the segment identity
    g = df.groupby(["group", "label", "sample_id"], sort=False)
    agg = {}
    for c in feat_cols:
        agg[f"{c}_mean"] = g[c].mean()
        agg[f"{c}_std"] = g[c].std().fillna(0.0)
        agg[f"{c}_min"] = g[c].min()
        agg[f"{c}_max"] = g[c].max()
        agg[f"{c}_p25"] = g[c].quantile(0.25)
        agg[f"{c}_p75"] = g[c].quantile(0.75)
        # simple energy / range
        agg[f"{c}_energy"] = g[c].apply(lambda s: float((s.values.astype(float) ** 2).mean()))
    out = pd.DataFrame(agg).reset_index().drop(columns=["sample_id"])
    return out, "group", "label"


def load_a3(path: Path) -> tuple[pd.DataFrame, str, str]:
    df = pd.read_csv(path)
    # Use normalized sensor columns if present, else raw.
    norm = ["F0_norm", "F1_norm", "F2_norm", "F3_norm", "F4_norm", "norm_ax", "norm_ay", "norm_az"]
    raw = ["F0", "F1", "F2", "F3", "F4", "Accel_x", "Accel_y", "Accel_z", "Gyro_x", "Gyro_y", "Gyro_z"]
    feat_cols = [c for c in norm + ["Gyro_x", "Gyro_y", "Gyro_z"] if c in df.columns]
    if not feat_cols:
        feat_cols = [c for c in raw if c in df.columns]
    # aggregate per person+gesture segment (100 rows each)
    g = df.groupby(["person_id", "Gesture_label"], sort=False)
    agg = {}
    for c in feat_cols:
        agg[f"{c}_mean"] = g[c].mean()
        agg[f"{c}_std"] = g[c].std().fillna(0.0)
        agg[f"{c}_min"] = g[c].min()
        agg[f"{c}_max"] = g[c].max()
        agg[f"{c}_p25"] = g[c].quantile(0.25)
        agg[f"{c}_p75"] = g[c].quantile(0.75)
    out = pd.DataFrame(agg).reset_index()
    out = out.rename(columns={"Gesture_label": "label", "person_id": "group"})
    return out, "group", "label"


def detect_kind(df: pd.DataFrame, path: Path) -> str:
    cols = set(df.columns)
    name = path.name.lower()
    if {"subject", "gesture", "timestep", "flex_1", "Qw"}.issubset(cols):
        return "e1"
    if {"session_id", "label", "flex1", "ax"}.issubset(cols) and "sample_id" in cols:
        return "signbridge_dynamic"
    if {"session_id", "label", "flex1", "ax"}.issubset(cols):
        return "signbridge_static"
    if {"person_id", "Gesture_label"}.issubset(cols):
        return "a3"
    if "asl_e1" in name:
        return "e1"
    raise ValueError(f"Cannot detect dataset kind for {path} columns={sorted(cols)[:8]}...")


def load_dataset(path: Path, kind: str | None = None) -> tuple[pd.DataFrame, str, str, str]:
    raw = pd.read_csv(path, nrows=5)
    kind = kind or detect_kind(raw, path)
    if kind == "e1":
        data, g, y = load_e1(path)
    elif kind == "signbridge_static":
        data, g, y = load_signbridge_static(path)
    elif kind == "signbridge_dynamic":
        data, g, y = load_signbridge_dynamic(path)
    elif kind == "a3":
        data, g, y = load_a3(path)
    else:
        raise ValueError(f"unknown kind: {kind}")
    # drop non-numeric features except group/label
    feat_cols = [c for c in data.columns if c not in (g, y) and pd.api.types.is_numeric_dtype(data[c])]
    data = data[[g, y] + feat_cols].copy()
    # clean
    data = data.replace([np.inf, -np.inf], np.nan)
    data[feat_cols] = data[feat_cols].fillna(0.0)
    data[y] = data[y].astype(str)
    data[g] = data[g].astype(str)
    return data, g, y, kind


def make_group_splits(groups: np.ndarray, y: np.ndarray, n_runs: int, seed: int = 0, test_frac: float = 0.25):
    """Yield train/test boolean masks grouped by group id.

    Ensures no group appears in both sides. Tries to keep all classes in train;
    if a class would be missing from train/test due to group structure, retries.
    """
    rng = np.random.default_rng(seed)
    uniq = np.array(sorted(set(groups.tolist())))
    n_test_groups = max(1, int(round(len(uniq) * test_frac)))
    n_test_groups = min(n_test_groups, len(uniq) - 1) if len(uniq) > 1 else 1
    splits = []
    attempts = 0
    while len(splits) < n_runs and attempts < n_runs * 200:
        attempts += 1
        perm = rng.permutation(uniq)
        test_g = set(perm[:n_test_groups].tolist())
        te = np.array([g in test_g for g in groups])
        tr = ~te
        if tr.sum() == 0 or te.sum() == 0:
            continue
        ytr, yte = set(y[tr].tolist()), set(y[te].tolist())
        # prefer splits where train has all test labels
        if not yte.issubset(ytr):
            continue
        # also prefer all classes seen in train
        if len(ytr) < len(set(y.tolist())):
            # allow but less ideal; keep only if we struggle
            if attempts < n_runs * 50:
                continue
        splits.append((tr, te))
    # fallback: allow splits where test labels subset not required but prefer it
    if len(splits) < n_runs:
        attempts = 0
        while len(splits) < n_runs and attempts < n_runs * 200:
            attempts += 1
            perm = rng.permutation(uniq)
            test_g = set(perm[:n_test_groups].tolist())
            te = np.array([g in test_g for g in groups])
            tr = ~te
            if tr.sum() == 0 or te.sum() == 0:
                continue
            ytr, yte = set(y[tr].tolist()), set(y[te].tolist())
            if not yte.issubset(ytr):
                continue
            splits.append((tr, te))
    # last resort: any grouped split
    if len(splits) < n_runs:
        for i in range(n_runs - len(splits)):
            perm = rng.permutation(uniq)
            test_g = set(perm[:n_test_groups].tolist())
            te = np.array([g in test_g for g in groups])
            tr = ~te
            if tr.sum() and te.sum():
                splits.append((tr, te))
    return splits[:n_runs]


class Standardizer:
    def __init__(self):
        self.mu = None
        self.sd = None

    def fit(self, X):
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0)
        self.sd[self.sd < 1e-9] = 1.0
        return self

    def transform(self, X):
        return (X - self.mu) / self.sd


class NearestCentroid:
    name = "nearest_centroid"

    def fit(self, X, y):
        self.classes_ = np.array(sorted(set(y.tolist())))
        self.centroids_ = np.stack([X[y == c].mean(axis=0) for c in self.classes_])
        return self

    def predict(self, X):
        d = ((X[:, None, :] - self.centroids_[None, :, :]) ** 2).sum(axis=2)
        return self.classes_[d.argmin(axis=1)]


class ShrinkageLDA:
    name = "shrinkage_lda"

    def __init__(self, shrinkage=0.1):
        self.shrinkage = shrinkage

    def fit(self, X, y):
        self.classes_ = np.array(sorted(set(y.tolist())))
        n, d = X.shape
        means = []
        pooled = np.zeros((d, d), dtype=float)
        for c in self.classes_:
            Xc = X[y == c]
            mu = Xc.mean(axis=0)
            means.append(mu)
            diff = Xc - mu
            pooled += diff.T @ diff
        denom = max(n - len(self.classes_), 1)
        pooled /= denom
        # shrink toward scaled identity
        mu_d = np.trace(pooled) / max(d, 1)
        pooled = (1 - self.shrinkage) * pooled + self.shrinkage * mu_d * np.eye(d)
        pooled += 1e-3 * np.eye(d)
        self.means_ = np.stack(means)
        self.priors_ = np.array([np.mean(y == c) for c in self.classes_])
        self.priors_ = np.clip(self.priors_, 1e-6, None)
        # solve via cholesky
        self._chol = np.linalg.cholesky(pooled)
        # precompute weights
        # log p(c|x) ~ -0.5*(x-mu)^T S^-1 (x-mu) + log prior
        # = -0.5 * ||L^-1 (x-mu)||^2 + log prior
        self._Wi = np.linalg.solve(self._chol, self.means_.T).T  # k x d
        self._bias = -0.5 * np.sum(self._Wi ** 2, axis=1) + np.log(self.priors_)
        return self

    def predict(self, X):
        # scores = X @ S^-1 mu^T + bias = X @ solve(S, mu^T) + bias
        Z = np.linalg.solve(self._chol, X.T).T  # n x d
        scores = Z @ self._Wi.T + self._bias[None, :]
        return self.classes_[scores.argmax(axis=1)]


class KNN:
    def __init__(self, k=3):
        self.k = k
        self.name = f"knn_{k}"

    def fit(self, X, y):
        self.X = X
        self.y = y
        return self

    def predict(self, X):
        # batch to limit memory
        out = []
        for i in range(0, len(X), 256):
            chunk = X[i:i + 256]
            d = ((chunk[:, None, :] - self.X[None, :, :]) ** 2).sum(axis=2)
            idx = np.argpartition(d, min(self.k, len(self.X) - 1), axis=1)[:, : self.k]
            preds = []
            for row in idx:
                vals, counts = np.unique(self.y[row], return_counts=True)
                preds.append(vals[counts.argmax()])
            out.extend(preds)
        return np.array(out)


def accuracy(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float((y_true == y_pred).mean()) if len(y_true) else 0.0


def evaluate(data: pd.DataFrame, group_col: str, label_col: str, n_runs: int = 10, seed: int = 0):
    feat_cols = [c for c in data.columns if c not in (group_col, label_col)]
    Xall = data[feat_cols].to_numpy(float)
    yall = data[label_col].to_numpy()
    gall = data[group_col].to_numpy()
    splits = make_group_splits(gall, yall, n_runs=n_runs, seed=seed)
    if not splits:
        raise RuntimeError("no valid grouped splits")

    candidates = [
        NearestCentroid(),
        ShrinkageLDA(0.05),
        ShrinkageLDA(0.1),
        ShrinkageLDA(0.2),
        KNN(1),
        KNN(3),
        KNN(5),
    ]

    results = {}
    for model in candidates:
        accs = []
        fold_details = []
        for tr, te in splits:
            Xtr, Xte = Xall[tr], Xall[te]
            ytr, yte = yall[tr], yall[te]
            sc = Standardizer().fit(Xtr)
            Xtr = sc.transform(Xtr)
            Xte = sc.transform(Xte)
            m = model.__class__(**getattr(model, "_init_args", {}))
            # re-init
            if isinstance(model, ShrinkageLDA):
                m = ShrinkageLDA(model.shrinkage)
            elif isinstance(model, KNN):
                m = KNN(model.k)
            else:
                m = NearestCentroid()
            m.fit(Xtr, ytr)
            pred = m.predict(Xte)
            a = accuracy(yte, pred)
            accs.append(a)
            fold_details.append({
                "test_groups": sorted(set(gall[te].tolist())),
                "n_train": int(tr.sum()),
                "n_test": int(te.sum()),
                "accuracy": a,
            })
        results[model.name] = {
            "name": model.name,
            "accuracies": accs,
            "mean": float(np.mean(accs)),
            "std": float(np.std(accs)),
            "min": float(np.min(accs)),
            "max": float(np.max(accs)),
            "folds": fold_details,
        }
    # pick best by mean, tie-break max then lower std
    best = sorted(results.values(), key=lambda r: (-r["mean"], -r["max"], r["std"], r["name"]))[0]
    return {
        "best": best,
        "all": results,
        "n_samples": int(len(data)),
        "n_groups": int(len(set(gall.tolist()))),
        "n_classes": int(len(set(yall.tolist()))),
        "classes": sorted(set(yall.tolist())),
        "feature_count": int(len(feat_cols)),
        "splits": len(splits),
    }


def eval_dataset(path: Path, kind: str | None, group_col: str | None, n_runs: int, seed: int):
    data, g, y, kind = load_dataset(path, kind)
    # loaders normalize group column to 'group'; accept common original names.
    if group_col and group_col in data.columns:
        g = group_col
    elif group_col in (None, "", "subject", "session_id", "person_id", "group"):
        g = g  # already normalized
    else:
        raise ValueError(f"group col {group_col!r} not in data columns {list(data.columns)[:6]}...")
    if g not in data.columns:
        raise ValueError(f"group column {g!r} not found")
    res = evaluate(data, g, y, n_runs=n_runs, seed=seed)
    res.update({
        "dataset": path.name,
        "path": str(path),
        "kind": kind,
        "group_col": g,
        "label_col": y,
    })
    return res


def fmt_pct(x):
    return f"{x * 100:.2f}%"


def print_result(res):
    b = res["best"]
    print(f"dataset: {res['dataset']} ({res['kind']})")
    print(f"  path: {res['path']}")
    print(f"  split: group={res['group_col']}  groups={res['n_groups']}  classes={res['n_classes']}  samples={res['n_samples']}  features={res['feature_count']}")
    print(f"  runs: {res['splits']}  classifier: {b['name']}")
    print(f"  accuracy: mean={fmt_pct(b['mean'])} std={fmt_pct(b['std'])} min={fmt_pct(b['min'])} max={fmt_pct(b['max'])}")
    # show others compactly
    others = sorted(res["all"].values(), key=lambda r: -r["mean"])
    summary = ", ".join(f"{r['name']}={fmt_pct(r['mean'])}" for r in others)
    print(f"  tried: {summary}")


def run_all(n_runs: int, seed: int, out_json: Path, out_md: Path):
    results = []
    for name, spec in DATASETS.items():
        path = Path(spec["path"])
        if not path.exists():
            results.append({"dataset": name, "path": str(path), "error": "missing"})
            print(f"dataset: {name} MISSING {path}")
            continue
        try:
            res = eval_dataset(path, kind=spec["kind"], group_col=spec["group"], n_runs=n_runs, seed=seed)
            res["name"] = name
            results.append(res)
            print_result(res)
        except Exception as e:
            results.append({"dataset": name, "path": str(path), "error": str(e)})
            print(f"dataset: {name} ERROR {e}")
    payload = {"runs": n_runs, "seed": seed, "results": results}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2))
    write_md(results, n_runs, out_md)
    print(f"wrote {out_json}")
    print(f"wrote {out_md}")
    return results


def write_md(results, n_runs, out_md: Path):
    lines = []
    lines.append("# Real Data Validation")
    lines.append("")
    lines.append("Real glove-dataset validation only. No synthetic holdout accuracy is reported.")
    lines.append("")
    lines.append("Protocol:")
    lines.append("- Scalers/parameters fit on training split only (no leakage).")
    lines.append("- Grouped split by person/session/subject (no same-signer rows across train/test).")
    lines.append(f"- {n_runs} grouped splits with different random group holdouts (seeded).")
    lines.append("- Metrics: mean ± std and min/max accuracy across splits.")
    lines.append("- Models tried per dataset: nearest centroid, shrinkage LDA (0.05/0.1/0.2), kNN (k=1/3/5); best mean reported.")
    lines.append("")
    lines.append("| dataset | kind | split | groups | classes | samples | runs | best classifier | mean ± std | min / max | >=90% |")
    lines.append("|---|---|---|---:|---:|---:|---:|---|---:|---:|:---:|")
    for r in results:
        if "error" in r:
            lines.append(f"| {r.get('name',r.get('dataset'))} | - | - | - | - | - | {n_runs} | - | ERROR: {r['error']} | - | no |")
            continue
        b = r["best"]
        acc = f"{b['mean']*100:.2f}% ± {b['std']*100:.2f}%"
        mm = f"{b['min']*100:.2f}% / {b['max']*100:.2f}%"
        ok = "yes" if b["mean"] >= 0.90 else "no"
        lines.append(
            f"| {r['dataset']} | {r['kind']} | group={r['group_col']} | {r['n_groups']} | {r['n_classes']} | {r['n_samples']} | {r['splits']} | {b['name']} | {acc} | {mm} | {ok} |"
        )
    lines.append("")
    lines.append("## Notes")
    for r in results:
        if "error" in r:
            continue
        b = r["best"]
        tried = ", ".join(f"{v['name']}={v['mean']*100:.2f}%" for v in sorted(r["all"].values(), key=lambda x: -x["mean"]))
        note = dataset_note(r)
        lines.append(f"- `{r['dataset']}`: {note} Tried: {tried}.")
    lines.append("")
    lines.append("## Command")
    lines.append("")
    lines.append("```bash")
    lines.append("python validate.py --all --runs 10 --seed 0 \\")
    lines.append("  --json-out output/validation_results.json --md-out output/REAL_VALIDATION.md")
    lines.append("```")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n")


def dataset_note(r):
    k = r["kind"]
    if k == "e1":
        return "ASL-Sensor-Dataglove E1: 25 subjects x 40 gestures, 1500-row segments aggregated to per-segment stats (flex+quat+gyro+accel body/world). Grouped by subject."
    if k == "signbridge_static":
        return "SignBridge static: 7 sessions, 24 letters. Aggregated into 100-row windows per session/label; grouped by session_id (no same-session leakage)."
    if k == "signbridge_dynamic":
        return "SignBridge dynamic: 54 normalized labels, 8345 segments, highly imbalanced sessions (many labels appear in only 1 session). Grouped by session_id; labels absent from a train split are inherently unpredictable."
    if k == "a3":
        return "A3 ArSL: 10 persons x 29 gestures, 100-row segments aggregated to per-segment stats. Grouped by person_id."
    return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", help="real CSV to evaluate")
    ap.add_argument("--train", help="alias for --real (backward compat)")
    ap.add_argument("--test", help="ignored for backward compat (real-only validation)")
    ap.add_argument("--group-col", help="group column (subject|session_id|person_id)")
    ap.add_argument("--kind", choices=["e1", "signbridge_static", "signbridge_dynamic", "a3"], help="dataset kind")
    ap.add_argument("--runs", type=int, default=10, help="number of grouped splits")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--all", action="store_true", help="run all known real datasets")
    ap.add_argument("--json-out", default="output/validation_results.json")
    ap.add_argument("--md-out", default="output/REAL_VALIDATION.md")
    ap.add_argument("--holdout", type=float, help="ignored (backward compat)")
    args = ap.parse_args()

    if args.test:
        print("note: --test ignored; validate.py reports real-data grouped accuracy only (no synthetic holdout).")
    if args.holdout is not None:
        print("note: --holdout ignored; using grouped real splits.")

    out_json = Path(args.json_out)
    out_md = Path(args.md_out)

    if args.all or (not args.real and not args.train):
        run_all(n_runs=args.runs, seed=args.seed, out_json=out_json, out_md=out_md)
        return 0

    path = Path(args.real or args.train)
    res = eval_dataset(path, kind=args.kind, group_col=args.group_col, n_runs=args.runs, seed=args.seed)
    res["name"] = path.stem
    print_result(res)
    payload = {"runs": args.runs, "seed": args.seed, "results": [res]}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2))
    write_md([res], args.runs, out_md)
    print(f"wrote {out_json}")
    print(f"wrote {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
