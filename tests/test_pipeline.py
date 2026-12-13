"""Self-test of the pure math pipeline (no camera / no MediaPipe needed).

Builds synthetic hand landmarks for an open -> closed finger trajectory and runs
the full user pipeline: curl -> hand frame -> quaternion -> sensors -> resample ->
A3 dataframe. Verifies shapes, ranges and normalisation.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import core, export, sensors  # noqa: E402
from src.extract import FrameFeatures, MultiHandFeatures  # noqa: E402


def make_hand(curl: float, wrist_rot: np.ndarray) -> np.ndarray:
    """21 landmark points (pixel-ish). curl in 0..1 bends every finger."""
    pts = np.zeros((21, 3))
    pts[core.WRIST] = [0, 0, 0]
    # base offsets across the palm (x), fingers extend along +y
    base_x = {
        "F0": -0.15, "F1": -0.05, "F2": 0.05, "F3": 0.15, "F4": 0.25,
    }
    # (base, mid, tip, tip, dip) index groups
    groups = {
        "F0": (core.THUMB_CMC, core.THUMB_MCP, core.THUMB_IP, core.THUMB_TIP),
        "F1": (core.INDEX_MCP, core.INDEX_PIP, core.INDEX_DIP, core.INDEX_TIP),
        "F2": (core.MIDDLE_MCP, core.MIDDLE_PIP, core.MIDDLE_DIP, core.MIDDLE_TIP),
        "F3": (core.RING_MCP, core.RING_PIP, core.RING_DIP, core.RING_TIP),
        "F4": (core.PINKY_MCP, core.PINKY_PIP, core.PINKY_DIP, core.PINKY_TIP),
    }
    for name, (b, m, d, t) in groups.items():
        x = base_x[name]
        pts[b] = [x, 0.30, 0.0]
        # bend: as curl grows, distal points fold toward the palm (-y)
        pts[m] = [x, 0.30 + 0.25 * (1 - 0.4 * curl), 0.0]
        pts[d] = [x, 0.30 + 0.40 * (1 - 0.8 * curl), 0.0]
        pts[t] = [x, 0.30 + 0.50 * (1 - 1.0 * curl), 0.0]
    # thumb tip moves toward index tip when "curled" for the touch test
    pts[core.THUMB_TIP] = pts[core.THUMB_TIP] + np.array([0.20, 0.0, 0.0])
    return pts @ wrist_rot.T


def build_feature_track(n=60):
    from scipy.spatial.transform import Rotation

    quats, flex, touch, times = [], [], [], []
    for i in range(n):
        u = i / (n - 1)
        curl = float(np.sin(u * np.pi))  # open -> closed -> open
        # slowly rotate wrist
        R = Rotation.from_euler("xyz", [20 * u, 10 * u, 30 * u], degrees=True).as_matrix()
        pts = make_hand(curl, R)
        Rf = core.hand_frame(pts)
        quats.append(core.quat_from_matrix(Rf))
        flex.append([
            min(1.0, core.curl_angle_deg(pts, core.FINGER_JOINTS[f]) / core.MAX_CURL_DEG)
            for f in core.FLEX_ORDER
        ])
        touch.append([core.touch_from_distance(pts, core.INDEX_TIP),
                      core.touch_from_distance(pts, core.MIDDLE_TIP)])
        times.append(i / 30.0)
    return FrameFeatures(
        quats=np.array(quats), flex_norm=np.array(flex), touch=np.array(touch, float),
        times=np.array(times), fps=30.0, valid=np.ones(n, bool),
    )


def main() -> int:
    calib = core.Calibration.load(ROOT / "calibration/a3_stats.json")
    feat = build_feature_track(60)
    sens = sensors.features_to_sensors(feat, calib, seed=0)
    sens = sensors.resample_sensors(sens, 100)
    df = export.build_dataframe(sens, calib, label="alef", person_id=0, gesture_id=0)

    assert list(df.columns) == core.A3_COLUMNS, "column mismatch"
    assert len(df) == 100, f"expected 100 rows, got {len(df)}"
    assert df["Gesture_label"].iloc[0] == "alef"
    assert df["Output"].iloc[0] == calib.output_map["alef"]

    for f in core.A3_FLEX:
        lo, hi = calib.rng(f)
        assert df[f].between(lo - 1e-6, hi + 1e-6).all(), f"{f} out of range"
        n = df[f"{f}_norm"]
        assert n.between(0, 1).all(), f"{f}_norm out of [0,1]"

    for a in core.A3_ACCEL:
        assert np.isfinite(df[a]).all(), f"{a} not finite"
    # With ONE fixed mounting rotation (not per-clip fitting) gravity magnitude
    # must stay ~9.81 even if an individual axis leaves the real dataset range.
    accel_mag = np.linalg.norm(df[core.A3_ACCEL].to_numpy(float), axis=1)
    assert accel_mag.min() > 8.0 and accel_mag.max() < 12.0, "gravity magnitude not preserved"

    for g in core.A3_GYRO:
        assert np.isfinite(df[g]).all(), f"{g} not finite"

    assert set(np.unique(df["Index_Touch"])) <= {0, 1}
    assert set(np.unique(df["Middle_Touch"])) <= {0, 1}

    print("PASS: single-hand pipeline OK")
    print(f"  rows={len(df)} cols={len(df.columns)}")
    print("  flex F0 range:", float(df.F0.min()), "->", float(df.F0.max()))
    print("  accel mean:", [round(float(df[a].mean()), 2) for a in core.A3_ACCEL])
    print("  gyro std  :", [round(float(df[g].std()), 3) for g in core.A3_GYRO])
    print("  touch sums:", int(df.Index_Touch.sum()), int(df.Middle_Touch.sum()))

    _test_dual(calib)
    return 0


def _test_dual(calib) -> None:
    right = build_feature_track(50)
    left = build_feature_track(50)
    multi = MultiHandFeatures(
        hands={"Right": right, "Left": left}, times=right.times,
        fps=30.0, detected={"Right": 50, "Left": 50},
    )
    sens = sensors.features_to_sensors_dual(multi, calib, seed=7)
    for name in core.DUAL_COLUMNS[5:]:
        assert name in sens, f"missing dual channel {name}"

    df = export.build_dual_dataframe(sens, multi.times, label="good morning")
    assert list(df.columns) == core.DUAL_COLUMNS, "dual column mismatch"
    assert len(df) == 50, f"expected 50 native rows, got {len(df)}"
    assert len(core.DUAL_FLEX) == 10, "expected 10 flex channels"
    assert len(core.DUAL_ACCEL) == 6 and len(core.DUAL_GYRO) == 6, "expected 2 IMUs"
    for c in core.DUAL_FLEX + core.DUAL_ACCEL + core.DUAL_GYRO:
        assert np.isfinite(df[c]).all(), f"{c} not finite"
    assert df["R_present"].all() and df["L_present"].all()

    # one hand entirely absent -> zeros + presence 0
    absent = FrameFeatures(
        quats=np.full((50, 4), np.nan), flex_norm=np.full((50, 5), np.nan),
        touch=np.full((50, 2), np.nan), times=right.times, fps=30.0,
        valid=np.zeros(50, bool), meta={"side": "Left"},
    )
    multi2 = MultiHandFeatures(hands={"Right": right, "Left": absent},
                               times=right.times, fps=30.0,
                               detected={"Right": 50, "Left": 0})
    sens2 = sensors.features_to_sensors_dual(multi2, calib)
    assert int(np.sum(sens2["L_present"])) == 0, "absent hand should have presence 0"
    assert np.allclose(sens2["L_F0"], 0.0), "absent hand channels should be zero"

    # resample a variable-length clip to a fixed size
    res = sensors.resample_sensors(sens, 30)
    times = export.resample_times(multi.times, 30)
    df2 = export.build_dual_dataframe(res, times, label="hi")
    assert len(df2) == 30, f"expected 30 resampled rows, got {len(df2)}"
    assert int(df2["R_present"].sum()) == 30

    print("PASS: dual-hand pipeline OK")
    print(f"  rows={len(df)} cols={len(df.columns)}  flex=10  imu=2  touch=4")
    print("  R_flex F0 range:", round(float(df.R_F0.min()), 1), "->", round(float(df.R_F0.max()), 1))
    print("  absent-hand presence:", int(np.sum(sens2["L_present"])))
    print("  resampled rows:", len(df2))


if __name__ == "__main__":
    raise SystemExit(main())
