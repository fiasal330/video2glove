"""Turn per-frame hand geometry into A3-style glove sensor signals."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from . import core
from .extract import FrameFeatures, MultiHandFeatures, interpolate_missing


def _rotations(quats: np.ndarray) -> Rotation:
    # quats are w, x, y, z -> scipy wants x, y, z, w
    return Rotation.from_quat(quats[:, [1, 2, 3, 0]])


def _match_channel(x: np.ndarray, real_mean: float, real_std: float,
                   alpha: float, lo: float | None = None, hi: float | None = None) -> np.ndarray:
    """Blend a channel toward the real label's mean/std (alpha=0 off, 1 full)."""
    if alpha <= 0:
        return x
    m_s = float(np.mean(x))
    s_s = float(np.std(x))
    if s_s > 1e-6 and real_std > 1e-9:
        y = real_mean + (real_std / s_s) * (x - m_s)
    else:
        y = x + (real_mean - m_s)
    out = (1.0 - alpha) * x + alpha * y
    if lo is not None and hi is not None:
        out = np.clip(out, lo, hi)
    return out


def features_to_sensors(
    feat: FrameFeatures,
    calib: core.Calibration,
    flex_invert: bool = False,
    gyro_gain: float = 1.0,
    seed: int | None = 0,
    label: str | None = None,
    match_alpha: float = 0.0,
    linear_gain: float | None = None,
) -> dict[str, np.ndarray]:
    """Return dict of A3 channel arrays, one value per frame.

    match_alpha > 0 blends each channel toward the statistics of `label` as
    recorded in the real dataset, so synthetic clips mimic that letter.
    """
    T = feat.quats.shape[0]
    rng = np.random.default_rng(seed)

    # --- flex -------------------------------------------------------------
    flex = core.map_flex(feat.flex_norm, calib, invert=flex_invert)  # (T,5)

    # --- orientation (low-pass filtered before differentiating) ----------
    quats = feat.quats
    if T >= 5 and np.isfinite(quats).all():
        quats = core.smooth_quats(quats)
    rots = _rotations(quats)
    R = rots.as_matrix()                      # (T,3,3) body -> camera/world

    # --- accelerometer: gravity + optional linear motion -----------------
    accel = np.array([core.gravity_accel(R[t]) for t in range(T)])  # (T,3)
    gain = calib.linear_accel_gain if linear_gain is None else float(linear_gain)
    if gain > 0 and feat.wrist is not None:
        wrist = np.asarray(feat.wrist, dtype=float)
        if T >= 3 and np.isfinite(wrist).all():
            a_world = core.linear_accel_world(wrist, feat.times)
            a_body = np.einsum("tji,tj->ti", R, a_world)  # R^T @ a_world
            accel = accel + gain * a_body
    # ONE fixed mounting rotation (NOT re-fit per clip)
    accel = core.align_accel_fixed(accel, calib)

    # --- gyroscope: true body angular velocity, ONE fixed gain -----------
    gyro = np.zeros((T, 3))
    for t in range(1, T):
        dt = feat.times[t] - feat.times[t - 1]
        gyro[t] = core.angular_velocity_body(R[t - 1], R[t], dt)
    if T > 1:
        gyro[0] = gyro[1]

    # Detect a held pose: if orientation barely changes, the tiny frame-to-frame
    # motion is landmark jitter, not real rotation -> use the real noise floor.
    static = T < 5
    if T >= 5:
        try:
            mean_rot = rots.mean()
            disp = np.degrees((rots.inv() * mean_rot).magnitude())
            static = float(np.percentile(disp, 95)) < 8.0
        except Exception:
            static = False

    if static:
        for i, name in enumerate(core.A3_GYRO):
            gyro[:, i] = rng.normal(0.0, calib.gyro_std(name), size=T)
    else:
        gyro *= gyro_gain * calib.gyro_gain_fixed

    # --- contacts ---------------------------------------------------------
    touch = (feat.touch >= 0.5).astype(int)

    # --- optional per-label distribution matching -------------------------
    per_label = calib.data.get("per_label", {})
    if label is not None and match_alpha > 0 and label in per_label:
        stats = per_label[label]
        for i, name in enumerate(core.A3_FLEX):
            lo, hi = calib.rng(name)
            flex[:, i] = _match_channel(flex[:, i], stats[name]["mean"], stats[name]["std"],
                                        match_alpha, lo, hi)
        for i, name in enumerate(core.A3_ACCEL):
            lo, hi = calib.rng(name)
            accel[:, i] = _match_channel(accel[:, i], stats[name]["mean"], stats[name]["std"],
                                         match_alpha, lo, hi)
        for i, name in enumerate(core.A3_GYRO):
            gyro[:, i] = _match_channel(gyro[:, i], stats[name]["mean"], stats[name]["std"],
                                        match_alpha)
        for i, name in enumerate(("Index_Touch", "Middle_Touch")):
            target = int(round(stats[name]["mean"]))
            mixed = (1.0 - match_alpha) * touch[:, i] + match_alpha * target
            touch[:, i] = (mixed >= 0.5).astype(int)

    return {
        "F0": flex[:, 0], "F1": flex[:, 1], "F2": flex[:, 2],
        "F3": flex[:, 3], "F4": flex[:, 4],
        "Accel_x": accel[:, 0], "Accel_y": accel[:, 1], "Accel_z": accel[:, 2],
        "Gyro_x": gyro[:, 0], "Gyro_y": gyro[:, 1], "Gyro_z": gyro[:, 2],
        "Index_Touch": touch[:, 0], "Middle_Touch": touch[:, 1],
    }


def features_to_sensors_dual(
    multi: MultiHandFeatures,
    calib: core.Calibration,
    flex_invert: bool = False,
    gyro_gain: float = 1.0,
    seed: int | None = 0,
    label: str | None = None,
    match_alpha: float = 0.0,
    linear_gain: float | None = None,
) -> dict[str, np.ndarray]:
    """Build 10 flex + 2 IMU + 4 touch channels, prefixed R_ / L_.

    Each hand is calibrated with the same 5-flex reference (the glove hardware is
    assumed identical on both hands). Frames where a hand is absent keep their
    interpolated values but `X_present` is 0 so a loader can mask them.
    """
    T = len(multi.times)
    out: dict[str, np.ndarray] = {}

    for si, side in enumerate(core.HAND_SIDES):
        p = core.HAND_PREFIX[side]
        feat = multi.hands.get(side)
        present = feat.valid.astype(int) if feat is not None else np.zeros(T, dtype=int)

        if feat is None or present.sum() == 0:
            for i in range(5):
                out[f"{p}_F{i}"] = np.zeros(T)
            for a in "xyz":
                out[f"{p}_Accel_{a}"] = np.zeros(T)
                out[f"{p}_Gyro_{a}"] = np.zeros(T)
            out[f"{p}_Index_Touch"] = np.zeros(T, dtype=int)
            out[f"{p}_Middle_Touch"] = np.zeros(T, dtype=int)
            out[f"{p}_present"] = np.zeros(T, dtype=int)
            continue

        feat_i = interpolate_missing(feat)
        s_seed = None if seed is None else seed + 1000 * (si + 1)
        sens = features_to_sensors(
            feat_i, calib, flex_invert=flex_invert, gyro_gain=gyro_gain,
            seed=s_seed, label=label, match_alpha=match_alpha,
            linear_gain=linear_gain,
        )
        for i in range(5):
            out[f"{p}_F{i}"] = sens[f"F{i}"]
        for a in "xyz":
            out[f"{p}_Accel_{a}"] = sens[f"Accel_{a}"]
            out[f"{p}_Gyro_{a}"] = sens[f"Gyro_{a}"]
        out[f"{p}_Index_Touch"] = sens["Index_Touch"]
        out[f"{p}_Middle_Touch"] = sens["Middle_Touch"]
        out[f"{p}_present"] = present

    return out


def resample_sensors(sensors: dict[str, np.ndarray], n_frames: int) -> dict[str, np.ndarray]:
    """Resample every channel to n_frames."""
    keys = list(sensors)
    mat = np.column_stack([sensors[k] for k in keys]).astype(float)
    mat = core.resample(mat, n_frames)
    return {k: mat[:, i] for i, k in enumerate(keys)}
