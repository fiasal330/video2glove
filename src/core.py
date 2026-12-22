"""Core constants and math helpers for video -> glove sensor generation."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# MediaPipe Hands landmark indices (21 points)
# ---------------------------------------------------------------------------
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

# finger -> (base, mid, tip) used to measure curl (legacy 1-angle form)
FINGER_JOINTS = {
    "F0": (THUMB_CMC, THUMB_MCP, THUMB_TIP),
    "F1": (INDEX_MCP, INDEX_PIP, INDEX_TIP),
    "F2": (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP),
    "F3": (RING_MCP, RING_PIP, RING_TIP),
    "F4": (PINKY_MCP, PINKY_PIP, PINKY_TIP),
}
# Multi-joint chains for curl: average 2-3 segment bends per finger.
FINGER_CHAINS = {
    "F0": (THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP),      # CMC-MCP-IP + MCP-IP-TIP (+ proxy)
    "F1": (INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP),
    "F2": (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP),
    "F3": (RING_MCP, RING_PIP, RING_DIP, RING_TIP),
    "F4": (PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP),
}
FLEX_ORDER = ["F0", "F1", "F2", "F3", "F4"]

# ---------------------------------------------------------------------------
# A3 (ArSL GP-Codes) output schema
# ---------------------------------------------------------------------------
A3_COLUMNS = [
    "Gesture_id", "person_id", "Count_signals", "TimeStamp", "Gesture_label",
    "F0", "F1", "F2", "F3", "F4",
    "Accel_x", "Accel_y", "Accel_z",
    "Gyro_x", "Gyro_y", "Gyro_z",
    "Index_Touch", "Middle_Touch", "Output",
    "F0_norm", "F1_norm", "F2_norm", "F3_norm", "F4_norm",
    "norm_ax", "norm_ay", "norm_az",
]
A3_FLEX = ["F0", "F1", "F2", "F3", "F4"]
A3_ACCEL = ["Accel_x", "Accel_y", "Accel_z"]
A3_GYRO = ["Gyro_x", "Gyro_y", "Gyro_z"]
A3_NORM_OF = {
    "F0": "F0_norm", "F1": "F1_norm", "F2": "F2_norm", "F3": "F3_norm", "F4": "F4_norm",
    "Accel_x": "norm_ax", "Accel_y": "norm_ay", "Accel_z": "norm_az",
}

# ---------------------------------------------------------------------------
# Dual-hand schema: 10 flex + 2 IMU (accel+gyro per hand) + 2 touch/hand
# ---------------------------------------------------------------------------
HAND_SIDES = ["Right", "Left"]
HAND_PREFIX = {"Right": "R", "Left": "L"}

DUAL_FLEX = [f"{HAND_PREFIX[s]}_F{i}" for s in HAND_SIDES for i in range(5)]
DUAL_ACCEL = [f"{HAND_PREFIX[s]}_Accel_{a}" for s in HAND_SIDES for a in "xyz"]
DUAL_GYRO = [f"{HAND_PREFIX[s]}_Gyro_{a}" for s in HAND_SIDES for a in "xyz"]
DUAL_TOUCH = [f"{HAND_PREFIX[s]}_{t}" for s in HAND_SIDES
              for t in ("Index_Touch", "Middle_Touch")]
DUAL_PRESENT = [f"{HAND_PREFIX[s]}_present" for s in HAND_SIDES]
DUAL_HEAD = ["sample_id", "person_id", "frame", "time_s", "label"]
DUAL_COLUMNS = DUAL_HEAD + DUAL_FLEX + DUAL_ACCEL + DUAL_GYRO + DUAL_TOUCH + DUAL_PRESENT

# max curl angle (deg) used to normalise a finger bend to 0..1
MAX_CURL_DEG = 170.0
GRAVITY = 9.81
PALM_METERS = 0.09  # typical adult palm width, for scale-invariant wrist motion


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------
class Calibration:
    """Holds real reference statistics and maps synthetic channels onto them."""

    def __init__(self, data: dict):
        self.data = data
        self.ch = data["channels"]

    @classmethod
    def load(cls, path: str | Path) -> "Calibration":
        with open(path, "r", encoding="utf-8") as fh:
            return cls(json.load(fh))

    def rng(self, name: str) -> tuple[float, float]:
        c = self.ch[name]
        return float(c["min"]), float(c["max"])

    def flex_range(self, name: str) -> tuple[float, float]:
        return self.rng(name)

    def gyro_std(self, name: str) -> float:
        return float(self.ch[name]["std"])

    @property
    def accel_mean(self) -> np.ndarray:
        return np.array(self.data["accel_mean"], dtype=float)

    @property
    def output_map(self) -> dict:
        return self.data.get("output_map", {})

    @property
    def gyro_gain_fixed(self) -> float:
        # One fixed gain for all clips (keeps fast/slow signs different).
        return float(self.data.get("gyro_gain_fixed", 1.0))

    @property
    def accel_align_quat(self):
        # Fixed rotation (w,x,y,z) calibrated once; None = identity.
        q = self.data.get("accel_align_quat")
        return None if q is None else np.array(q, dtype=float)

    @property
    def linear_accel_gain(self) -> float:
        # Small gain for motion accel added on top of gravity (noisy estimate).
        return float(self.data.get("linear_accel_gain", 0.15))

    def flex_curve(self, name: str):
        # Optional polynomial coeffs (np.polyval order) mapping curl_norm->flex.
        curves = self.data.get("flex_curves", {})
        c = curves.get(name)
        return None if c is None else np.array(c, dtype=float)


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.zeros_like(v)


def angle_between(a: np.ndarray, b: np.ndarray) -> float:
    a, b = _unit(a), _unit(b)
    return math.degrees(math.acos(float(np.clip(np.dot(a, b), -1.0, 1.0))))


def curl_angle_deg(points: np.ndarray, joints: tuple[int, int, int]) -> float:
    """Joint curl: angle between (mid-base) and (tip-mid). 0 = straight."""
    base, mid, tip = joints
    v1 = points[mid] - points[base]
    v2 = points[tip] - points[mid]
    return angle_between(v1, v2)


def _three_point_angle(points: np.ndarray, a: int, b: int, c: int) -> float:
    """Bend at joint b between segments a->b and b->c (0 = straight)."""
    return angle_between(points[b] - points[a], points[c] - points[b])


def finger_curl_deg(points: np.ndarray, chain: tuple[int, int, int, int], name: str = "") -> float:
    """Average multi-joint curl (deg) over a 4-landmark finger chain.

    Fingers: mean of bend at PIP (MCP,PIP,TIP) and DIP (PIP,DIP,TIP).
    Thumb: mean of (CMC,MCP,IP), (MCP,IP,TIP) and a CMC,MCP,TIP proxy.
    """
    a, b, c, d = chain
    if name == "F0":
        bends = [
            _three_point_angle(points, a, b, c),
            _three_point_angle(points, b, c, d),
            _three_point_angle(points, a, b, d),
        ]
    else:
        bends = [
            _three_point_angle(points, a, b, d),
            _three_point_angle(points, b, c, d),
        ]
    return float(np.mean(bends))


def finger_curl_norm(points: np.ndarray, name: str) -> float:
    """Normalised 0..1 multi-joint curl for one finger."""
    return float(np.clip(finger_curl_deg(points, FINGER_CHAINS[name], name) / MAX_CURL_DEG,
                         0.0, 1.0))


def hand_frame(points: np.ndarray, side: str | None = None) -> np.ndarray:
    """Build an orthonormal body->camera rotation matrix from landmarks.

    points: (21, 3) array in a consistent (pixel-like) space.
    side: "Right"/"Left" (MediaPipe label). Left hands are mirrored so
    equivalent poses yield consistent body axes and gravity projection.
    Returns R (3x3) whose columns are the body axes expressed in camera space.
    """
    origin = points[WRIST]
    vx = points[INDEX_MCP] - origin          # points toward index finger
    vy = points[PINKY_MCP] - origin          # points toward pinky
    x_hat = _unit(vx)
    z_hat = _unit(np.cross(vx, vy))          # palm normal
    if side == "Left":
        z_hat = -z_hat
    y_hat = _unit(np.cross(z_hat, x_hat))
    z_hat = _unit(np.cross(x_hat, y_hat))    # re-orthogonalise
    return np.column_stack([x_hat, y_hat, z_hat])


def quat_from_matrix(R: np.ndarray) -> tuple[float, float, float, float]:
    """Rotation matrix -> (w, x, y, z)."""
    from scipy.spatial.transform import Rotation

    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return w, x, y, z


def angular_velocity_body(R_prev: np.ndarray, R_cur: np.ndarray, dt: float) -> np.ndarray:
    """Body-frame angular velocity (deg/s) between two orientations."""
    from scipy.spatial.transform import Rotation

    r_prev = Rotation.from_matrix(R_prev)
    r_cur = Rotation.from_matrix(R_cur)
    # small body-frame increment: R_prev^T * R_cur
    rotvec = (r_prev.inv() * r_cur).as_rotvec()  # radians, body frame
    if dt <= 1e-9:
        return np.zeros(3)
    return np.degrees(rotvec) / dt


def palm_size(points: np.ndarray) -> float:
    """Reference length of the hand, used to normalise distances."""
    return float(np.linalg.norm(points[INDEX_MCP] - points[PINKY_MCP]) + 1e-9)


def touch_from_distance(points: np.ndarray, finger_tip: int, threshold: float = 0.45) -> int:
    """1 if thumb tip touches the given finger tip (distance relative to palm)."""
    d = np.linalg.norm(points[THUMB_TIP] - points[finger_tip]) / palm_size(points)
    return int(d < threshold)


# ---------------------------------------------------------------------------
# Calibration transforms
# ---------------------------------------------------------------------------
def map_flex(curl_norm: np.ndarray, calib: Calibration, invert: bool = False,
             lo_q: float = 0.0, hi_q: float = 1.0) -> np.ndarray:
    """curl_norm (N,5) in 0..1 -> raw flex values per finger.

    Default is linear to the real min/max. If calibration provides a fitted
    polynomial curve per finger (from real glove samples), use it instead to
    capture non-linear sensor response.
    """
    out = np.empty_like(curl_norm, dtype=float)
    for i, name in enumerate(FLEX_ORDER):
        lo, hi = calib.flex_range(name)
        t = curl_norm[:, i]
        if invert:
            t = 1.0 - t
        curve = calib.flex_curve(name)
        if curve is not None:
            out[:, i] = np.clip(np.polyval(curve, t), lo, hi)
        else:
            out[:, i] = lo + t * (hi - lo)
    return out


def gravity_accel(R: np.ndarray) -> np.ndarray:
    """Gravity projected into the hand frame (m/s^2), magnitude ~9.81."""
    g_world = np.array([0.0, 0.0, -GRAVITY])
    return R.T @ g_world


def align_accel_fixed(accel: np.ndarray, calib: Calibration) -> np.ndarray:
    """Apply ONE fixed mounting rotation (calibrated from static poses).

    This preserves per-clip motion differences. If no fixed rotation is
    calibrated, return unchanged (identity) rather than per-clip fitting.
    """
    q = calib.accel_align_quat
    if q is None:
        return accel
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat(q[[1, 2, 3, 0]]).apply(accel)


def linear_accel_world(wrist: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Estimate hand linear acceleration (m/s^2) from wrist position.

    wrist: (T,3) position in a normalized camera/world space (meters-ish).
    Smoothed, then second-differenced. Noisy, so callers apply a small gain.
    """
    T = len(times)
    if T < 3 or wrist is None:
        return np.zeros((max(T, 0), 3), dtype=float)
    pos = smooth_series(np.asarray(wrist, dtype=float), window=7, poly=2)
    vel = np.gradient(pos, times, axis=0, edge_order=1)
    acc = np.gradient(vel, times, axis=0, edge_order=1)
    # clamp extreme spikes from landmark jitter
    acc = np.clip(acc, -15.0, 15.0)
    return np.nan_to_num(acc, nan=0.0, posinf=0.0, neginf=0.0)


def smooth_series(x: np.ndarray, window: int = 7, poly: int = 2) -> np.ndarray:
    """Low-pass filter a (T,D) series (Savitzky–Golay when possible)."""
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    T = len(x)
    if T < 5:
        return x
    try:
        from scipy.signal import savgol_filter
        w = min(window, T if T % 2 == 1 else T - 1)
        if w < 5:
            w = 5 if T >= 5 else (T if T % 2 == 1 else T - 1)
        if w >= 3 and w <= T:
            p = min(poly, w - 2)
            return savgol_filter(x, window_length=w, polyorder=p, axis=0, mode="interp")
    except Exception:
        pass
    # fallback: simple moving average
    w = min(5, T)
    k = np.ones(w) / w
    out = x.copy()
    for d in range(x.shape[1]):
        out[:, d] = np.convolve(x[:, d], k, mode="same")
    return out


def smooth_quats(quats: np.ndarray) -> np.ndarray:
    """Low-pass filter quaternions (w,x,y,z) and renormalize; keeps sign continuity."""
    q = np.asarray(quats, dtype=float).copy()
    # fix sign flips
    for t in range(1, len(q)):
        if np.dot(q[t - 1], q[t]) < 0:
            q[t] = -q[t]
    q = smooth_series(q, window=7, poly=2)
    n = np.linalg.norm(q, axis=1, keepdims=True)
    n[n < 1e-9] = 1.0
    return q / n


def resample(features: np.ndarray, n_frames: int) -> np.ndarray:
    """Linearly resample (T, D) to (n_frames, D)."""
    t = features.shape[0]
    if t == 0:
        raise ValueError("no feature frames to resample")
    if t == n_frames:
        return features.copy()
    src = np.linspace(0.0, 1.0, t)
    dst = np.linspace(0.0, 1.0, n_frames)
    out = np.empty((n_frames, features.shape[1]), dtype=float)
    for d in range(features.shape[1]):
        out[:, d] = np.interp(dst, src, features[:, d])
    return out


def minmax_norm(values: np.ndarray, lo: float, hi: float) -> np.ndarray:
    if hi - lo < 1e-9:
        return np.zeros_like(values)
    return np.clip((values - lo) / (hi - lo), 0.0, 1.0)
