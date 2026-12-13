"""Video -> per-frame hand features using MediaPipe Hands.

Supports one or two hands. For the dual-hand pipeline each side (Right/Left)
gets its own FrameFeatures; frames where a side is absent are NaN and flagged.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import core


@dataclass
class FrameFeatures:
    """Per-frame geometric features extracted from a video (one hand)."""

    quats: np.ndarray            # (T, 4) w, x, y, z  (NaN when no hand)
    flex_norm: np.ndarray        # (T, 5) 0..1 finger curl
    touch: np.ndarray            # (T, 2) index/middle contact, NaN when missing
    times: np.ndarray            # (T,) seconds
    fps: float
    valid: np.ndarray            # (T,) hand detected
    wrist: np.ndarray | None = None  # (T,3) wrist position in meters-ish (for motion)
    meta: dict = field(default_factory=dict)


@dataclass
class MultiHandFeatures:
    """Per-side features for up to two hands, sharing one timeline."""

    hands: dict[str, FrameFeatures]   # keys among core.HAND_SIDES
    times: np.ndarray
    fps: float
    detected: dict[str, int]
    meta: dict = field(default_factory=dict)


def _detections_by_label(result, use_world: bool = False) -> dict[str, object]:
    """Assign detected hands to the canonical Right/Left slots.

    MediaPipe normally labels each hand, but occasionally returns duplicates
    (e.g. both 'Left') or 'Unknown'. We first honour real labels, then fill any
    missing slot with the most confident leftover detection.
    """
    source = getattr(result, "multi_hand_world_landmarks", None) if use_world else result.multi_hand_landmarks
    if not source:
        return {}
    handedness = result.multi_handedness or []
    items: list[tuple[str, float, object]] = []
    for i, lms in enumerate(source):
        label, score = "Unknown", 0.0
        if i < len(handedness):
            cls = handedness[i].classification[0]
            label, score = cls.label, float(cls.score)
        items.append((label, score, lms))

    out: dict[str, object] = {}
    used: set[int] = set()
    for side in core.HAND_SIDES:
        candidates = [(s, i) for i, (lab, s, _) in enumerate(items) if lab == side]
        if candidates:
            _, idx = max(candidates)
            out[side] = items[idx][2]
            used.add(idx)
    for side in core.HAND_SIDES:
        if side in out:
            continue
        leftovers = [(s, i) for i, (_, s, _) in enumerate(items) if i not in used]
        if leftovers:
            _, idx = max(leftovers)
            out[side] = items[idx][2]
            used.add(idx)
    return out


def _iter_frames(source, seconds: float | None):
    """Yield (index, timestamp_s, bgr_frame, fps). Handles file or webcam."""
    import cv2

    is_cam = isinstance(source, int) or (isinstance(source, str) and source.isdigit())
    cap = cv2.VideoCapture(int(source) if is_cam else source)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video source: {source!r}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if fps <= 1 or fps > 240:
        fps = 30.0
    idx = 0
    start = None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = idx / fps
            if start is None:
                start = t
            yield idx, t - start, frame, fps
            idx += 1
            if seconds is not None and (t - start) >= seconds:
                break
    finally:
        cap.release()


def _features_from_landmarks(lms, w: int, h: int, world_lms=None):
    """Return (quat4, flex5, touch2, wrist3) for one MediaPipe hand.

    Orientation and finger geometry use metric *world* landmarks when available
    (less perspective/depth noise); curling/touch fall back to image landmarks.
    The wrist is returned in palm-length-normalised meters for motion estimation.
    """
    img = np.array([[p.x * w, p.y * h, p.z * w] for p in lms.landmark], dtype=float)
    pts = img
    if world_lms is not None and getattr(world_lms, "landmark", None):
        wpts = np.array([[p.x, p.y, p.z] for p in world_lms.landmark], dtype=float)
        if np.isfinite(wpts).all():
            pts = wpts
    R = core.hand_frame(pts)
    quat = list(core.quat_from_matrix(R))
    curls = [
        np.clip(core.curl_angle_deg(pts, core.FINGER_JOINTS[name]) / core.MAX_CURL_DEG, 0.0, 1.0)
        for name in core.FLEX_ORDER
    ]
    touch = [
        core.touch_from_distance(pts, core.INDEX_TIP),
        core.touch_from_distance(pts, core.MIDDLE_TIP),
    ]
    # wrist in scale-invariant meters using image palmsize (pixels) -> ~0.09 m palm
    scale = core.PALM_METERS / core.palm_size(img)
    wrist = img[core.WRIST] * scale
    return quat, curls, touch, wrist


def extract_hands(
    source,
    sides: tuple[str, ...] = ("Right", "Left"),
    model_complexity: int = 1,
    min_detection_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
    seconds: float | None = None,
    overlay_path: str | None = None,
) -> MultiHandFeatures:
    """Extract features for each requested side from a video/webcam."""
    import cv2
    import mediapipe as mp

    hands = mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=model_complexity,
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
    )
    draw = mp.solutions.drawing_utils
    styles = mp.solutions.drawing_styles

    data = {s: {"quats": [], "flex": [], "touch": [], "valid": [], "wrist": []} for s in sides}
    times: list[float] = []
    seen: dict[str, int] = {s: 0 for s in sides}
    writer = None
    fps_used = 30.0
    h = w = 0

    try:
        for idx, t, frame, fps in _iter_frames(source, seconds):
            fps_used = fps
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)
            found = _detections_by_label(result)

            world_map = {}
            if getattr(result, "multi_hand_world_landmarks", None):
                world_map = _detections_by_label(result, use_world=True)
            for side in sides:
                lms = found.get(side)
                if lms is None:
                    data[side]["quats"].append([np.nan] * 4)
                    data[side]["flex"].append([np.nan] * 5)
                    data[side]["touch"].append([np.nan] * 2)
                    data[side]["valid"].append(False)
                    data[side]["wrist"].append([np.nan] * 3)
                else:
                    seen[side] += 1
                    quat, curls, touch, wrist = _features_from_landmarks(
                        lms, w, h, world_lms=world_map.get(side))
                    data[side]["quats"].append(quat)
                    data[side]["flex"].append(curls)
                    data[side]["touch"].append(touch)
                    data[side]["wrist"].append(wrist)
                    data[side]["valid"].append(True)
                    if overlay_path:
                        draw.draw_landmarks(
                            frame, lms, mp.solutions.hands.HAND_CONNECTIONS,
                            styles.get_default_hand_landmarks_style(),
                            styles.get_default_hand_connections_style(),
                        )

                if overlay_path and lms is not None:
                    wx = int(lms.landmark[0].x * w)
                    wy = int(lms.landmark[0].y * h)
                    cv2.putText(frame, side[0], (wx, wy), cv2.FONT_HERSHEY_SIMPLEX,
                                0.9, (0, 255, 0), 2)

            if overlay_path:
                if writer is None:
                    writer = cv2.VideoWriter(
                        overlay_path, cv2.VideoWriter_fourcc(*"mp4v"), max(fps, 1.0), (w, h))
                writer.write(frame)
            times.append(t)
    finally:
        hands.close()
        if writer is not None:
            writer.release()

    times_arr = np.array(times, dtype=float)
    per_hand: dict[str, FrameFeatures] = {}
    for side in sides:
        d = data[side]
        per_hand[side] = FrameFeatures(
            quats=np.array(d["quats"], dtype=float).reshape(-1, 4),
            flex_norm=np.array(d["flex"], dtype=float).reshape(-1, 5),
            touch=np.array(d["touch"], dtype=float).reshape(-1, 2),
            times=times_arr,
            fps=float(fps_used),
            valid=np.array(d["valid"], dtype=bool),
            wrist=np.array(d["wrist"], dtype=float).reshape(-1, 3),
            meta={"side": side},
        )

    return MultiHandFeatures(
        hands=per_hand,
        times=times_arr,
        fps=float(fps_used),
        detected=seen,
        meta={"size": (w, h), "sides": list(sides)},
    )


def extract_features(
    source,
    hand: str = "right",
    model_complexity: int = 1,
    min_detection_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
    seconds: float | None = None,
    overlay_path: str | None = None,
) -> FrameFeatures:
    """Single-hand convenience wrapper around :func:`extract_hands`."""
    multi = extract_hands(
        source,
        sides=("Right", "Left"),
        model_complexity=model_complexity,
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
        seconds=seconds,
        overlay_path=overlay_path,
    )
    if hand.lower() in ("any", "auto"):
        side = max(multi.hands, key=lambda s: multi.detected.get(s, 0))
    else:
        side = "Right" if hand.lower().startswith("r") else "Left"
    feat = multi.hands[side]
    feat.meta = {"hands": [s for s, c in multi.detected.items() if c > 0], "requested": hand}
    return feat


def extract_one_image(bgr, model_complexity: int = 1,
                      min_detection_confidence: float = 0.4):
    """Run MediaPipe on a single BGR image.

    Returns dict(quat, flex, touch, side) or None if no hand is found.
    """
    import cv2
    import mediapipe as mp

    hands = mp.solutions.hands.Hands(
        static_image_mode=True, max_num_hands=2,
        model_complexity=model_complexity,
        min_detection_confidence=min_detection_confidence,
    )
    try:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)
    finally:
        hands.close()

    if not result.multi_hand_landmarks:
        return None
    h, w = bgr.shape[:2]
    found = _detections_by_label(result)
    if found:
        side = "Right" if "Right" in found else "Left"
        lms = found[side]
    else:
        side = "Unknown"
        lms = result.multi_hand_landmarks[0]
    quat, curls, touch, wrist = _features_from_landmarks(lms, w, h)
    return {"quat": quat, "flex": curls, "touch": touch, "wrist": wrist, "side": side}


def interpolate_missing(feat: FrameFeatures) -> FrameFeatures:
    """Fill NaN frames by linear interpolation; normalise quaternions."""
    def fill(a: np.ndarray) -> np.ndarray:
        a = a.copy()
        n = a.shape[0]
        if n == 0:
            return a
        idx = np.arange(n)
        for col in range(a.shape[1]):
            good = ~np.isnan(a[:, col])
            if good.sum() == 0:
                a[:, col] = 0.0
            elif good.sum() == 1:
                a[:, col] = a[good, col][0]
            else:
                a[:, col] = np.interp(idx, idx[good], a[good, col])
        return a

    quats = fill(feat.quats)
    norms = np.linalg.norm(quats, axis=1, keepdims=True)
    norms[norms < 1e-9] = 1.0
    quats = quats / norms
    touch = (fill(feat.touch) >= 0.5).astype(float)
    return FrameFeatures(
        quats=quats,
        flex_norm=np.clip(fill(feat.flex_norm), 0.0, 1.0),
        touch=touch,
        times=feat.times,
        fps=feat.fps,
        valid=feat.valid,
        meta=feat.meta,
    )
