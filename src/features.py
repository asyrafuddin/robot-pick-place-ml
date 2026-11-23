"""Turn one episode (a time series) into one row of numbers (a feature vector).

This is a STARTING set -- P1/P2 should add, test, and remove features.
Every feature must be computable from the CSV alone, so it also works on demo-day test data.

Phases are found from the LEFT hand closure:
    grasp frame   = first frame the fingers close past GRASP_THRESHOLD
    release frame = first frame after grasp where they open again
"""
import numpy as np
import pandas as pd

from .config import FPS, GRASP_THRESHOLD, LEFT_ARM, LEFT_FINGERS, RIGHT_ARM
from .load import Episode


def hand_closure(ep: Episode, source: str = "action") -> np.ndarray:
    """Mean finger position of the left hand (0 = open, ~1.57 = fully closed)."""
    df = ep.action if source == "action" else ep.state
    return df[LEFT_FINGERS].mean(axis=1).to_numpy()


def find_phases(ep: Episode) -> tuple[int, int]:
    """Return (grasp_frame, release_frame). Falls back to sensible values if not found."""
    closure = hand_closure(ep)
    peak = closure.max()
    if peak <= 1e-6:                       # hand never closed
        return len(closure) - 1, len(closure) - 1
    closed = closure > GRASP_THRESHOLD * peak
    grasp = int(np.argmax(closed))
    after = np.where(~closed[grasp:])[0]
    release = grasp + int(after[0]) if len(after) else len(closure) - 1
    return grasp, release


def _speed(arm: np.ndarray) -> np.ndarray:
    """Joint-space speed (rad/s) per frame for an (n_frames, n_joints) array."""
    return np.linalg.norm(np.gradient(arm, axis=0), axis=1) * FPS


def _jerk(arm: np.ndarray) -> float:
    """Mean magnitude of the 3rd derivative -- higher = less smooth motion."""
    if len(arm) < 4:
        return 0.0
    return float(np.linalg.norm(np.diff(arm, n=3, axis=0), axis=1).mean() * FPS**3)


def extract_features(ep: Episode) -> dict:
    a_arm = ep.action[LEFT_ARM].to_numpy()
    s_arm = ep.state[LEFT_ARM].to_numpy()
    speed = _speed(a_arm)
    grasp, release = find_phases(ep)
    n = ep.n_frames
    w = slice(max(release - 3, 0), min(release + 4, n))   # +-3 frames around release

    f = {
        # --- timing ---
        "duration_s": n / FPS,
        "t_grasp_s": grasp / FPS,
        "t_release_s": release / FPS,
        "hold_s": (release - grasp) / FPS,
        "after_release_s": (n - release) / FPS,
        # --- overall motion of the left arm ---
        "arm_speed_mean": speed.mean(),
        "arm_speed_max": speed.max(),
        "arm_jerk": _jerk(a_arm),
        "arm_path_length": np.linalg.norm(np.diff(a_arm, axis=0), axis=1).sum(),
        # --- the moment of release (likely key for "bottle tips over") ---
        "speed_at_release": speed[w].mean(),
        # --- commanded vs measured (tracking error) ---
        "track_err_arm_mean": np.abs(s_arm - a_arm).mean(),
        "track_err_arm_max": np.abs(s_arm - a_arm).max(),
        # fingers blocked by the bottle -> measured lags commanded while holding
        "finger_gap_hold": float(
            (hand_closure(ep, "action") - hand_closure(ep, "state"))[grasp:release + 1].mean()
        ),
        # --- right arm (should be quiet; big motion may signal something odd) ---
        "right_arm_motion": float(np.ptp(ep.action[RIGHT_ARM].to_numpy(), axis=0).sum()),
    }
    # joint angles at release (arm pose when letting go ~ release height / wrist tilt)
    for j in LEFT_ARM:
        f[f"{j}_at_release"] = ep.action[j].iloc[w].mean()
        f[f"{j}_range"] = np.ptp(ep.action[j].to_numpy())
    return {k: float(v) for k, v in f.items()}


def build_feature_table(episodes: list[Episode]) -> pd.DataFrame:
    rows = []
    for ep in episodes:
        row = {"episode": ep.name, "label": ep.label}
        row.update(extract_features(ep))
        rows.append(row)
    return pd.DataFrame(rows)
