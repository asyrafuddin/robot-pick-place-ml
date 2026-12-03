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
    """Return (grasp_frame, release_frame) of the LONGEST time the hand stays closed.

    The robot sometimes closes its hand, misses the object and tries again
    (sim episodes 3 and 11). The real hold is the longest closed period, not the first one.
    """
    closure = hand_closure(ep)
    peak = closure.max()
    if peak <= 1e-6:                                   # hand never closed
        return len(closure) - 1, len(closure) - 1
    closed = closure > GRASP_THRESHOLD * peak          # True on every frame the hand is closed

    # find every closed period: +1 where one starts, -1 just after it ends
    edges = np.diff(np.concatenate(([0], closed.astype(int), [0])))
    starts = np.flatnonzero(edges == 1)                # first frame of each closed period
    ends = np.flatnonzero(edges == -1)                 # first open frame after each period

    longest = int(np.argmax(ends - starts))            # the period that lasts the most frames
    grasp = int(starts[longest])
    release = int(min(ends[longest], len(closure) - 1))
    return grasp, release


def _speed(arm: np.ndarray) -> np.ndarray:
    """Joint-space speed (rad/s) per frame for an (n_frames, n_joints) array."""
    return np.linalg.norm(np.gradient(arm, axis=0), axis=1) * FPS


def _jerk(arm: np.ndarray) -> float:
    """Mean magnitude of the 3rd derivative -- higher = less smooth motion."""
    if len(arm) < 4:
        return 0.0
    return float(np.linalg.norm(np.diff(arm, n=3, axis=0), axis=1).mean() * FPS**3)

def _window(n: int, start: int, end: int) -> slice:
    """Frames start..end-1, clipped so the window never goes outside the episode (0..n-1)."""
    start = max(start, 0)                  # cannot start before the first frame
    end = min(end, n)                      # cannot end after the last frame
    end = max(end, start + 1)              # always keep at least one frame
    return slice(start, end)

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
    # --- Stage 2: release-moment features (videos: fails = hand opens too high / bottle wobbles) ---
    # We use STATE (measured) here: it shows where the arm really was and how it really moved.
    s_speed = _speed(s_arm)                          # measured left-arm speed per frame (rad/s)
    pre_1s = _window(n, release - FPS, release)      # the 1 s (30 frames) before release
    pre_05s = _window(n, release - FPS // 2, release)  # the 0.5 s (15 frames) before release
    post_1s = _window(n, release, release + FPS)     # the 1 s (30 frames) after release
    for j in ["l_sh_p", "l_el_p", "l_wr_p"]:         # shoulder, elbow, wrist pitch = arm height
        x = ep.state[j].to_numpy()
        f[f"{j}_pre_release_mean"] = x[pre_1s].mean()            # average pose just before letting go
        f[f"{j}_pre_release_drop"] = x[pre_1s][-1] - x[pre_1s][0]  # how far it moved in that second
    f["speed_pre_release"] = s_speed[pre_05s].mean()   # still moving fast when letting go?
    f["speed_post_release"] = s_speed[post_1s].mean()  # wobble right after letting go
    return {k: float(v) for k, v in f.items()}


def build_feature_table(episodes: list[Episode]) -> pd.DataFrame:
    rows = []
    for ep in episodes:
        row = {"episode": ep.name, "label": ep.label}
        row.update(extract_features(ep))
        rows.append(row)
    return pd.DataFrame(rows)
