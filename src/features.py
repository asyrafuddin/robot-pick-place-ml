"""Turn one episode (a time series) into one row of numbers (a feature vector).

Works for BOTH datasets (real and sim) and for demo-day test files:
  - measures the ACTIVE hand and arm (ep.active_side: left in real, right in sim)
  - every window is in SECONDS and converted with the episode's own frame rate (ep.fps)
  - uses STATE (measured) for motion: where the arm really was
  - only features that mean the same thing in both environments: changes, speeds,
    durations of phases, and how the hand opens -- no raw joint angles, no absolute
    episode timing, no motor tracking error, nothing tied to the object's shape.

Failure in both datasets = the object tilts or rotates when it is let go
(sim: professor's rule; real: our video notes), so most features describe the
moment of release.

Phases are found from the active hand's closure:
    grasp frame   = start of the LONGEST period the hand stays closed
    release frame = end of that period
"""
import numpy as np
import pandas as pd

from .config import GRASP_THRESHOLD
from .load import Episode, FINGERS

ARM = ["sh_p", "sh_r", "sh_y", "el_p", "wr_y", "wr_p", "wr_r"]   # 7 arm joints, without side
PRE_S = 1.0          # window before release (seconds)
PRE_SHORT_S = 0.5    # short window before release (seconds)
POST_S = 1.0         # window after release (seconds)
PITCH = ["sh_p", "el_p", "wr_p"]   # up/down joints: same direction on the left and right arm


# ---------------------------------------------------------------- helpers
def arm_joints(ep: Episode) -> list[str]:
    """The 7 joints of the arm that does the task, e.g. l_sh_p ... or r_sh_p ..."""
    return [f"{ep.active_side}_{j}" for j in ARM]


def hand_closure(ep: Episode, source: str = "action") -> np.ndarray:
    """Mean of the active hand's 4 fingers (0 = open). Real closes to ~1.57; sim state to ~0.7."""
    df = ep.action if source == "action" else ep.state
    return df[FINGERS[ep.active_side]].mean(axis=1).to_numpy()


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


def _frames(ep: Episode, seconds: float) -> int:
    """How many frames a time span covers in THIS episode (30 fps real, ~9.3 fps sim)."""
    return max(1, int(round(seconds * ep.fps)))


def _window(n: int, start: int, end: int) -> slice:
    """Frames start..end-1, clipped so the window never goes outside the episode (0..n-1)."""
    start = max(start, 0)                  # cannot start before the first frame
    end = min(end, n)                      # cannot end after the last frame
    end = max(end, start + 1)              # always keep at least one frame
    return slice(start, end)


def _speed(ep: Episode, arm: np.ndarray) -> np.ndarray:
    """Arm speed per frame in radians per SECOND (so real and sim are comparable)."""
    return np.linalg.norm(np.gradient(arm, axis=0), axis=1) * ep.fps


# ---------------------------------------------------------------- features
def extract_features(ep: Episode) -> dict:
    side = ep.active_side
    joints = arm_joints(ep)
    arm = ep.state[joints].to_numpy()                  # measured arm, n_frames x 7
    speed = _speed(ep, arm)
    grasp, release = find_phases(ep)
    n = ep.n_frames

    pre = _window(n, release - _frames(ep, PRE_S), release)              # 1 s before release
    pre_short = _window(n, release - _frames(ep, PRE_SHORT_S), release)  # 0.5 s before release
    post = _window(n, release, release + _frames(ep, POST_S))            # 1 s after release
    hold = _window(n, grasp, release)                                    # while holding

    carry_speed = float(np.median(speed[hold])) + 1e-6   # the arm's typical speed while carrying

    f = {
        # --- phase length (seconds) ---
        "hold_s": (release - grasp) / ep.fps,
        # --- arm speed around release (rad/s) ---
        "speed_pre_release": speed[pre_short].mean(),    # still moving when letting go?
        "speed_post_release": speed[post].mean(),        # motion right after letting go
        # same, relative to this episode's own carrying speed (removes robot-to-robot scale)
        "speed_pre_ratio": speed[pre_short].mean() / carry_speed,
        "speed_post_ratio": speed[post].mean() / carry_speed,
    }

    # --- how each joint CHANGES in the 1 s before release (changes, not raw angles: offsets cancel)
    # pitch joints bend the same way on both arms -> keep the sign (+ = up, - = down);
    # roll / yaw joints are mirrored between the left and right arm -> use the size only
    for j in ARM:
        x = ep.state[f"{side}_{j}"].to_numpy()
        change = x[pre][-1] - x[pre][0]
        f[f"{j}_pre_change"] = change if j in PITCH else abs(change)
    # wrist rotation = what tilts / rotates the object when it is let go
    for j in ["wr_r", "wr_y", "wr_p"]:
        x = ep.state[f"{side}_{j}"].to_numpy()
        around = _window(n, release - _frames(ep, PRE_SHORT_S), release + _frames(ep, PRE_SHORT_S))
        f[f"{j}_turn_release"] = np.abs(np.diff(x[around])).sum()   # total turning, +-0.5 s

    # --- how the hand opens ---
    closed_level = np.median(hand_closure(ep, "state")[hold]) + 1e-6   # measured grip while holding
    state_hand = hand_closure(ep, "state") / closed_level              # 1 = holding, 0 = open
    after = state_hand[release:]
    opened = np.flatnonzero(after < 0.2)                               # first frame mostly open
    f["open_time_s"] = (opened[0] if len(opened) else len(after)) / ep.fps
    fingers = ep.state[FINGERS[side]].to_numpy() / closed_level
    f["finger_uneven_open"] = fingers[_window(n, release, release + _frames(ep, 0.3))].std(axis=1).mean()

    return {k: float(v) for k, v in f.items()}


def build_feature_table(episodes: list[Episode]) -> pd.DataFrame:
    """One row per episode: episode (unique id) | label | is_sim | features."""
    rows = []
    for ep in episodes:
        rows.append({"episode": ep.uid, "label": ep.label,
                     "is_sim": int(ep.source == "sim"), **extract_features(ep)})
    return pd.DataFrame(rows)
