"""Load episode CSVs from BOTH datasets into one common shape.

Two column formats exist:
  - real (1st dataset): state.<joint>, action.<joint>, fingers named l_hand_index, ...
  - sim  (2nd dataset): observation.state.<joint>, action.<joint>, fingers named left_index, ...
Demo-day test files all use the SIM format (professor's announcement), even the real ones.

Whatever the format, every Episode comes out the same way:
  - ep.state / ep.action : one column per joint, with the prefix removed and
                           fingers renamed to one naming (l_hand_index, r_hand_ring, ...)
  - ep.fps               : frames per second. Real recordings (30 fps) are RESAMPLED to
                           TARGET_FPS = 9.37 so real and sim have the same time step;
                           sim (about 9.3 fps) is kept as it is
  - ep.active_side       : "l" or "r" -- the hand that does the task
                           (whichever hand closes; left in real, right in sim)
  - ep.source            : "real" or "sim"

ID columns (episode_index, frame_index, index, task_index) are never used as features.

Usage:
    from src.load import load_all, load_sim, load_both, load_unlabelled
    real = load_all()          # 1st dataset (48 episodes)
    sim = load_sim()           # 2nd dataset (43 episodes)
    both = load_both()         # all 91
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import COURSE_DIR, DATA_DIR

SIM_DATA_DIR = COURSE_DIR / "26_2_machinelearning_2nd_data" / "data"   # success/ and fail/

ID_COLUMNS = ["episode_index", "frame_index", "index", "task_index"]
STATE_PREFIXES = ["observation.state.", "state."]   # sim first: "state." is inside it
ACTION_PREFIX = "action."

# sim finger names -> the names the rest of our code uses (from the real dataset)
FINGER_NAMES = {
    "left_index": "l_hand_index", "left_middle": "l_hand_middle",
    "left_ring": "l_hand_ring", "left_pinky": "l_hand_pinky",
    "left_thumb": "l_hand_thumb_p", "left_thumb_aux": "l_hand_thumb_y",
    "right_index": "r_hand_index", "right_middle": "r_hand_middle",
    "right_ring": "r_hand_ring", "right_pinky": "r_hand_pinky",
    "right_thumb": "r_hand_thumb_p", "right_thumb_aux": "r_hand_thumb_y",
}
# thumbs: matched by their value ranges only -- do not build features on them
FINGERS = {"l": ["l_hand_index", "l_hand_middle", "l_hand_ring", "l_hand_pinky"],
           "r": ["r_hand_index", "r_hand_middle", "r_hand_ring", "r_hand_pinky"]}
SIM_FPS_BELOW = 20   # a file recorded at fewer than 20 frames per second is sim
TARGET_FPS = 9.37    # common frame rate: the sim rate. Faster recordings are resampled to it
RESAMPLE_ABOVE = 15  # only files recorded faster than this (real, 30 fps) are resampled

# one fixed column order for both datasets (the files list joints in different orders)
ARM = ["sh_p", "sh_r", "sh_y", "el_p", "wr_y", "wr_p", "wr_r"]
HAND = ["hand_index", "hand_middle", "hand_ring", "hand_pinky", "hand_thumb_y", "hand_thumb_p"]
JOINTS = [f"{s}_{j}" for s in "lr" for j in ARM + HAND]


@dataclass
class Episode:
    name: str                 # file name, e.g. "episode_000002"
    label: int | None         # 1 = success, 0 = fail, None = unknown (test data)
    time: pd.Series           # seconds from episode start
    state: pd.DataFrame       # measured joints
    action: pd.DataFrame      # commanded joints
    fps: float = 30.0         # frames per second (from the timestamps)
    source: str = "real"      # "real" or "sim"
    active_side: str = "l"    # "l" or "r": the hand that does the task

    @property
    def n_frames(self) -> int:
        return len(self.time)

    @property
    def uid(self) -> str:
        """Unique id across both datasets: both contain e.g. episode_000003."""
        return f"{self.source}_{self.name}"


def _joint_table(df: pd.DataFrame, prefixes: list[str]) -> pd.DataFrame:
    """Columns that start with one of the prefixes, prefix removed, fingers renamed."""
    out = {}
    for col in df.columns:
        for p in prefixes:
            if col.startswith(p):
                joint = col.removeprefix(p)
                out[FINGER_NAMES.get(joint, joint)] = df[col].to_numpy()
                break
    return pd.DataFrame(out)


def _resample(time: pd.Series, state: pd.DataFrame, action: pd.DataFrame, fps: float):
    """Resample one episode onto an even time grid at `fps` frames per second.

    Each joint is linearly interpolated between the recorded rows, so the joint
    curves keep their shape; only the number of rows per second changes.
    Real: 30 rows/s -> 9.37 rows/s, so a 12 s episode goes from ~360 to ~113 rows.
    """
    t_old = time.to_numpy()
    t_new = np.arange(0.0, t_old[-1] + 1e-9, 1.0 / fps)          # 0, 0.107, 0.213, ... seconds
    new_state = pd.DataFrame({c: np.interp(t_new, t_old, state[c].to_numpy()) for c in state.columns})
    new_action = pd.DataFrame({c: np.interp(t_new, t_old, action[c].to_numpy()) for c in action.columns})
    return pd.Series(t_new, name="timestamp"), new_state, new_action


def _active_side(action: pd.DataFrame) -> str:
    """The hand whose fingers close the most does the task."""
    closes = {side: action[f].mean(axis=1).max() for side, f in FINGERS.items()}
    return max(closes, key=closes.get)


def load_episode(path: Path, label: int | None = None, source: str | None = None) -> Episode:
    df = pd.read_csv(path)
    if "timestamp" in df:          # rows in time order, each moment once (a file could be shuffled)
        df = (df.dropna(subset=["timestamp"]).sort_values("timestamp", kind="stable")
                .drop_duplicates("timestamp").reset_index(drop=True))
    action = _joint_table(df, [ACTION_PREFIX])
    state = _joint_table(df.drop(columns=[c for c in df.columns if c.startswith(ACTION_PREFIX)]),
                         STATE_PREFIXES)
    missing = [j for j in JOINTS if j not in action or j not in state]
    if missing or "timestamp" not in df:
        raise ValueError(f"{path}: unknown column format (missing {missing or 'timestamp'})")
    state, action = state[JOINTS], action[JOINTS]         # same columns, same order, every file
    # fill blank cells from the rows around them, so one empty row does not lose the episode
    state = state.interpolate(limit_direction="both")
    action = action.interpolate(limit_direction="both")

    time = df["timestamp"] - df["timestamp"].iloc[0]
    fps = 1.0 / float(np.median(np.diff(time))) if len(time) > 1 else 30.0
    if source is None:                                   # test data: tell from the recording
        source = "sim" if fps < SIM_FPS_BELOW else "real"
    if fps > RESAMPLE_ABOVE:                             # real (30 fps) -> same rate as sim
        time, state, action = _resample(time, state, action, TARGET_FPS)
        fps = TARGET_FPS
    return Episode(name=Path(path).stem, label=label, time=time, state=state, action=action,
                   fps=fps, source=source, active_side=_active_side(action))


def _load_labelled(data_dir: Path, source: str) -> list[Episode]:
    data_dir = Path(data_dir)
    episodes = []
    for folder, label in [("success", 1), ("fail", 0)]:
        for path in sorted((data_dir / folder).glob("*.csv")):
            episodes.append(load_episode(path, label, source))
    if not episodes:
        raise FileNotFoundError(f"No CSVs found under {data_dir}/success or /fail")
    return sorted(episodes, key=lambda e: e.name)


def load_all(data_dir: Path = DATA_DIR) -> list[Episode]:
    """The real (1st) dataset: data_dir/success and data_dir/fail."""
    return _load_labelled(data_dir, "real")


def load_sim(data_dir: Path = SIM_DATA_DIR) -> list[Episode]:
    """The sim (2nd) dataset: data_dir/success and data_dir/fail."""
    return _load_labelled(data_dir, "sim")


def load_both() -> list[Episode]:
    """All labelled episodes, real first then sim. Use ep.uid as the unique name."""
    return load_all() + load_sim()


def load_unlabelled(folder: Path) -> list[Episode]:
    """Every CSV in a folder (and its subfolders), no labels -- for demo-day test data.
    Works for both column formats; ep.source is worked out from the frame rate."""
    paths = sorted(Path(folder).rglob("*.csv"))
    if not paths:
        raise FileNotFoundError(f"No CSVs found under {folder}")
    return [load_episode(p, None) for p in paths]
