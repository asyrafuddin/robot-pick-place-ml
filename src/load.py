"""Load episode CSVs.

Each CSV row is one video frame (30 fps). Columns:
  - state.<joint>  : measured joint position (where the joint actually is)
  - action.<joint> : commanded joint position (where it was told to go)
  - episode_index, index, task_index : IDs only -- never use them as features.

Usage:
    from src.load import load_all
    episodes = load_all()          # list of Episode
    ep = episodes[0]
    ep.action["l_sh_p"]            # commanded left shoulder pitch over time
"""
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .config import DATA_DIR

ID_COLUMNS = ["episode_index", "frame_index", "index", "task_index"]


@dataclass
class Episode:
    name: str                 # e.g. "episode_000002"
    label: int | None         # 1 = success, 0 = fail, None = unknown (test data)
    time: pd.Series           # seconds from episode start
    state: pd.DataFrame       # measured joints, columns without the "state." prefix
    action: pd.DataFrame      # commanded joints, columns without the "action." prefix

    @property
    def n_frames(self) -> int:
        return len(self.time)


def load_episode(path: Path, label: int | None = None) -> Episode:
    df = pd.read_csv(path)
    state = df.filter(like="state.").rename(columns=lambda c: c.removeprefix("state."))
    action = df.filter(like="action.").rename(columns=lambda c: c.removeprefix("action."))
    return Episode(
        name=Path(path).stem,
        label=label,
        time=df["timestamp"] - df["timestamp"].iloc[0],
        state=state.reset_index(drop=True),
        action=action.reset_index(drop=True),
    )


def load_all(data_dir: Path = DATA_DIR) -> list[Episode]:
    """Load the labelled training set (data_dir/success and data_dir/fail)."""
    data_dir = Path(data_dir)
    episodes = []
    for folder, label in [("success", 1), ("fail", 0)]:
        for path in sorted((data_dir / folder).glob("*.csv")):
            episodes.append(load_episode(path, label))
    if not episodes:
        raise FileNotFoundError(f"No CSVs found under {data_dir}/success or /fail")
    return sorted(episodes, key=lambda e: e.name)


def load_unlabelled(folder: Path) -> list[Episode]:
    """Load every CSV in a folder (and its subfolders) without labels -- for demo-day test data."""
    paths = sorted(Path(folder).rglob("*.csv"))
    if not paths:
        raise FileNotFoundError(f"No CSVs found under {folder}")
    return [load_episode(p, None) for p in paths]
