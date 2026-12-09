"""Data augmentation (P2): make realistic extra copies of a recording.

Every function takes an Episode and a numpy random Generator and returns a NEW Episode.
The original is never changed, and the copy keeps the same label.

Four methods:
    add_noise : tiny random wiggle on every joint
    stretch   : make the recording a bit slower or faster (90-110% as long)
    crop      : cut a few frames off the start and the end
    scale     : make the movement a bit smaller or bigger (95-105%)

Rule: only use these on TRAINING episodes, never on test episodes.
"""
from dataclasses import replace

import numpy as np
import pandas as pd

from .features import build_feature_table, find_phases
from .load import Episode

# After the release we keep at least this many SECONDS, because speed_post_release
# is measured in that time. Cropping must never cut into it.
MIN_AFTER_RELEASE_S = 1.0


def _finger_columns(columns) -> list:
    """Joints we must NOT scale: the hand joints. Phase detection depends on them."""
    return [c for c in columns if "_hand_" in c]


def add_noise(ep: Episode, rng: np.random.Generator, noise_frac: float = 0.002) -> Episode:
    """Add Gaussian noise to every joint. The size is noise_frac x that joint's range.

    0.002 = 0.2% of the range. The brief suggests 1%, but we tested it: 1% noise makes
    arm_jerk 75% bigger, because jerk is very sensitive to tiny jitter. 0.2% is safe.
    """
    new = {}
    for source in ("state", "action"):
        df = getattr(ep, source)
        joint_range = np.ptp(df.to_numpy(), axis=0)                  # max - min of each joint
        noise = rng.normal(0.0, 1.0, df.shape) * (noise_frac * joint_range)
        new[source] = df + noise                                     # df + array -> new DataFrame
    return replace(ep, **new)                                        # replace() = copy with changes


def stretch(ep: Episode, rng: np.random.Generator, low: float = 0.9, high: float = 1.1) -> Episode:
    """Make the recording low-high times as long (slower or faster) using np.interp."""
    factor = rng.uniform(low, high)                                  # e.g. 1.07 = 7% longer
    n_old = ep.n_frames
    n_new = int(round(n_old * factor))                               # new number of rows
    old_pos = np.arange(n_old)                                       # 0, 1, 2, ... old frame numbers
    new_pos = np.linspace(0, n_old - 1, n_new)                       # n_new points spread over the same curve
    new = {}
    for source in ("state", "action"):
        df = getattr(ep, source)
        new[source] = pd.DataFrame({c: np.interp(new_pos, old_pos, df[c].to_numpy()) for c in df.columns})
    new["time"] = pd.Series(np.arange(n_new) / ep.fps)               # same frame rate as the original
    return replace(ep, **new)


def crop(ep: Episode, rng: np.random.Generator, max_frac: float = 0.05) -> Episode:
    """Remove up to max_frac (5%) of the frames at the start and at the end."""
    n = ep.n_frames
    grasp, release = find_phases(ep)
    max_cut = int(n * max_frac)
    start_cut = int(rng.integers(0, max_cut + 1))
    end_cut = int(rng.integers(0, max_cut + 1))
    start_cut = min(start_cut, grasp)                                # never cut into the grasp
    min_after = int(round(MIN_AFTER_RELEASE_S * ep.fps))             # 30 frames real, about 9 sim
    end_cut = min(end_cut, max(n - release - min_after, 0))          # keep 1 s after the release
    keep = slice(start_cut, n - end_cut)
    new = {
        "state": ep.state.iloc[keep].reset_index(drop=True),
        "action": ep.action.iloc[keep].reset_index(drop=True),
    }
    new["time"] = pd.Series(np.arange(len(new["state"])) / ep.fps)   # time starts at 0 again
    return replace(ep, **new)


def scale(ep: Episode, rng: np.random.Generator, low: float = 0.95, high: float = 1.05) -> Episode:
    """Make the arm movement low-high times bigger: new = mean + factor x (old - mean).

    The same factor is used for state and action, so the arm stays consistent.
    Hand joints are not scaled (they decide where grasp and release are).
    """
    factor = rng.uniform(low, high)
    new = {}
    for source in ("state", "action"):
        df = getattr(ep, source).copy()
        arm_cols = [c for c in df.columns if c not in _finger_columns(df.columns)]
        mean = df[arm_cols].mean()                                   # each joint's average position
        df[arm_cols] = mean + factor * (df[arm_cols] - mean)         # stretch the movement around it
        new[source] = df
    return replace(ep, **new)


def augment(episodes: list, n_copies: int, seed: int = 42) -> list:
    """Make n_copies random copies of every episode. Returns ONLY the copies (not the originals).

    10 episodes in -> 10 x n_copies episodes out.
    Each copy uses a random mix of the four methods (each one is used with 50% chance, and
    at least one is always used). Copies are named episode_000002_aug1, _aug2, ...
    so we can always tell which original they came from.
    """
    rng = np.random.default_rng(seed)                  # same seed -> same copies every time
    # Order matters: crop first (needs the original timing), noise LAST (so stretch cannot smooth it).
    methods = [crop, stretch, scale, add_noise]
    copies = []
    for ep in episodes:
        for i in range(1, n_copies + 1):
            use = rng.random(len(methods)) < 0.5       # True/False for each method
            if not use.any():                          # make sure at least one method is used
                use[rng.integers(len(methods))] = True
            new = ep
            for method, used in zip(methods, use):
                if used:
                    new = method(new, rng)             # each method returns a NEW episode
            copies.append(replace(new, name=f"{ep.name}_aug{i}"))
    return copies


def original_name(name: str) -> str:
    """episode_000002_aug3 -> episode_000002 (names without _aug are returned unchanged)."""
    return name.split("_aug")[0]


def make_train_set(train_episodes: list, n_copies: int, seed: int = 42, test_episodes: list = None):
    """Feature table of the training episodes: the originals PLUS n_copies augmented copies of each.

    Call this INSIDE each cross-validation fold, and give it ONLY the training episodes:
        train = [e for e in episodes if e.name in train_names]
        test  = [e for e in episodes if e.name in test_names]
        table = make_train_set(train, n_copies=5, seed=42, test_episodes=test)
    The table has the same columns as build_feature_table (episode, label, then the features),
    so it can be used exactly like features.csv. n_copies=0 gives the originals only.

    Test episodes are NEVER augmented. Pass them as test_episodes so this function can check
    that no training episode (or the original of a copy) is also in the test fold.
    """
    names = [ep.uid for ep in train_episodes]        # uid = real_/sim_ + name (names overlap)
    # Check 1: the input must be original episodes, not copies made earlier.
    already_copies = [n for n in names if "_aug" in n]
    if already_copies:
        raise ValueError(f"train_episodes already has augmented copies: {already_copies[:3]}")
    # Check 2: no training episode is in the test fold.
    if test_episodes is not None:
        overlap = set(names) & {ep.uid for ep in test_episodes}
        if overlap:
            raise ValueError(f"leakage: these episodes are in both train and test: {sorted(overlap)[:3]}")

    copies = augment(train_episodes, n_copies, seed) if n_copies > 0 else []
    # Check 3: every copy must come from a training episode (true by construction, but we verify).
    if not all(original_name(c.uid) in set(names) for c in copies):
        raise ValueError("an augmented copy does not come from a training episode")
    return build_feature_table(train_episodes + copies)             # originals first, then copies
