"""Step 1: LOOK at the data. Plots every joint over (normalised) time, success vs fail.

Run from the machine_learning folder:
    python scripts/01_explore.py
Figures are saved to outputs/figures/.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import FIGURE_DIR, LEFT_ARM, LEFT_FINGERS, LEFT_THUMB
from src.features import find_phases, hand_closure
from src.load import load_all

COLORS = {1: "tab:blue", 0: "tab:red"}
NAMES = {1: "success", 0: "fail"}


def resample(x: np.ndarray, n: int = 200) -> np.ndarray:
    """Stretch a time series to n points so episodes of different length overlay."""
    return np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(x)), x)


def plot_joints(episodes, joints, source, filename):
    cols = 3
    rows = int(np.ceil(len(joints) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3 * rows), squeeze=False)
    t = np.linspace(0, 1, 200)
    for ax, j in zip(axes.flat, joints):
        for label in (1, 0):
            curves = [resample(getattr(ep, source)[j].to_numpy()) for ep in episodes if ep.label == label]
            for c in curves:
                ax.plot(t, c, color=COLORS[label], alpha=0.15, lw=0.8)
            ax.plot(t, np.mean(curves, axis=0), color=COLORS[label], lw=2.5, label=f"{NAMES[label]} mean")
        ax.set_title(f"{source}.{j}")
        ax.set_xlabel("normalised time (0 = start, 1 = end)")
    for ax in axes.flat[len(joints):]:
        ax.axis("off")
    axes.flat[0].legend()
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / filename, dpi=110)
    plt.close(fig)
    print("saved", FIGURE_DIR / filename)


def plot_hand_with_phases(episodes):
        # Stage 1: print detected phases so we can check them against the videos
    check = ["episode_000002", "episode_000009", "episode_000001", "episode_000008", "episode_000021"]
    for ep in episodes:
        if ep.name in check:
            g, r = find_phases(ep)   # grasp and release frame numbers
            print(f"{ep.name} ({NAMES[ep.label]}): grasp frame {g} = {g/30:.2f}s, "
                  f"release frame {r} = {r/30:.2f}s")
    fig, axes = plt.subplots(1, 2, figsize=(14, 4), sharey=True)
    for ax, label in zip(axes, (1, 0)):
        for ep in episodes:
            if ep.label != label:
                continue
            c = hand_closure(ep)
            g, r = find_phases(ep)
            ax.plot(ep.time, c, color=COLORS[label], alpha=0.4)
            ax.plot(ep.time.iloc[[g, r]], c[[g, r]], "k|", ms=12)
        ax.set_title(f"Left hand closure -- {NAMES[label]} (| = detected grasp / release)")
        ax.set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "hand_phases.png", dpi=110)
    plt.close(fig)
    print("saved", FIGURE_DIR / "hand_phases.png")


def main():
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    episodes = load_all()
    n_s = sum(e.label == 1 for e in episodes)
    print(f"Loaded {len(episodes)} episodes ({n_s} success, {len(episodes) - n_s} fail)")
    lengths = [e.n_frames for e in episodes]
    print(f"Length: {min(lengths)}-{max(lengths)} frames ({min(lengths)/30:.1f}-{max(lengths)/30:.1f} s)")

    plot_joints(episodes, LEFT_ARM, "action", "left_arm_action.png")
    plot_joints(episodes, LEFT_ARM, "state", "left_arm_state.png")
    plot_joints(episodes, LEFT_FINGERS + LEFT_THUMB, "action", "left_hand_action.png")
    plot_hand_with_phases(episodes)


if __name__ == "__main__":
    main()
