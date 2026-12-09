"""P2: plot one joint (action l_el_p) of an original episode and its augmented copies.

Run from the repo folder:  python scripts/03_augment_check.py
Saves outputs/figures/augment_methods.png
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")                  # save to a file, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.augment import add_noise, augment, crop, make_train_set, original_name, scale, stretch
from src.config import FIGURE_DIR, OUTPUT_DIR, SEED
from src.load import load_all, load_both

JOINT = "l_el_p"                       # left elbow pitch
EPISODE = "episode_000002"             # a success episode
N_COPIES = 3                           # copies drawn per method


def main():
    episodes = load_all()
    ep = next(e for e in episodes if e.name == EPISODE)
    rng = np.random.default_rng(SEED)

    # One panel per method, and a last panel with the random mixes from augment().
    panels = [
        ("add_noise (0.2%)", [add_noise(ep, rng) for _ in range(N_COPIES)]),
        ("stretch (90-110%)", [stretch(ep, rng) for _ in range(N_COPIES)]),
        ("crop (up to 5%)", [crop(ep, rng) for _ in range(N_COPIES)]),
        ("scale (95-105%)", [scale(ep, rng) for _ in range(N_COPIES)]),
        ("augment() mixes", augment([ep], N_COPIES, SEED)),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharey=True)
    for ax, (title, copies) in zip(axes.flat, panels):
        for i, c in enumerate(copies, start=1):
            ax.plot(c.time, c.action[JOINT], lw=1, alpha=0.8, label=f"copy {i}")
        ax.plot(ep.time, ep.action[JOINT], "k", lw=2, label="original")   # original on top, black
        ax.set_title(title)
        ax.set_xlabel("time (s)")
        ax.legend(fontsize=7)
    axes[0, 0].set_ylabel(f"action {JOINT} (rad)")
    axes[1, 0].set_ylabel(f"action {JOINT} (rad)")
    axes.flat[-1].axis("off")          # 5 panels, 6 slots
    fig.suptitle(f"{EPISODE}: original (black) and augmented copies")
    fig.tight_layout()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURE_DIR / "augment_methods.png"
    fig.savefig(out, dpi=110)
    print(f"saved {out}")


def fold_check(n_copies: int = 5):
    """Stage 3: for every fold, check that the training table has copies of training episodes only."""
    episodes = load_both()                          # folds.csv covers real AND sim
    folds = pd.read_csv(OUTPUT_DIR / "folds.csv").set_index("episode")["fold"]
    print(f"\nFold check with n_copies={n_copies}:")
    for k in sorted(folds.unique()):
        test_names = set(folds[folds == k].index)
        train = [e for e in episodes if e.uid not in test_names]
        test = [e for e in episodes if e.uid in test_names]
        table = make_train_set(train, n_copies, SEED, test_episodes=test)
        origins = {original_name(n) for n in table["episode"]}
        print(f"  fold {k}: train {len(train)} -> table {len(table)} rows, "
              f"test episodes in table: {len(origins & test_names)}")


if __name__ == "__main__":
    main()
    fold_check()
