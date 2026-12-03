"""P5 Stage 4: does the 0-100 score give good episodes high scores and bad ones low?

Run from the repo folder (after `python src/score.py`):
    python scripts/06_score_check.py

Fair test: p_success comes from outputs/p_success.csv, P3's CROSS-VALIDATED values,
so every episode's p_success was made by a model that never saw that episode.

It prints:
    1. mean score of successes vs fails
    2. ROC AUC of the score (and of each part alone, to justify the 50/50 mix)
    3. the 3 highest and 3 lowest episodes, with P1's video notes, to watch
and saves outputs/score_check.csv and outputs/figures/score_by_label.png
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")                  # save the figure to a file, no window needed
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.config import FIGURE_DIR, OUTPUT_DIR
from src.score import compute_score, load_params, motion_quality


def load_data() -> pd.DataFrame:
    """Features + label + cross-validated p_success + P1's video notes, one row per episode."""
    features = pd.read_csv(OUTPUT_DIR / "features.csv")
    p = pd.read_csv(OUTPUT_DIR / "p_success.csv")[["episode", "p_success"]]
    notes = pd.read_csv(OUTPUT_DIR / "p1_video_notes.csv", encoding="utf-8-sig")
    notes = notes[["Episode", "After release", "Fail reason", "Note"]].rename(columns={"Episode": "episode"})
    return features.merge(p, on="episode").merge(notes, on="episode", how="left")


def main():
    data = load_data()
    params = load_params()
    data["motion_quality"] = motion_quality(data, params).round(3)
    data["score"] = compute_score(data, data["p_success"], params)
    label = data["label"]

    # 1. Mean score: successes should be clearly higher than fails.
    print("1. Mean score (higher should be success)")
    print(data.groupby(label.map({1: "success", 0: "fail"}))["score"]
          .agg(["count", "mean", "median", "min", "max"]).round(1).to_string())

    # 2. ROC AUC = chance that a random success scores higher than a random fail.
    #    0.5 = no better than a coin, 1.0 = every success above every fail.
    #    We also check each part alone: the mix should do at least as well as either.
    print("\n2. ROC AUC (0.5 = random, 1.0 = perfect)")
    for name, values in [("final score", data["score"]),
                         ("p_success only (model)", data["p_success"]),
                         ("motion_quality only", data["motion_quality"])]:
        print(f"   {name:24s} {roc_auc_score(label, values):.3f}")

    # 3. Highest and lowest episodes, with P1's video notes, to check in the videos.
    cols = ["episode", "label", "score", "p_success", "motion_quality", "After release", "Fail reason", "Note"]
    ranked = data.sort_values("score", ascending=False)
    pd.set_option("display.max_colwidth", 45)
    print("\n3. Top 3 (should look clean in the video)")
    print(ranked[cols].head(3).to_string(index=False))
    print("\n   Bottom 3 (should look bad in the video)")
    print(ranked[cols].tail(3).to_string(index=False))

    # Save the table and a picture for the report.
    data[cols].sort_values("score", ascending=False).to_csv(OUTPUT_DIR / "score_check.csv", index=False)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = range(0, 105, 5)
    ax.hist(data.loc[label == 0, "score"], bins=bins, alpha=0.6, color="tab:red", label="fail")
    ax.hist(data.loc[label == 1, "score"], bins=bins, alpha=0.6, color="tab:green", label="success")
    ax.set_xlabel("score (0-100)")
    ax.set_ylabel("number of episodes")
    ax.set_title("Quality score of the 48 training episodes")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "score_by_label.png", dpi=110)
    print(f"\nsaved {OUTPUT_DIR / 'score_check.csv'} and {FIGURE_DIR / 'score_by_label.png'}")


if __name__ == "__main__":
    main()
