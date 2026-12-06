"""P5 Stage 4: does the 0-100 score give good episodes high scores and bad ones low?

Run from the repo folder (after `python src/score.py`):
    python scripts/06_score_check.py

Fair test:
    - p_success comes from outputs/p_success.csv, P3's CROSS-VALIDATED values, so every
      episode's p_success was made by a model that never saw that episode.
    - the score's scaling numbers are learned on the training folds only (outputs/folds.csv).
Everything is reported separately for real and sim, because the score uses different
motion features in each environment.

If P3's p_success.csv does not match the current episodes yet (old names), the script
checks the motion part only and says so.

Saves outputs/score_check.csv and outputs/figures/score_by_label.png
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")                  # save the figure to a file, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.config import FIGURE_DIR, OUTPUT_DIR
from src.score import compute_score, fit_params, motion_quality


def load_data() -> pd.DataFrame:
    """Features + label + fold + environment (+ P3's p_success when it matches)."""
    data = pd.read_csv(OUTPUT_DIR / "features.csv")
    data = data.merge(pd.read_csv(OUTPUT_DIR / "folds.csv")[["episode", "fold"]], on="episode")
    data["source"] = np.where(data["is_sim"] == 1, "sim", "real")
    p = pd.read_csv(OUTPUT_DIR / "p_success.csv")[["episode", "p_success"]]
    return data.merge(p, on="episode", how="left")     # NaN where P3 has no value yet


def main():
    data = load_data()
    has_p = data["p_success"].notna().all()
    if not has_p:
        print("NOTE: outputs/p_success.csv does not match the current episodes yet "
              "(waiting for P3's retrained model).\n      Checking the motion part only; "
              "missing p_success counts as 0.5.\n")

    # Score every episode with scaling numbers learned WITHOUT its own fold.
    for k in sorted(data["fold"].unique()):
        test = data["fold"] == k
        params = fit_params(data[~test])
        data.loc[test, "motion_quality"] = motion_quality(data[test], data.loc[test, "source"], params)
        data.loc[test, "score"] = compute_score(data[test], data.loc[test, "p_success"],
                                                data.loc[test, "source"], params)

    for env in ("real", "sim"):
        d = data[data["source"] == env]
        print(f"===== {env.upper()} ({len(d)} episodes) =====")

        # 1. Mean score: successes should be clearly higher than fails.
        print("1. Mean score (higher should be success)")
        print(d.groupby(d["label"].map({1: "success", 0: "fail"}))["score"]
              .agg(["count", "mean", "median", "min", "max"]).round(1).to_string())

        # 2. ROC AUC = chance that a random success scores higher than a random fail.
        print("2. ROC AUC (0.5 = random, 1.0 = perfect)")
        parts = [("final score", d["score"]), ("motion_quality only", d["motion_quality"])]
        if has_p:
            parts.insert(1, ("p_success only (model)", d["p_success"]))
        for name, values in parts:
            print(f"   {name:24s} {roc_auc_score(d['label'], values):.3f}")

        # 3. Highest and lowest episodes, to check in the videos.
        cols = ["episode", "label", "score", "p_success", "motion_quality"]
        ranked = d.sort_values("score", ascending=False)
        print("3. Top 3 (should look clean in the video)")
        print(ranked[cols].head(3).to_string(index=False))
        print("   Bottom 3 (should look bad in the video)")
        print(ranked[cols].tail(3).to_string(index=False))
        print()

    # Save the table and a picture for the report.
    cols = ["episode", "source", "label", "score", "p_success", "motion_quality"]
    data[cols].sort_values(["source", "score"], ascending=[True, False]).to_csv(
        OUTPUT_DIR / "score_check.csv", index=False)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    bins = range(0, 105, 5)
    for ax, env in zip(axes, ("real", "sim")):
        d = data[data["source"] == env]
        ax.hist(d.loc[d["label"] == 0, "score"], bins=bins, alpha=0.6, color="tab:red", label="fail")
        ax.hist(d.loc[d["label"] == 1, "score"], bins=bins, alpha=0.6, color="tab:green", label="success")
        ax.set_title(f"{env} ({len(d)} episodes)")
        ax.set_xlabel("score (0-100)")
        ax.legend()
    axes[0].set_ylabel("number of episodes")
    fig.suptitle("Quality score by environment" + ("" if has_p else " (motion part only, p_success = 0.5)"))
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "score_by_label.png", dpi=110)
    print(f"saved {OUTPUT_DIR / 'score_check.csv'} and {FIGURE_DIR / 'score_by_label.png'}")


if __name__ == "__main__":
    main()
