"""The one program we hand in.

Usage (run from the repo folder):
    python predict.py <folder>                 # writes outputs/predictions.csv
    python predict.py <folder> --out my.csv    # writes somewhere else

It reads every CSV in <folder> (and its subfolders) and writes one row per CSV:
    episode, pred_label, p_success, cluster, cluster_name, score

STAGE 2: features are REAL (P1's extract_features).
The model, cluster and score are still DUMMY values; they come in later stages.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

from src.config import OUTPUT_DIR
from src.features import extract_features
from src.load import load_episode

# The exact columns the professor expects, in this order.
COLUMNS = ["episode", "pred_label", "p_success", "cluster", "cluster_name", "score"]


def load_folder(folder: Path) -> list:
    """Load every CSV in the folder one by one.

    We do NOT use load_unlabelled() here: it stops at the first broken file.
    On demo day one bad file must not stop the whole run, so we skip it with a warning.
    """
    paths = sorted(folder.rglob("*.csv"))          # rglob = also look in subfolders
    episodes = []
    for path in paths:
        try:
            episodes.append(load_episode(path, label=None))   # label unknown on demo day
        except Exception as err:                   # any problem with this one file
            print(f"WARNING: skipped {path.name}: {err}")
    return episodes


def make_feature_table(episodes: list) -> pd.DataFrame:
    """Turn every episode into one row of numbers with P1's extract_features.

    If one episode cannot be turned into features (for example a strange file),
    we print a warning and leave its numbers empty (NaN) instead of crashing.
    That episode still gets a row in predictions.csv.
    """
    rows = []
    for ep in episodes:
        row = {"episode": ep.name}
        try:
            row.update(extract_features(ep))        # the 36 numbers for this episode
        except Exception as err:
            print(f"WARNING: no features for {ep.name}: {err}")
        rows.append(row)
    # Columns that one episode is missing are filled with NaN automatically.
    return pd.DataFrame(rows)


def main():
    # 1. Read the command-line arguments.
    parser = argparse.ArgumentParser(description="Predict success/fail, cluster and score for robot episodes.")
    parser.add_argument("folder", help="folder with the episode CSV files")
    parser.add_argument("--out", default=str(OUTPUT_DIR / "predictions.csv"),
                        help="where to save the predictions (default: outputs/predictions.csv)")
    args = parser.parse_args()

    folder = Path(args.folder)
    if not folder.is_dir():
        sys.exit(f"ERROR: folder not found: {folder}")

    # 2. Load the episodes.
    episodes = load_folder(folder)
    if not episodes:
        sys.exit(f"ERROR: no readable CSV files in {folder}")
    print(f"loaded {len(episodes)} episodes from {folder}")

    # 3. Turn each episode into numbers (features). REAL from Stage 2.
    features = make_feature_table(episodes)
    print(f"features: {features.shape[0]} episodes x {features.shape[1] - 1} features")

    # 4. Make one row of answers per episode. Still DUMMY (replaced in Stages 3-5).
    rows = []
    for name in features["episode"]:
        rows.append({
            "episode": name,
            "pred_label": 1,          # dummy: always "success"
            "p_success": 0.5,         # dummy: "don't know"
            "cluster": 0,             # dummy
            "cluster_name": "unknown",
            "score": 50,              # dummy: middle of 0-100
        })

    # 5. Save the table.
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)   # create outputs/ if missing
    pd.DataFrame(rows, columns=COLUMNS).to_csv(out, index=False)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
