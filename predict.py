"""The one program we hand in.

Usage (run from the repo folder):
    python predict.py <folder>                 # writes outputs/predictions.csv
    python predict.py <folder> --out my.csv    # writes somewhere else

It reads every CSV in <folder> (and its subfolders) and writes one row per CSV:
    episode, pred_label, p_success, cluster, cluster_name, score

How each column is made:
    1. load    : P1's load_episode reads real AND sim column formats and detects the
                 environment (real or sim) from the frame rate
    2. features: P1's extract_features turns each recording into numbers
    3. model   : P3's classifier -> pred_label, p_success
    4. cluster : P4's clusterer   -> cluster, cluster_name
    5. score   : P5's score       -> score (0-100)

It needs three saved files from training (see README): outputs/model.joblib (P3),
outputs/cluster_model.joblib (P4) and outputs/score_params.json (P5).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.classify import MODEL_PATH, load_classifier, predict as classify
from src.cluster import MODEL_PATH as CLUSTER_PATH, assign, load_clusterer
from src.config import OUTPUT_DIR
from src.features import extract_features
from src.load import load_episode
from src.score import PARAMS_PATH, compute_score, load_params

# The exact columns the professor expects, in this order.
COLUMNS = ["episode", "pred_label", "p_success", "cluster", "cluster_name", "score"]

# The saved files predict.py needs, and the command that creates each one.
REQUIRED = [
    (MODEL_PATH, "python scripts/04_classify.py   (P3)"),
    (CLUSTER_PATH, "python scripts/05_cluster.py    (P4)"),
    (PARAMS_PATH, "python src/score.py             (P5)"),
]


def check_model_files() -> None:
    """Stop with a clear message if a saved model file is missing."""
    missing = [(path, cmd) for path, cmd in REQUIRED if not Path(path).exists()]
    if missing:
        lines = [f"  {path}\n    create it with: {cmd}" for path, cmd in missing]
        sys.exit("ERROR: missing model file(s):\n" + "\n".join(lines))


def load_folder(folder: Path) -> list:
    """Load every CSV in the folder one by one.

    We do NOT use load_unlabelled() here: it stops at the first broken file.
    On demo day one bad file must not stop the whole run, so we skip it with a warning.
    """
    paths = sorted(folder.rglob("*.csv"))          # rglob = also look in subfolders
    episodes = []
    for path in paths:
        try:
            # label unknown on demo day; source (real/sim) is detected from the frame rate
            episodes.append(load_episode(path, label=None))
        except Exception as err:                   # any problem with this one file
            print(f"WARNING: skipped {path.name}: {err}")
    return episodes


def make_feature_table(episodes: list) -> pd.DataFrame:
    """Turn every episode into one row of numbers with P1's extract_features.

    Same columns as outputs/features.csv (episode, is_sim, then the features).
    If one episode cannot be turned into features (for example a strange file),
    we print a warning and leave its numbers empty (NaN) instead of crashing.
    That episode still gets a row in predictions.csv.
    """
    rows = []
    for ep in episodes:
        row = {"episode": ep.name, "is_sim": int(ep.source == "sim")}
        try:
            row.update(extract_features(ep))
        except Exception as err:
            print(f"WARNING: no features for {ep.name}: {err}")
        rows.append(row)
    # Columns that one episode is missing are filled with NaN automatically.
    return pd.DataFrame(rows)


def run_classifier(features: pd.DataFrame) -> pd.DataFrame:
    """P3's model -> pred_label, p_success. If it fails, warn and use neutral values."""
    try:
        out = classify(load_classifier(), features)
        return out[["pred_label", "p_success"]].reset_index(drop=True)
    except Exception as err:
        print(f"WARNING: classifier failed ({err}); using p_success 0.5")
        return pd.DataFrame({"pred_label": 1, "p_success": 0.5}, index=range(len(features)))


def run_clusterer(features: pd.DataFrame, sources: list) -> pd.DataFrame:
    """P4's clusters -> cluster, cluster_name. If it fails, warn and mark as unknown."""
    try:
        out = assign(load_clusterer(), features, sources)
        return out[["cluster", "cluster_name"]].reset_index(drop=True)
    except Exception as err:
        print(f"WARNING: clustering failed ({err}); cluster set to -1")
        return pd.DataFrame({"cluster": -1, "cluster_name": "unknown"}, index=range(len(features)))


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
    check_model_files()

    # 2. Load the episodes.
    episodes = load_folder(folder)
    if not episodes:
        sys.exit(f"ERROR: no readable CSV files in {folder}")
    sources = [ep.source for ep in episodes]       # "real" or "sim", from the frame rate
    print(f"loaded {len(episodes)} episodes from {folder} "
          f"({sources.count('real')} real, {sources.count('sim')} sim)")

    # 3. Turn each episode into numbers (features).
    features = make_feature_table(episodes)
    print(f"features: {features.shape[0]} episodes x {features.shape[1] - 2} features")

    # 4. P3's model: success or fail, and how sure.
    model_out = run_classifier(features)

    # 5. P4's clusters: which type of attempt.
    cluster_out = run_clusterer(features, sources)

    # 6. P5's score: how well, 0-100 (uses the model's p_success + 3 motion features).
    score = compute_score(features, model_out["p_success"], sources, load_params())

    # 7. Put the columns together and save.
    result = pd.DataFrame({
        "episode": features["episode"],
        "pred_label": model_out["pred_label"].astype(int),
        "p_success": model_out["p_success"].round(3),
        "cluster": cluster_out["cluster"].astype(int),
        "cluster_name": cluster_out["cluster_name"],
        "score": np.asarray(score),
    })[COLUMNS]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)   # create outputs/ if missing
    result.to_csv(out, index=False)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
