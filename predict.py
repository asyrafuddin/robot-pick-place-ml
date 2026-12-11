"""The one program we hand in.

Usage (run from the repo folder):
    python predict.py <folder>                 # writes outputs/predictions.csv
    python predict.py <file.zip>               # a zip of CSVs works too
    python predict.py <folder> --out my.csv    # writes somewhere else

It reads every CSV in <folder> or the zip (and their subfolders) and writes one row per CSV:
    episode, pred_label, p_success, cluster, cluster_name, score
A file that cannot be read still gets a row, with cluster_name "unreadable file" and
pred_label, p_success and score left empty. If two files in different subfolders have
the same name, their episode name includes the subfolder (e.g. "fail/episode_000001").

How each column is made:
    1. load    : P1's load_episode reads real AND sim column formats
    2. features: P1's extract_features turns each recording into numbers
    2b. environment: P5's detector says real or sim from how the robot moves
                 (not the frame rate: on demo day real files are resampled to ~9.37
                 rows/s like sim, so the frame rate cannot tell them apart)
    3. model   : P3's classifier -> pred_label, p_success
    4. cluster : P4's clusterer   -> cluster, cluster_name
    5. score   : P5's score       -> score (0-100)

It needs four saved files from training (see README): outputs/model.joblib (P3),
outputs/cluster_model.joblib (P4), outputs/score_params.json and outputs/env_model.joblib (P5).
"""
import argparse
import sys
import tempfile
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from src.classify import MODEL_PATH, load_classifier, predict as classify
from src.cluster import MODEL_PATH as CLUSTER_PATH, assign, load_clusterer
from src.config import OUTPUT_DIR
from src.detect_env import ENV_MODEL_PATH, detect, duration, load_detector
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
    (ENV_MODEL_PATH, "python src/detect_env.py        (P5)"),
]


def check_model_files() -> None:
    """Stop with a clear message if a saved model file is missing."""
    missing = [(path, cmd) for path, cmd in REQUIRED if not Path(path).exists()]
    if missing:
        lines = [f"  {path}\n    create it with: {cmd}" for path, cmd in missing]
        sys.exit("ERROR: missing model file(s):\n" + "\n".join(lines))


def episode_names(paths: list, folder: Path) -> dict:
    """The name each file gets in the episode column: its file name without .csv.

    If two files in different subfolders have the same name (e.g. success/episode_1.csv
    and fail/episode_1.csv), both get their subfolder too, so the rows can be told apart.
    """
    stems = [p.stem for p in paths]
    return {p: (p.relative_to(folder).with_suffix("").as_posix() if stems.count(p.stem) > 1
                else p.stem)
            for p in paths}


def is_junk(rel: Path) -> bool:
    """Hidden files a Mac adds when it makes a zip (__MACOSX/..., ._episode.csv)."""
    return any(part == "__MACOSX" or part.startswith(".") for part in rel.parts)


def unzip(path: Path, into: Path) -> Path:
    """Extract a zip of CSVs into a temporary folder and return that folder."""
    with zipfile.ZipFile(path) as z:
        z.extractall(into)
    return into


def load_folder(folder: Path) -> tuple[list, list]:
    """Load every CSV in the folder one by one.

    Returns (episodes, unreadable): the episodes that loaded, and the names of the
    files that could not be read.
    We do NOT use load_unlabelled() here: it stops at the first broken file.
    On demo day one bad file must not stop the whole run, so we skip it with a warning,
    and it still gets a row in predictions.csv marked "unreadable file".
    """
    paths = sorted(p for p in folder.rglob("*.csv")  # rglob = also look in subfolders
                   if not is_junk(p.relative_to(folder)))
    names = episode_names(paths, folder)
    episodes, unreadable = [], []
    for path in paths:
        try:
            # label unknown on demo day; real/sim is decided later by the detector
            ep = load_episode(path, label=None)
            episodes.append(replace(ep, name=names[path]))
        except Exception as err:                   # any problem with this one file
            print(f"WARNING: could not read {names[path]}: {err}")
            unreadable.append(names[path])
    return episodes, unreadable


def unreadable_rows(names: list) -> pd.DataFrame:
    """One row per file that could not be read, so every CSV appears in the output.

    No prediction is made for these files, so pred_label, p_success and score are left
    empty instead of guessing, and cluster is -1.
    """
    return pd.DataFrame({"episode": names, "pred_label": pd.NA, "p_success": np.nan,
                         "cluster": -1, "cluster_name": "unreadable file", "score": np.nan})


def make_feature_table(episodes: list) -> pd.DataFrame:
    """Turn every episode into one row of numbers with P1's extract_features.

    Same columns as outputs/features.csv (episode, is_sim, then the features).
    If one episode cannot be turned into features (for example a strange file),
    we print a warning and leave its numbers empty (NaN) instead of crashing.
    That episode still gets a row in predictions.csv.
    """
    rows = []
    for ep in episodes:
        row = {"episode": ep.name}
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


def run_detector(features: pd.DataFrame, episodes: list) -> list:
    """P5's detector -> "real" or "sim" per episode, from how the robot moves.

    If it fails, fall back to the loader's frame-rate guess (ep.source) with a warning.
    """
    try:
        return detect(load_detector(), features, [duration(ep) for ep in episodes])
    except Exception as err:
        print(f"WARNING: real/sim detector failed ({err}); using the frame rate instead")
        return [ep.source for ep in episodes]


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
    parser.add_argument("folder", help="folder (or .zip file) with the episode CSV files")
    parser.add_argument("--out", default=str(OUTPUT_DIR / "predictions.csv"),
                        help="where to save the predictions (default: outputs/predictions.csv)")
    args = parser.parse_args()

    folder = Path(args.folder)
    check_model_files()
    if folder.is_file() and zipfile.is_zipfile(folder):
        tmp = tempfile.TemporaryDirectory()          # deleted automatically at the end
        print(f"unzipping {folder}")
        folder = unzip(folder, Path(tmp.name))
    elif not folder.is_dir():
        sys.exit(f"ERROR: folder or zip file not found: {folder}")

    # 2. Load the episodes.
    episodes, unreadable = load_folder(folder)
    if not episodes and not unreadable:
        sys.exit(f"ERROR: no CSV files in {folder}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)   # create outputs/ if missing
    if not episodes:                                # every file was broken
        unreadable_rows(unreadable)[COLUMNS].to_csv(out, index=False)
        sys.exit(f"ERROR: none of the {len(unreadable)} CSV files could be read; "
                 f"saved {out} with them marked as unreadable")
    print(f"loaded {len(episodes)} episodes from {args.folder}"
          f"{f' ({len(unreadable)} unreadable)' if unreadable else ''}")

    # 3. Turn each episode into numbers (features).
    features = make_feature_table(episodes)
    print(f"features: {features.shape[0]} episodes x {features.shape[1] - 1} features")

    # 3b. Real or sim? Decided from the movement (the frame rate is the same on demo day).
    sources = run_detector(features, episodes)
    features.insert(1, "is_sim", [int(s == "sim") for s in sources])
    print(f"environment: {sources.count('real')} real, {sources.count('sim')} sim")

    # 4. P3's model: success or fail, and how sure.
    model_out = run_classifier(features)

    # 5. P4's clusters: which type of attempt.
    cluster_out = run_clusterer(features, sources)

    # 6. P5's score: how well, 0-100 (uses the model's p_success + 3 motion features).
    score = compute_score(features, model_out["p_success"], sources, load_params())

    # 7. Put the columns together, add a row for each unreadable file, and save.
    result = pd.DataFrame({
        "episode": features["episode"],
        "pred_label": model_out["pred_label"].astype(int),
        "p_success": model_out["p_success"].round(3),
        "cluster": cluster_out["cluster"].astype(int),
        "cluster_name": cluster_out["cluster_name"],
        "score": np.asarray(score),
    })[COLUMNS]
    if unreadable:
        result = pd.concat([result, unreadable_rows(unreadable)[COLUMNS]], ignore_index=True)
        result = result.sort_values("episode", ignore_index=True)   # back in file order
    result["pred_label"] = result["pred_label"].astype("Int64")     # whole numbers, empty allowed
    result.to_csv(out, index=False)
    print(f"saved {out} ({len(result)} rows"
          f"{f', {len(unreadable)} marked unreadable' if unreadable else ''})")


if __name__ == "__main__":
    main()
