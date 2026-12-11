"""P5: tell whether an episode comes from the real robot or the simulation.

WHY THIS IS NEEDED
    P4's clusters and P5's score treat real and sim separately, so predict.py must know
    which environment each test file comes from. Until now that was read from the frame
    rate (real 30 rows/s, sim about 9.37). On demo day the real test files are resampled
    to about 9.37 rows/s (TA's answer), so the frame rate no longer tells them apart:
    every file would be called "sim".

HOW
    We use how the robot MOVES instead of how often it was recorded:
      - duration_s : episode length. Real episodes take about 9-17 s, sim 17-38 s
      - the 17 features from extract_features (speeds, joint changes, timings)
    A logistic regression learns real vs sim from the 91 training episodes, with the
    real ones already resampled to 9.37 rows/s by load.py, exactly like the test files.
    The hand that does the task (left in real, right in sim) is NOT used: the lecturer
    said both setups use the same arm, so we do not rely on which side moves.

Run once to train and save the detector:
    python src/detect_env.py
That writes outputs/env_model.joblib and prints its cross-validated accuracy.
predict.py loads it.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import OUTPUT_DIR, SEED

ENV_MODEL_PATH = OUTPUT_DIR / "env_model.joblib"


def duration(ep) -> float:
    """Episode length in seconds (from the timestamps, so the frame rate does not matter)."""
    return float(ep.time.iloc[-1] - ep.time.iloc[0]) if len(ep.time) > 1 else np.nan


def build_detector():
    """Fill gaps with the median, put every input on the same scale, logistic regression."""
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=1000, random_state=SEED))


def detect(det: dict, features: pd.DataFrame, durations) -> list:
    """'real' or 'sim' for every row of `features` (one row per episode).

    features : the feature table from extract_features (missing columns allowed)
    durations: episode length in seconds for the same rows
    """
    X = features.reindex(columns=det["features"]).copy()     # missing column -> NaN -> median
    X["duration_s"] = np.asarray(durations, dtype=float)
    p_sim = det["model"].predict_proba(X[det["inputs"]])[:, 1]
    return ["sim" if p >= 0.5 else "real" for p in p_sim]


def load_detector(path: Path = ENV_MODEL_PATH) -> dict:
    return joblib.load(path)


def training_table() -> pd.DataFrame:
    """The 91 training episodes: features + duration + environment (real resampled)."""
    from src.features import extract_features
    from src.load import load_all, load_sim
    rows = [{"episode": ep.name, "is_sim": int(ep.source == "sim"),
             "duration_s": duration(ep), **extract_features(ep)}
            for ep in load_all() + load_sim()]
    return pd.DataFrame(rows)


def main():
    data = training_table()
    features = [c for c in data.columns if c not in ("episode", "is_sim", "duration_s")]
    inputs = features + ["duration_s"]
    y = data["is_sim"].to_numpy()
    real, sim = y == 0, y == 1
    print(f"{len(data)} training episodes ({real.sum()} real, {sim.sum()} sim), "
          f"real resampled to 9.37 rows/s")
    print(f"episode length: real {data.loc[real, 'duration_s'].min():.1f}-"
          f"{data.loc[real, 'duration_s'].max():.1f} s, sim "
          f"{data.loc[sim, 'duration_s'].min():.1f}-{data.loc[sim, 'duration_s'].max():.1f} s")

    # Fair check: 5-fold cross-validation, each episode judged by a model that never saw it.
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    print("cross-validated balanced accuracy (1.0 = always right):")
    for name, cols in [("all inputs (used)", inputs), ("17 features only", features),
                       ("episode length only", ["duration_s"])]:
        pred = cross_val_predict(build_detector(), data[cols], y, cv=cv)
        wrong = data.loc[pred != y, "episode"].tolist()
        print(f"  {name:22s} {balanced_accuracy_score(y, pred):.3f}   wrong: {wrong or 'none'}")

    model = build_detector().fit(data[inputs], y)
    joblib.dump({"model": model, "features": features, "inputs": inputs}, ENV_MODEL_PATH)
    print(f"saved {ENV_MODEL_PATH}")


if __name__ == "__main__":
    main()
