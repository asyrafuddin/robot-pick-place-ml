"""P5: the 0-100 quality score (Task 4).

FORMULA
    score = 100 x ( W_MODEL x p_success  +  W_MOTION x motion_quality )

    p_success      : P3's classifier, probability that the bottle stays upright (0-1)
    motion_quality : weighted average of 3 motion features, each turned into 0-1
                     (0 = like the worst training episodes, 1 = like the best)

Why two parts?
    - p_success says WHETHER the task probably worked (combines 10 features).
    - motion_quality says HOW the arm moved at the key moment (release), using
      3 features that are easy to explain. Two successes can then get different
      scores (a clean one vs a lucky one), which a 0/1 label cannot do.

Run once to save the scaling numbers (from the 48 training episodes):
    python src/score.py
That writes outputs/score_params.json. predict.py loads it, so new episodes are
scaled exactly like the training episodes.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.config import OUTPUT_DIR

PARAMS_PATH = OUTPUT_DIR / "score_params.json"

# ---- The two main weights (they add up to 1) ----
# Half from the model, half from the motion features. The model is the best single
# predictor we have (CV AUC 0.74), but it is only right about 2 times in 3, so it
# should not decide the whole score alone. The motion part keeps the score
# explainable: anyone can see WHICH movement lowered it.
W_MODEL = 0.5
W_MOTION = 0.5

# ---- The 3 motion features and their weights (they add up to 1) ----
# All three are P3's top 3 features (random forest importance), they are not on P1's
# order-linked list, and for all three a LOW value means more likely to fail
# (checked on the 48 training episodes, median success vs fail).
FEATURES = {
    # Elbow angle when the hand opens. Fails release with the elbow more bent
    # (median -0.80 rad vs -0.74 for successes). Strongest feature; clean of
    # recording order (link to success stays 0.33 after removing order).
    "l_el_p_at_release": 0.4,
    # How far the shoulder swings sideways during the whole task. Fails move it
    # less (median 0.49 vs 0.54 rad). Also clean of recording order (0.33).
    "l_sh_r_range": 0.4,
    # How fast the arm pulls away in the 1 s after release. Successes pull away
    # faster (0.68 vs 0.56 rad/s). P1's best single feature, but partly linked to
    # recording order (link drops to 0.19 after removing order), so a smaller weight.
    "speed_post_release": 0.2,
}

# Scale each feature with the 5th and 95th percentile instead of the plain min/max,
# so one unusual episode cannot squeeze all the others into a small range.
LOW_PCT, HIGH_PCT = 5, 95


def fit_params(features: pd.DataFrame) -> dict:
    """Learn the scaling numbers (low, high) of each feature from the training episodes."""
    params = {}
    for name in FEATURES:
        values = features[name].dropna()
        params[name] = {
            "low": float(np.percentile(values, LOW_PCT)),    # "bad" end -> 0
            "high": float(np.percentile(values, HIGH_PCT)),  # "good" end -> 1
        }
    return params


def save_params(params: dict, path: Path = PARAMS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(params, indent=2))


def load_params(path: Path = PARAMS_PATH) -> dict:
    return json.loads(Path(path).read_text())


def feature_quality(values: pd.Series, low: float, high: float) -> pd.Series:
    """Turn one feature into 0-1: low end -> 0 (bad), high end -> 1 (good).

    Values outside the training range are clipped to 0 or 1.
    A missing value (NaN) becomes 0.5: "no information", neither good nor bad.
    """
    q = (values - low) / (high - low)
    return q.clip(0, 1).fillna(0.5)


def motion_quality(features: pd.DataFrame, params: dict) -> pd.Series:
    """Weighted average of the 3 feature qualities (0-1)."""
    total = pd.Series(0.0, index=features.index)
    for name, weight in FEATURES.items():
        if name in features:
            q = feature_quality(features[name], params[name]["low"], params[name]["high"])
        else:
            q = pd.Series(0.5, index=features.index)       # column missing: neutral
        total += weight * q
    return total


def compute_score(features: pd.DataFrame, p_success, params: dict) -> pd.Series:
    """The final 0-100 score for every row of `features`.

    features  : one row per episode, with the feature columns from extract_features()
    p_success : P3's probability of success for the same rows (0-1)
    params    : the scaling numbers from fit_params() / load_params()
    """
    p = pd.Series(np.asarray(p_success, dtype=float), index=features.index).fillna(0.5)
    score = 100 * (W_MODEL * p + W_MOTION * motion_quality(features, params))
    return score.clip(0, 100).round(1)


def main():
    """Fit the scaling numbers on the 48 training episodes and save them."""
    features = pd.read_csv(OUTPUT_DIR / "features.csv")
    params = fit_params(features)
    save_params(params)
    print(f"saved {PARAMS_PATH}")
    for name, p in params.items():
        print(f"  {name:20s} 0 at {p['low']:+.3f}   1 at {p['high']:+.3f}   (weight {FEATURES[name]})")

    # Quick look: scores of the training episodes, using P3's cross-validated p_success
    # (each episode's p_success comes from a model that never saw it).
    p = pd.read_csv(OUTPUT_DIR / "p_success.csv")[["episode", "p_success"]]
    data = features.merge(p, on="episode")
    data["score"] = compute_score(data, data["p_success"], params)
    print("\nFirst 5 episodes:")
    print(data[["episode", "label", "p_success", "score"]].head().to_string(index=False))


if __name__ == "__main__":
    main()
