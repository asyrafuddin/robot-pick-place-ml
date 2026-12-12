"""P5: the 0-100 quality score (Task 4).

FORMULA (the same in every environment)
    score = 100 x ( W_MODEL x p_success  +  W_MOTION x motion_quality )

    p_success      : P3's classifier, probability that the object stays upright (0-1)
    motion_quality : weighted average of 3 motion features, each turned into 0-1
                     (0 = like the worst training episodes, 1 = like the best)

Why two parts?
    - p_success says WHETHER the task probably worked (it combines many features).
    - motion_quality says HOW the arm moved around the release, with 3 features that
      are easy to explain, so two successes can get different scores.

Why different motion features for real and sim?
    The real robot places a bottle; the simulation places a cube, in different scenes.
    Most features mean OPPOSITE things in the two: e.g. pulling the arm away fast after
    release goes with success in real but with failure in sim. One shared set would
    cancel itself out, so each environment gets the 3 features that work for it.
    The structure of the formula and the 50/50 split stay the same. This matches P4,
    who also clusters each environment separately. On demo day, which environment a
    file comes from is decided by the movement-based detector (src/detect_env.py),
    because real test files are resampled to the sim frame rate.

Run once to save the scaling numbers (from the 91 training episodes):
    python src/score.py
That writes outputs/score_params.json. predict.py loads it, so new episodes are
scaled exactly like the training episodes of their own environment.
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
# predictor we have, but it is far from perfect, so it should not decide the whole
# score alone. The motion part keeps the score explainable: anyone can see WHICH
# movement lowered it.
W_MODEL = 0.5
W_MOTION = 0.5

# ---- The 3 motion features per environment: name -> (weight, direction) ----
# direction +1: a HIGH value is good (more likely success)
# direction -1: a LOW value is good  (a high value means more likely to fail)
# Chosen with outputs/features.csv: each feature separates success from fail in its
# environment AND keeps that link after removing recording order (P1's order check).
FEATURES = {
    "real": {
        # How much the shoulder rolls in the last second before release.
        # Successes adjust the shoulder more while placing. The cleanest real feature:
        # its link to success is the largest after removing recording order (0.23).
        "sh_r_pre_change": (0.4, +1),
        # How long the hand takes to open after the release starts.
        # Successes open more slowly (a gentler let-go). Link after removing order 0.17.
        # Since real data is resampled to 9.37 rows/s it only takes 3 values (0, 0.107,
        # 0.213 s), but it still gave the best real score of the options we tested.
        "open_time_s": (0.3, +1),
        # How fast the arm pulls away in the 1 s after release. Successes pull away
        # faster (clean release). Strongest raw separation (AUC 0.68), but partly
        # linked to recording order (0.19 after removing order), so not the top weight.
        "speed_post_release": (0.3, +1),
    },
    "sim": {
        # Arm speed after release compared with its carrying speed.
        # A fast pull-away knocks or tips the cube (P4's cluster 4 "fast pull-away:
        # mostly fails"). Strongest sim feature (AUC 0.26 = strong in the fail
        # direction; link after removing order -0.31).
        "speed_post_ratio": (0.4, -1),
        # Arm speed just before release compared with its carrying speed.
        # Still moving when letting go makes the cube tilt while falling.
        "speed_pre_ratio": (0.3, -1),
        # Elbow pitch change in the last second before release (positive = the elbow
        # straightens, lowering the cube before letting go). Successes lower it more,
        # so the cube falls a shorter distance and tilts less. AUC 0.66 (high = good).
        "el_p_pre_change": (0.3, +1),
    },
}

# Scale each feature with the 5th and 95th percentile instead of the plain min/max,
# so one unusual episode cannot squeeze all the others into a small range.
LOW_PCT, HIGH_PCT = 5, 95


def fit_params(features: pd.DataFrame) -> dict:
    """Learn the scaling numbers of each feature, separately for real and sim.

    features needs the is_sim column (0 = real, 1 = sim), as in outputs/features.csv.
    """
    params = {}
    for env, feats in FEATURES.items():
        rows = features[features["is_sim"] == (env == "sim")]
        params[env] = {}
        for name in feats:
            values = rows[name].dropna()
            params[env][name] = {
                "p5": float(np.percentile(values, LOW_PCT)),    # -> 0 before direction
                "p95": float(np.percentile(values, HIGH_PCT)),  # -> 1 before direction
            }
    return params


def save_params(params: dict, path: Path = PARAMS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(params, indent=2))


def load_params(path: Path = PARAMS_PATH) -> dict:
    return json.loads(Path(path).read_text())


def feature_quality(values: pd.Series, p5: float, p95: float, direction: int) -> pd.Series:
    """Turn one feature into 0-1, where 1 is always the GOOD end.

    Values outside the training range are clipped to 0 or 1.
    A missing value (NaN) becomes 0.5: "no information", neither good nor bad.
    """
    q = ((values - p5) / (p95 - p5)).clip(0, 1)
    if direction < 0:
        q = 1 - q                      # high value is bad -> flip so 1 stays "good"
    return q.fillna(0.5)


def motion_quality(features: pd.DataFrame, sources, params: dict) -> pd.Series:
    """Weighted average of the 3 feature qualities (0-1) of each row's environment."""
    sources = pd.Series(np.asarray(sources), index=features.index)
    total = pd.Series(0.5, index=features.index)          # unknown environment: neutral
    for env, feats in FEATURES.items():
        rows = sources == env
        if not rows.any():
            continue
        part = pd.Series(0.0, index=features.index[rows])
        for name, (weight, direction) in feats.items():
            if name in features:
                p = params[env][name]
                q = feature_quality(features.loc[rows, name], p["p5"], p["p95"], direction)
            else:
                q = 0.5                                   # column missing: neutral
            part += weight * q
        total[rows] = part
    return total


def compute_score(features: pd.DataFrame, p_success, sources, params: dict) -> pd.Series:
    """The final 0-100 score for every row of `features`.

    features  : one row per episode, with the feature columns from extract_features()
    p_success : P3's probability of success for the same rows (0-1)
    sources   : "real" or "sim" for the same rows (from src/detect_env.py on demo day)
    params    : the scaling numbers from fit_params() / load_params()
    """
    p = pd.Series(np.asarray(p_success, dtype=float), index=features.index).fillna(0.5)
    score = 100 * (W_MODEL * p + W_MOTION * motion_quality(features, sources, params))
    return score.clip(0, 100).round(1)


def main():
    """Fit the scaling numbers on the 91 training episodes and save them."""
    features = pd.read_csv(OUTPUT_DIR / "features.csv")
    params = fit_params(features)
    save_params(params)
    print(f"saved {PARAMS_PATH}")
    for env, feats in FEATURES.items():
        print(f"  {env}:")
        for name, (weight, direction) in feats.items():
            p = params[env][name]
            good = "high" if direction > 0 else "low"
            print(f"    {name:20s} weight {weight}  good = {good:4s}  "
                  f"scaled between {p['p5']:+.3f} and {p['p95']:+.3f}")


if __name__ == "__main__":
    main()
