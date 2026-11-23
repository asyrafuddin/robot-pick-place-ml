"""Step 2: build the SHARED files the whole team uses.

    outputs/features.csv  -- one row per episode: episode | label | feature columns
    outputs/folds.csv     -- one row per episode: episode | label | fold (0-4)

Everyone (classification, clustering, metric) must use these same folds,
so results are comparable and nobody accidentally tests on training data.

Run from the machine_learning folder:
    python scripts/02_make_features.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.config import N_FOLDS, OUTPUT_DIR, SEED
from src.features import build_feature_table
from src.load import load_all


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table = build_feature_table(load_all())
    table.to_csv(OUTPUT_DIR / "features.csv", index=False)
    print(f"saved features.csv: {table.shape[0]} episodes x {table.shape[1] - 2} features")

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = table[["episode", "label"]].copy()
    for k, (_, test_idx) in enumerate(skf.split(folds, folds["label"])):
        folds.loc[test_idx, "fold"] = k
    folds["fold"] = folds["fold"].astype(int)
    folds.to_csv(OUTPUT_DIR / "folds.csv", index=False)
    print("saved folds.csv")

    # Quick look: which features differ most between success and fail?
    feats = table.drop(columns=["episode", "label"])
    means = feats.groupby(table["label"]).mean().T
    means.columns = ["fail_mean", "success_mean"]
    means["effect_size"] = (means["success_mean"] - means["fail_mean"]) / (feats.std() + 1e-12)
    means = means.reindex(means["effect_size"].abs().sort_values(ascending=False).index)
    print("\nTop 10 features separating success from fail (|effect size| = difference / std):")
    print(means.head(10).round(3).to_string())


if __name__ == "__main__":
    main()
