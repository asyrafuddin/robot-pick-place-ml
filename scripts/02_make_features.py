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

import shutil
import tempfile

import matplotlib
matplotlib.use("Agg")                  # save figures to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.config import DATA_DIR, FIGURE_DIR, N_FOLDS, OUTPUT_DIR, SEED
from src.features import build_feature_table
from src.load import load_all, load_unlabelled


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
    order_check(table)        # Stage 4
    unlabelled_check(table)   # Stage 5
    correlation_check(table)  # Stage 6

def order_check(table: pd.DataFrame) -> None:
    """Stage 4: does a feature just follow recording order (episode 1, 2, 3, ...)?"""
    number = table["episode"].str.extract(r"(\d+)")[0].astype(int)   # "episode_000007" -> 7
    feats = table.drop(columns=["episode", "label"])
    corr_order = feats.corrwith(number, method="spearman")         # feature vs episode number
    corr_label = feats.corrwith(table["label"], method="spearman") # feature vs success/fail
    print("\nlabel vs episode number:", round(table["label"].corr(number, method="spearman"), 3))
    check = pd.DataFrame({"corr_with_order": corr_order, "corr_with_label": corr_label}).round(3)
    check = check.reindex(check["corr_with_order"].abs().sort_values(ascending=False).index)
    print("Features most linked to recording order (|corr| > 0.4 = suspicious):")
    print(check[check["corr_with_order"].abs() > 0.4].to_string())
    check.to_csv(OUTPUT_DIR / "order_check.csv")

def unlabelled_check(table: pd.DataFrame, n: int = 3) -> None:
    """Stage 5: features from a folder WITHOUT labels must equal the labelled ones."""
    picks = sorted(DATA_DIR.glob("*/*.csv"))[:n]                    # first n CSVs (any label)
    with tempfile.TemporaryDirectory() as tmp:                     # deleted automatically after
        for p in picks:
            shutil.copy(p, tmp)                                    # flat folder, like demo day
        demo = build_feature_table(load_unlabelled(tmp))
    ref = table.set_index("episode").loc[demo["episode"]].drop(columns="label")
    same = np.allclose(demo.set_index("episode").drop(columns="label").to_numpy(), ref.to_numpy())
    print(f"\nUnlabelled check on {list(demo['episode'])}: labels = {list(demo['label'])}, "
          f"features identical = {same}")
    
def correlation_check(table: pd.DataFrame, limit: float = 0.95) -> None:
    """Stage 6: heatmap of feature-feature correlation; list near-duplicate pairs."""
    corr = table.drop(columns=["episode", "label"]).corr()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(13, 11))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)        # red = +1, blue = -1
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(corr)), corr.columns, fontsize=7)
    fig.colorbar(im, ax=ax, label="correlation")
    ax.set_title("Feature correlation (|r| > 0.95 = near-duplicates)")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "feature_correlation.png", dpi=110)
    plt.close(fig)
    cols = list(corr.columns)
    pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(cols) for b in cols[i + 1:]
             if abs(corr.loc[a, b]) > limit]
    print(f"\nFeature pairs with |correlation| > {limit}:")
    for a, b, r in sorted(pairs, key=lambda p: -abs(p[2])):
        print(f"  {a:28s} {b:28s} {r:+.3f}")

if __name__ == "__main__":
    main()
