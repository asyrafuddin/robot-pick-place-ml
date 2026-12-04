"""Step 2: build the SHARED files the whole team uses, from BOTH datasets (real + sim).

    outputs/features.csv  -- one row per episode: episode | label | is_sim | feature columns
    outputs/folds.csv     -- one row per episode: episode | label | is_sim | fold (0-4)
    outputs/effect_sizes.csv -- how well each feature separates success/fail, per dataset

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
from src.load import SIM_DATA_DIR, load_both, load_unlabelled

KEYS = ["episode", "label", "is_sim"]          # columns that are NOT features


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table = build_feature_table(load_both())
    table.to_csv(OUTPUT_DIR / "features.csv", index=False)
    n_sim = int(table["is_sim"].sum())
    print(f"saved features.csv: {len(table)} episodes ({len(table) - n_sim} real, {n_sim} sim) "
          f"x {table.shape[1] - len(KEYS)} features")

    # folds balanced by label AND dataset: every fold has real and sim, success and fail
    group = table["is_sim"].astype(str) + "_" + table["label"].astype(str)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = table[KEYS].copy()
    for k, (_, test_idx) in enumerate(skf.split(folds, group)):
        folds.loc[test_idx, "fold"] = k
    folds["fold"] = folds["fold"].astype(int)
    folds.to_csv(OUTPUT_DIR / "folds.csv", index=False)
    print("saved folds.csv")
    print(folds.groupby("fold").agg(n=("label", "size"), success=("label", "sum"),
                                     sim=("is_sim", "sum")).to_string())

    effect_sizes(table)
    order_check(table)        # Stage 4
    unlabelled_check(table)   # Stage 5
    correlation_check(table)  # Stage 6


def effect_sizes(table: pd.DataFrame) -> None:
    """How well each feature separates success from fail, in real and in sim SEPARATELY.
    Same sign in both = the feature means the same thing in both environments."""
    feats = [c for c in table.columns if c not in KEYS]

    def es(d):
        m = d.groupby("label")[feats].mean().T
        return (m[1] - m[0]) / (d[feats].std() + 1e-12)

    out = pd.DataFrame({"effect_real": es(table[table["is_sim"] == 0]),
                        "effect_sim": es(table[table["is_sim"] == 1])})
    out["same_direction"] = np.sign(out["effect_real"]) == np.sign(out["effect_sim"])
    out = out.reindex(out["effect_sim"].abs().sort_values(ascending=False).index).round(3)
    out.to_csv(OUTPUT_DIR / "effect_sizes.csv")
    print("\nEffect size (success mean - fail mean) / std, per dataset:")
    print(out.to_string())


def order_check(table: pd.DataFrame) -> None:
    """Stage 4: does a feature just follow recording order (episode 1, 2, 3, ...)?
    Done per dataset: each was recorded separately, with its own episode numbers."""
    parts = []
    for is_sim, name in [(0, "real"), (1, "sim")]:
        d = table[table["is_sim"] == is_sim]
        number = d["episode"].str.extract(r"(\d+)$")[0].astype(int)   # "sim_episode_000007" -> 7
        feats = d.drop(columns=KEYS)
        print(f"\n[{name}] label vs episode number:",
              round(d["label"].corr(number, method="spearman"), 3))
        check = pd.DataFrame({
            f"{name}_corr_with_order": feats.corrwith(number, method="spearman"),
            f"{name}_corr_with_label": feats.corrwith(d["label"], method="spearman")}).round(3)
        flagged = check[check[f"{name}_corr_with_order"].abs() > 0.4]
        print(f"[{name}] features most linked to recording order (|corr| > 0.4 = suspicious):")
        print(flagged.to_string() if len(flagged) else "  none")
        parts.append(check)
    pd.concat(parts, axis=1).to_csv(OUTPUT_DIR / "order_check.csv")

def unlabelled_check(table: pd.DataFrame, n: int = 3) -> None:
    """Stage 5: features from a folder WITHOUT labels must equal the labelled ones."""
    picks = {"real": sorted(DATA_DIR.glob("*/*.csv"))[:n],         # first n real CSVs
             "sim": sorted(SIM_DATA_DIR.glob("*/*.csv"))[:n]}      # first n sim CSVs
    with tempfile.TemporaryDirectory() as tmp:                     # deleted automatically after
        for source, paths in picks.items():
            for p in paths:
                (Path(tmp) / source).mkdir(exist_ok=True)          # keeps same-named files apart
                shutil.copy(p, Path(tmp) / source)
        demo = build_feature_table(load_unlabelled(tmp))           # no labels, no source given
    ref = table.set_index("episode").loc[demo["episode"]].drop(columns="label")
    same = np.allclose(demo.set_index("episode").drop(columns="label").to_numpy(), ref.to_numpy())
    print(f"\nUnlabelled check on {list(demo['episode'])}: labels = {list(demo['label'])}, "
          f"features identical = {same}")
    
def correlation_check(table: pd.DataFrame, limit: float = 0.95) -> None:
    """Stage 6: heatmap of feature-feature correlation; list near-duplicate pairs."""
    corr = table.drop(columns=KEYS).corr()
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
