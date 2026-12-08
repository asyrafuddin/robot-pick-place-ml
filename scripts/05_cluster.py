"""Step 5 (P4): fit the clusters, print the evidence used to name them, save the model.

    outputs/cluster_model.joblib   -- clustering models + names (for predict.py)
    outputs/clusters.csv           -- cluster of every training episode, with label and notes

Evidence printed per cluster: size, success rate, episode numbers (to catch recording-order
clusters), the features that set it apart (z-scores), and the video notes of its episodes
(P1's real + sim notes, P4's own notes on the 48 real episodes).

Run from the repo folder:
    python scripts/05_cluster.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.cluster import K, MODEL_PATH, assign, fit, load_clusterer, save
from src.config import OUTPUT_DIR, SEED

pd.set_option("display.width", 200, "display.max_colwidth", 70)


def load_notes() -> pd.DataFrame:
    """All video notes keyed by the features.csv episode id (real_/sim_ prefix)."""
    p1 = pd.read_csv(OUTPUT_DIR / "p1_video_notes.csv")
    p1["episode"] = "real_" + p1["Episode"]
    sim = pd.read_csv(OUTPUT_DIR / "p1_sim_video_notes.csv")
    sim["episode"] = "sim_" + sim["Episode"]
    p4 = pd.read_csv(OUTPUT_DIR / "p4_episode_notes.csv")
    real = p1[["episode", "After release", "Fail reason", "Release height", "Landing spot"]].merge(
        p4[["episode", "Lowering amount", "Pre-grip issue", "Bottle orientation / tilt",
            "Tray nudged", "Arm/hand jitter"]], on="episode", how="left")
    sim = sim[["episode", "Tilt / rotation", "When", "Final pose", "Position in box"]].merge(
        pd.read_csv(OUTPUT_DIR / "p4_sim_scene.csv")[["episode", "Scene"]], on="episode", how="left")
    return pd.concat([real, sim], ignore_index=True)


def main():
    features = pd.read_csv(OUTPUT_DIR / "features.csv")
    cols = [c for c in features.columns if c not in ("episode", "label", "is_sim")]

    # 1. how many clusters? silhouette per environment (1 = clear groups, 0 = overlapping)
    for src in ("real", "sim"):
        Z = StandardScaler().fit_transform(features.loc[features["is_sim"] == (src == "sim"), cols])
        sil = {k: silhouette_score(Z, KMeans(k, n_init=50, random_state=SEED).fit_predict(Z))
               for k in range(2, 7)}
        print(f"[{src}] silhouette by k: " + ", ".join(f"{k}={s:.3f}" for k, s in sil.items())
              + f"  -> using k={K[src]}")

    # 2. fit, save, and re-load (checks the demo-day path)
    save(fit(features))
    clu = load_clusterer()
    sources = np.where(features["is_sim"] == 1, "sim", "real")
    out = assign(clu, features, sources)
    assert (out["episode"] == features["episode"]).all()
    print(f"\nsaved {MODEL_PATH}")

    # 3. evidence per cluster
    data = features.merge(out, on="episode").merge(load_notes(), on="episode", how="left")
    data["num"] = data["episode"].str[-6:].astype(int)
    note_cols = {"real": ["After release", "Fail reason", "Release height", "Lowering amount",
                          "Tray nudged", "Arm/hand jitter"],
                 "sim": ["Scene", "Tilt / rotation", "When", "Final pose", "Position in box"]}
    for src in ("real", "sim"):
        d = data[sources == src]
        z = (d[cols] - d[cols].mean()) / d[cols].std()
        print(f"\n{'=' * 30} {src.upper()} ({len(d)} episodes) {'=' * 30}")
        for c, g in d.groupby("cluster"):
            inc = d["cluster"] == c
            top = z[inc].mean().sort_values(key=abs, ascending=False)[:4]
            order_r = spearmanr(inc, d["num"])[0]
            print(f"\n-- cluster {c}: {clu['names'][c]!r}  n={len(g)}  success={g['label'].mean():.0%}"
                  f"  order corr={order_r:+.2f}")
            print("   episodes:", sorted(g["num"]))
            print("   stands out:", ", ".join(f"{f} {v:+.1f}" for f, v in top.items()))
            for n in note_cols[src]:
                print(f"   {n}: {g[n].fillna('-').value_counts().to_dict()}")
            if src == "real":
                pre = g["Pre-grip issue"].notna().sum()
                tilt = g["Bottle orientation / tilt"].dropna().tolist()
                print(f"   pre-grip issue: {pre}/{len(g)}   tilt notes: {tilt}")

    data[["episode", "label", "cluster", "cluster_name"]].to_csv(OUTPUT_DIR / "clusters.csv", index=False)
    print("\nsaved", OUTPUT_DIR / "clusters.csv")


if __name__ == "__main__":
    main()
