"""P4: are the clusters stable? Do slightly changed recordings land in the same cluster?

For every training episode, make N_COPIES realistic copies with each of P2's augmentation
methods (src/augment.py), recompute the features, assign them with the SAVED cluster model,
and count how often a copy keeps its original episode's cluster. Nothing is refit.

    outputs/cluster_stability.csv   -- % of copies that keep their cluster, per episode and method

Run after scripts/05_cluster.py:
    python scripts/08_cluster_stability.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.augment import add_noise, crop, scale, stretch
from src.cluster import assign, load_clusterer
from src.config import OUTPUT_DIR, SEED
from src.features import extract_features
from src.load import load_both

N_COPIES = 5
METHODS = {"noise": add_noise, "stretch": stretch, "crop": crop, "scale": scale}


def main():
    clu = load_clusterer()
    ref = pd.read_csv(OUTPUT_DIR / "clusters.csv").set_index("episode")["cluster"]
    rng = np.random.default_rng(SEED)

    rows = []
    for ep in load_both():
        for method, fn in METHODS.items():
            copies = [fn(ep, rng) for _ in range(N_COPIES)]
            feats = pd.DataFrame([{"episode": ep.uid, **extract_features(c)} for c in copies])
            got = assign(clu, feats, [ep.source] * N_COPIES)["cluster"]
            rows.append({"episode": ep.uid, "source": ep.source, "cluster": ref[ep.uid],
                         "method": method, "kept": (got == ref[ep.uid]).mean()})
    res = pd.DataFrame(rows)
    res.to_csv(OUTPUT_DIR / "cluster_stability.csv", index=False)

    print(f"% of copies that keep their original cluster ({N_COPIES} copies per episode per method)\n")
    print((100 * res.pivot_table(index="source", columns="method", values="kept")).round(0).to_string())
    print("\nper cluster (all methods):")
    by = res.groupby("cluster")["kept"].mean().mul(100).round(0)
    print(by.rename(lambda c: f"{c} {clu['names'][c]}").to_string())
    per_ep = res.groupby("episode")["kept"].mean()
    shaky = per_ep[per_ep < 0.5].sort_values()
    print(f"\nepisodes that keep their cluster in under half of the copies ({len(shaky)}):")
    print((100 * shaky).round(0).to_string() if len(shaky) else "none")
    print("\nsaved", OUTPUT_DIR / "cluster_stability.csv")


if __name__ == "__main__":
    main()
