"""P4: Clustering -- group episodes into behaviour types with human-readable names.

Setup (chosen in scripts/05_cluster.py, evidence in notes/P4_clusters.md):
- features : all 17 columns of outputs/features.csv
- one model PER ENVIRONMENT (real, sim): clustering both together only split real vs sim,
  because the two environments have different scales
- model    : SimpleImputer(median) -> StandardScaler -> KMeans(k, SEED)
- k        : real 4, sim 2

predict.py uses it like this:
    from src.cluster import load_clusterer, assign
    clu = load_clusterer()
    clu_out = assign(clu, features, sources)   # sources: "real"/"sim" per row (ep.source)
    # columns: episode, cluster, cluster_name
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import OUTPUT_DIR, SEED

MODEL_PATH = OUTPUT_DIR / "cluster_model.joblib"
K = {"real": 4, "sim": 2}
OFFSET = {"real": 0, "sim": K["real"]}     # cluster ids: real 0-3, sim 4-5 (unique across both)

# Names for each cluster id. They match the saved model, which is refit identically with SEED.
# ponytail: if you change K, features or sklearn version, re-check the names against the
# printout of scripts/05_cluster.py before saving.
NAMES = {
    0: "Slows down and lifts wrist before release: wobbles but stands",  # 78% success
    1: "Short hold, arm dips into release: mixed results",              # 54% success
    2: "Wrist twists at release: bumps the tray",                       # 3 episodes, 67%
    3: "Long hold, slow pull-away: bottle often tips",                  # 29% success
    4: "Sim: wide arm swing, fast pull-away: cube tilts while falling, mostly fails",  # 18% success
    5: "Sim: compact arm motion, gentle pull-away: about half succeed",  # 54% success
}


def build_model(k: int):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         KMeans(n_clusters=k, n_init=50, random_state=SEED))


def fit(features: pd.DataFrame) -> dict:
    """Fit one model per environment on features.csv (needs the is_sim column)."""
    cols = [c for c in features.columns if c not in ("episode", "label", "is_sim")]
    models = {}
    for src in ("real", "sim"):
        rows = features["is_sim"] == (src == "sim")
        models[src] = build_model(K[src]).fit(features.loc[rows, cols])
    return {"models": models, "features": cols, "names": NAMES}


def save(clu: dict, path=MODEL_PATH):
    joblib.dump(clu, path)


def load_clusterer(path=MODEL_PATH) -> dict:
    return joblib.load(path)


def assign(clu: dict, features: pd.DataFrame, sources) -> pd.DataFrame:
    """Cluster new episodes.

    features: one row per episode, 'episode' + feature columns (missing values or columns allowed).
    sources : "real" or "sim" for each row, in the same order (ep.source from load.py).
    Returns: episode, cluster, cluster_name.
    """
    X = features.reindex(columns=clu["features"])          # missing columns -> NaN -> median
    sources = np.asarray(sources)
    cluster = np.zeros(len(X), dtype=int)
    for src, model in clu["models"].items():
        rows = sources == src
        if rows.any():
            cluster[rows] = model.predict(X[rows]) + OFFSET[src]
    return pd.DataFrame({
        "episode": features["episode"].to_numpy(),
        "cluster": cluster,
        "cluster_name": [clu["names"][c] for c in cluster],
    })
