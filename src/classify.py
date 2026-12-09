"""P3: Classification -- predict success (1) or fail (0) for each episode.

Final setup (chosen in notebooks/classification_real_sim.ipynb; the first real-only
model is in notebooks/classification.ipynb):
- data     : all 91 episodes, real (48) + sim (43), ONE model for both
- features : the 17 features in outputs/features.csv; is_sim is NOT a model input
            (P1: demo data is a mix and we are not told which is which)
- model    : SimpleImputer(median) -> RandomForest(500 trees, min_samples_leaf=5,
            max_features="sqrt", class_weight="balanced")
- no augmentation (P2's make_train_set gave no reliable gain; notes/P2_augmentation.md)

Run from the machine_learning folder:
    python src/classify.py

It prints the cross-validated results on outputs/folds.csv and saves:
    outputs/model.joblib       final model trained on all 91 episodes, real + sim (for predict.py)
    outputs/p_success.csv      cross-validated p_success per episode (for P5's score)
    outputs/top_features.csv   all 17 features, ranked by importance (for P5 and the report)

predict.py uses it like this:
    from src.classify import load_classifier, predict
    clf = load_classifier()
    cls_out = predict(clf, features)    # columns: episode, pred_label, p_success, confidence
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score, roc_auc_score)
from sklearn.model_selection import LeaveOneOut, PredefinedSplit, cross_val_predict
from sklearn.pipeline import make_pipeline

from src.config import OUTPUT_DIR, SEED

MODEL_PATH = OUTPUT_DIR / "model.joblib"
THRESHOLD = 0.5               # p_success >= THRESHOLD -> pred_label 1 (success)
UNCERTAIN_BAND = (0.4, 0.6)   # p_success inside this range -> confidence "low"

# The 8 order-linked features from the old real-only data no longer exist in the
# new features.csv (17 features, real + sim), so nothing is removed here.
ORDER_LINKED = []

def build_model():
    """The final pipeline. Every step is refit inside each CV fold (no leakage).

    SimpleImputer fills a missing feature (NaN) with the training median, so an
    episode whose features could not be computed still gets a prediction on demo day.
    All 17 features are used (no SelectKBest): SelectKBest scores features over real + sim
    mixed, so it drops features whose direction flips between the two datasets.
    min_samples_leaf=5: every leaf holds at least 5 episodes, so the trees cannot
    memorise single episodes (91 episodes is small).
    """
    return make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(n_estimators=500, min_samples_leaf=5, max_features="sqrt", class_weight="balanced", random_state=SEED),
    )


def load_training_data():
    """Return X (feature columns used by the model), y (labels), folds, episode names."""
    features = pd.read_csv(OUTPUT_DIR / "features.csv")
    folds = pd.read_csv(OUTPUT_DIR / "folds.csv")
    data = features.merge(folds[["episode", "fold"]], on="episode")
    X = data.drop(columns=["episode", "label", "fold", "is_sim"] + ORDER_LINKED)   # is_sim: report only
    return X, data["label"], data["fold"], data["episode"]


def confidence(p) -> np.ndarray:
    """'low' when p_success is inside UNCERTAIN_BAND (model unsure), otherwise 'high'."""
    p = np.asarray(p)
    lo, hi = UNCERTAIN_BAND
    return np.where((p > lo) & (p < hi), "low", "high")


def evaluate(X, y, folds, episodes):
    """Cross-validate on the team folds (plus a leave-one-out check); return p_success."""
    p_cv = cross_val_predict(build_model(), X, y, cv=PredefinedSplit(folds), method="predict_proba")[:, 1]
    pred = (p_cv >= THRESHOLD).astype(int)

    majority = max(y.mean(), 1 - y.mean())
    print(f"CV accuracy on outputs/folds.csv: {accuracy_score(y, pred):.3f} "
        f"(baseline 'always the bigger class' = {majority:.3f})")
    print(f"CV balanced accuracy: {balanced_accuracy_score(y, pred):.3f} (always one class = 0.500)")
    print(f"CV F1 (success): {f1_score(y, pred):.3f}")
    print(f"CV ROC AUC: {roc_auc_score(y, p_cv):.3f} (random guess = 0.500)")

    loo_pred = cross_val_predict(build_model(), X, y, cv=LeaveOneOut())
    print(f"Leave-one-out accuracy: {accuracy_score(y, loo_pred):.3f}")

    print("\nConfusion matrix (rows = true, columns = predicted):")
    print(pd.DataFrame(confusion_matrix(y, pred), index=["true fail", "true success"], columns=["pred fail", "pred success"]))
    print()
    print(classification_report(y, pred, target_names=["fail", "success"]))

    conf = confidence(p_cv)
    correct = pred == y.to_numpy()
    lo, hi = UNCERTAIN_BAND
    print(f"Accuracy by confidence (low = p_success between {lo} and {hi}):")
    for level in ["high", "low"]:
        mask = conf == level
        print(f"  {level:4s}: {mask.sum():2d} episodes, accuracy {correct[mask].mean():.3f}")
    print()

    return pd.DataFrame({
        "episode": episodes,
        "label": y,
        "p_success": p_cv.round(3),
        "pred_label": pred,
        "confidence": conf,
    })

def scores_by_dataset(handoff):
    """Accuracy for real and sim separately. is_sim is NOT a model input; it is used only here."""
    is_sim = pd.read_csv(OUTPUT_DIR / "features.csv").set_index("episode")["is_sim"]
    dataset = handoff["episode"].map(is_sim).map({0: "real", 1: "sim"})
    print("Scores per dataset (team folds; is_sim used only for this report):")
    for name, part in handoff.groupby(dataset):
        yt, yp = part["label"], part["pred_label"]
        print(f"  {name:4s}: {len(part):2d} episodes, accuracy {accuracy_score(yt, yp):.3f}, "
            f"balanced accuracy {balanced_accuracy_score(yt, yp):.3f} "
            f"(baseline {max(yt.mean(), 1 - yt.mean()):.3f})")
    print()


def train_and_save(X, y):
    """Train the final model on ALL episodes and save it with its feature list."""
    model = build_model().fit(X, y)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": list(X.columns), "threshold": THRESHOLD},
                MODEL_PATH)
    print(f"Final model: {len(X)} episodes, {X.shape[1]} features: {list(X.columns)}")
    print("saved", MODEL_PATH)
    return model


def save_top_features(model, X, y, path=OUTPUT_DIR / "top_features.csv"):
    """All 17 features, ranked by random-forest importance (for P5 and the report).
    higher_means: what a HIGHER value of the feature goes with in the training data
    (mean of successes vs mean of fails, real + sim together). Many features point the
    opposite way in real vs sim: see outputs/effect_sizes.csv for each dataset.
    """
    importance = model.named_steps["randomforestclassifier"].feature_importances_
    success_mean = X[y == 1].mean()
    fail_mean = X[y == 0].mean()
    table = pd.DataFrame({
        "feature": X.columns,
        "importance": importance.round(3),
        "higher_means": np.where(success_mean.to_numpy() > fail_mean.to_numpy(), "success", "fail"),
        "success_mean": success_mean.to_numpy().round(4),
        "fail_mean": fail_mean.to_numpy().round(4),
    }).sort_values("importance", ascending=False)
    table.insert(0, "rank", range(1, len(table) + 1))
    table.to_csv(path, index=False)
    print("saved", path)
    return table

# used by predict.py
def load_classifier(path: Path = MODEL_PATH) -> dict:
    """Load the saved classifier bundle (model, feature list, threshold)."""
    return joblib.load(path)


def predict(clf: dict, features: pd.DataFrame) -> pd.DataFrame:
    """Predict new episodes.

    features: one row per episode with an 'episode' column and the feature columns
    from extract_features() (no labels needed). Missing columns or NaN values are
    allowed: they are filled with the training median by the model's imputer.
    Returns: episode, pred_label (1 = success, 0 = fail), p_success, confidence.
    """
    X = features.reindex(columns=clf["features"])          # missing columns -> NaN
    missing = [c for c in clf["features"] if c not in features.columns]
    if missing:
        print(f"WARNING: {len(missing)} feature columns missing, filled with training median: {missing}")
    p = clf["model"].predict_proba(X)[:, 1]
    return pd.DataFrame({
        "episode": features["episode"].to_numpy(),
        "pred_label": (p >= clf["threshold"]).astype(int),
        "p_success": p.round(3),
        "confidence": confidence(p),
    })


def main():
    X, y, folds, episodes = load_training_data()
    print(f"{len(X)} episodes (real + sim), {X.shape[1]} features\n")

    handoff = evaluate(X, y, folds, episodes)
    scores_by_dataset(handoff)
    handoff.to_csv(OUTPUT_DIR / "p_success.csv", index=False)
    print("saved", OUTPUT_DIR / "p_success.csv\n")

    model = train_and_save(X, y)
    print(save_top_features(model, X, y).to_string(index=False))

if __name__ == "__main__":
    main()