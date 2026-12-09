"""Step 4 (P3): train, evaluate and save the success/fail classifier.

    outputs/model.joblib                   -- final model (all 91 episodes, real + sim), used by predict.py
    outputs/p_success.csv                  -- cross-validated p_success per episode (for P5's score)
    outputs/top_features.csv               -- all 17 features ranked by importance (for P5 and the report)
    outputs/figures/classify_confusion.png -- confusion matrix (team folds)
    outputs/figures/classify_roc.png       -- ROC curve (team folds)

The model itself lives in src/classify.py: one random forest for real + sim, 17 features,
500 trees, min_samples_leaf = 5, class_weight = "balanced"; is_sim is not a model input.
Reasoning: notebooks/classification_real_sim.ipynb (real + sim) and
notebooks/classification.ipynb (first real-only model).
This script runs it, saves the figures, and checks the demo-day path on unlabelled CSVs.

Run from the machine_learning folder:
    python scripts/04_classify.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import shutil
import tempfile

import matplotlib
matplotlib.use("Agg")                  # save figures to files, no window needed
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

from src.classify import (evaluate, load_classifier, load_training_data, predict, save_top_features, scores_by_dataset, train_and_save)
from src.config import DATA_DIR, FIGURE_DIR, OUTPUT_DIR
from src.features import build_feature_table
from src.load import SIM_DATA_DIR, load_unlabelled


def save_figures(handoff):
    """Confusion matrix and ROC curve from the cross-validated predictions."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        handoff["label"], handoff["pred_label"], display_labels=["fail", "success"],
        cmap="Blues", colorbar=False, ax=ax)
    ax.set_title("Classifier confusion matrix (team folds)")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "classify_confusion.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_predictions(handoff["label"], handoff["p_success"],
                                     name="random forest", ax=ax)
    ax.plot([0, 1], [0, 1], "k--", label="random guess")
    ax.set_title("Classifier ROC curve (team folds)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "classify_roc.png", dpi=150)
    plt.close(fig)
    print("saved", FIGURE_DIR / "classify_confusion.png")
    print("saved", FIGURE_DIR / "classify_roc.png")


def demo_check(n_files=2):
    """Predict a few real AND sim CSVs WITHOUT labels, like demo day (a mix, source unknown)."""
    picks = {"real": sorted(DATA_DIR.glob("*/*.csv"))[:n_files],
            "sim": sorted(SIM_DATA_DIR.glob("*/*.csv"))[:n_files]}
    for name, paths in picks.items():
        if not paths:
            print(f"\nNOTE: no {name} CSVs found, skipped in the demo check "
                f"(looked in {DATA_DIR if name == 'real' else SIM_DATA_DIR})")
    with tempfile.TemporaryDirectory() as tmp:
        for name, paths in picks.items():
            folder = Path(tmp) / name               # separate folders: real and sim files can share a name
            folder.mkdir()
            for p in paths:
                shutil.copy(p, folder)
        episodes = load_unlabelled(tmp)
    table = build_feature_table(episodes)
    print(f"\nDemo-day check on {len(episodes)} unlabelled CSVs "
        f"(source detected from the frame rate: {[ep.source for ep in episodes]}):")
    print(predict(load_classifier(), table).to_string(index=False))


def main():
    X, y, folds, episodes = load_training_data()
    print(f"{len(X)} episodes (real + sim), {X.shape[1]} features\n")

    handoff = evaluate(X, y, folds, episodes)
    scores_by_dataset(handoff)
    handoff.to_csv(OUTPUT_DIR / "p_success.csv", index=False)
    print("saved", OUTPUT_DIR / "p_success.csv")

    save_figures(handoff)
    model = train_and_save(X, y)
    print("\nTop features (for P5's score):")
    print(save_top_features(model, X, y).to_string(index=False))
    demo_check()


if __name__ == "__main__":
    main()