"""P2 stage 4: does augmentation help? Compare n_copies = 0, 5, 10, 20.

Run from the repo folder:  python scripts/04_augment_experiment.py
Saves outputs/augment_experiment.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.augment import make_train_set
from src.config import OUTPUT_DIR, SEED
from src.features import build_feature_table
from src.load import load_both

COPIES = [0, 5, 10, 20]                # 0 = no augmentation (our baseline)


def run_experiment(episodes, folds, n_copies):
    """5-fold cross-validation with n_copies augmented copies of every TRAINING episode."""
    true, pred = [], []                # collect the test answers of all 5 folds
    fold_f1, fold_bal = [], []
    for k in sorted(folds.unique()):
        test_names = set(folds[folds == k].index)
        train = [e for e in episodes if e.uid not in test_names]
        test = [e for e in episodes if e.uid in test_names]

        train_table = make_train_set(train, n_copies, SEED, test_episodes=test)
        test_table = build_feature_table(test)          # test = originals only, never augmented
        features = [c for c in train_table.columns if c not in ("episode", "label", "is_sim")]

        # The scaler is inside the pipeline, so it learns from training rows only.
        model = Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=5000, random_state=SEED)),
        ])
        model.fit(train_table[features], train_table["label"])
        guess = model.predict(test_table[features])

        fold_f1.append(f1_score(test_table["label"], guess))
        fold_bal.append(balanced_accuracy_score(test_table["label"], guess))
        true.extend(test_table["label"])
        pred.extend(guess)

    return {
        "n_copies": n_copies,
        "f1_mean": sum(fold_f1) / len(fold_f1),           # average over the 5 folds
        "f1_std": pd.Series(fold_f1).std(),               # how much the folds disagree
        "bal_acc_mean": sum(fold_bal) / len(fold_bal),
        "bal_acc_std": pd.Series(fold_bal).std(),
        "wrong_of_91": sum(t != p for t, p in zip(true, pred)),
    }


def main():
    episodes = load_both()                              # 48 real + 43 sim
    folds = pd.read_csv(OUTPUT_DIR / "folds.csv").set_index("episode")["fold"]
    results = pd.DataFrame([run_experiment(episodes, folds, n) for n in COPIES])
    print("F1 is for the success class (label 1).")
    print(results.round(3).to_string(index=False))
    out = OUTPUT_DIR / "augment_experiment.csv"
    results.round(4).to_csv(out, index=False)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
