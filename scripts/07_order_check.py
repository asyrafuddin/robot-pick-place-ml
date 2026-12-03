"""P2 stage 5: order check. Does the model learn the motion, or just "early vs late"?

Train on episodes 1-24 and test on 25-48, then the reverse.
Run from the repo folder:  python scripts/07_order_check.py
Saves outputs/order_split.csv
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
from src.load import load_all

# P1's list of features that follow recording order (notes/P1_findings_for_team.md)
ORDER_LINKED = ["l_wr_r_range", "l_sh_y_range", "duration_s", "after_release_s",
                "t_release_s", "arm_path_length", "t_grasp_s", "l_wr_y_range"]


def episode_number(ep):
    """episode_000025 -> 25. Only used to SPLIT the data, never as a feature."""
    return int(ep.name.split("_")[1])


def run_split(train, test, n_copies, drop_order):
    """Train on `train` (plus augmented copies), test on the untouched `test` episodes."""
    train_table = make_train_set(train, n_copies, SEED, test_episodes=test)
    test_table = build_feature_table(test)
    features = [c for c in train_table.columns if c not in ("episode", "label")]
    if drop_order:
        features = [c for c in features if c not in ORDER_LINKED]

    # Same simple model as stage 4, so the numbers can be compared.
    model = Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=5000, random_state=SEED)),
    ])
    model.fit(train_table[features], train_table["label"])
    true = test_table["label"]
    guess = model.predict(test_table[features])
    return {
        "n_features": len(features),
        "f1": f1_score(true, guess),
        "bal_acc": balanced_accuracy_score(true, guess),
        "wrong": int((true != guess).sum()),
        "n_test": len(test),
        "pred_success": int(guess.sum()),        # how many it called success
        "true_success": int(true.sum()),         # how many really were
    }


def main():
    episodes = load_all()
    early = [e for e in episodes if episode_number(e) <= 24]
    late = [e for e in episodes if episode_number(e) > 24]
    splits = [("train 1-24, test 25-48", early, late),
              ("train 25-48, test 1-24", late, early)]

    rows = []
    for split_name, train, test in splits:
        for drop_order in (False, True):
            for n_copies in (0, 5):
                result = run_split(train, test, n_copies, drop_order)
                rows.append({"split": split_name,
                             "features": "no order-linked" if drop_order else "all",
                             "n_copies": n_copies, **result})
    results = pd.DataFrame(rows)
    print("F1 is for the success class (label 1). Guessing at random gives bal_acc 0.5.")
    print(results.round(3).to_string(index=False))
    out = OUTPUT_DIR / "order_split.csv"
    results.round(4).to_csv(out, index=False)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
