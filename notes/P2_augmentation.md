# P2: Augmentation and robustness

Dec 9, 2026

**In one line:** augmentation is safe to use but does not clearly improve the classifier, the recording-order check shows the model does not carry over well between early and late episodes, and `predict.py` does not crash on bad input but **currently gives wrong labels because the saved model is out of date**.

> **Urgent for P3 and P5:** `outputs/model.joblib` was trained on the old features. Only 3 of its 28 inputs still exist, so on the 43 sim files it says "fail" for all of them (`p_success` 0.42 to 0.43). `python src/classify.py` also stops with a `KeyError` on the old column names. See "Break test".

## What P2 hands over

| File | What it is |
|---|---|
| `src/augment.py` | `add_noise`, `stretch`, `crop`, `scale`, `augment()`, `make_train_set()` |
| `src/phases_hmm.py` | Task phases with a Hidden Markov Model (check on `find_phases`) |
| `scripts/03_augment_check.py` | Plot of the 4 methods and the fold leakage check |
| `scripts/04_augment_experiment.py` | n_copies = 0, 5, 10, 20 (`outputs/augment_experiment.csv`) |
| `scripts/07_order_check.py` | Train early, test late and the reverse (`outputs/order_split.csv`) |
| `scripts/09_break_test.py` | Strange input for `predict.py` |

## The four methods

| Method | What it does | Setting |
|---|---|---|
| `add_noise` | Tiny random wiggle on every joint | 0.2% of each joint's range |
| `stretch` | Slightly slower or faster recording | 90% to 110% as long |
| `crop` | Cuts a little off the start and end | up to 5%, keeps the grasp and 1 s after release |
| `scale` | Slightly smaller or bigger arm movement | 95% to 105%, hand joints untouched |

Checked: 1820 copies (91 episodes x 20) give no missing feature values and keep their labels.

**Why 0.2% noise:** in an early test on the real data, 1% noise made arm jerk about 75% bigger.

**Updated for the sim data:** `crop` and `stretch` now use each episode's own frame rate (30 fps real, about 9.3 fps sim), and the leakage checks use `ep.uid`, because real and sim share episode names. Before this fix `03_augment_check.py` put test episodes into the training table and `04_augment_experiment.py` crashed.

## Does augmentation help?

Logistic regression, 17 features (`is_sim` not used), the team's 5 folds, 91 episodes. Copies are made from training episodes only.

| n_copies | F1 (success) | Balanced accuracy | Wrong of 91 |
|---|---|---|---|
| 0 | 0.53 | 0.55 | 41 |
| 5 | 0.53 | 0.57 | 40 |
| 10 | 0.51 | 0.54 | 42 |
| 20 | 0.51 | 0.54 | 42 |

**No clear gain.** The differences are smaller than the spread between folds (about 0.06 to 0.09). The copies are very close to their originals, so they add little new information. This agrees with P3, who found no reliable gain.

## Recording-order check (real data)

| Split | n_copies | Balanced accuracy | Predicted success / true success |
|---|---|---|---|
| Train 1-24, test 25-48 | 0 | 0.50 | 16 / 18 |
| Train 1-24, test 25-48 | 5 | 0.50 | 16 / 18 |
| Train 25-48, test 1-24 | 0 | 0.57 | 22 / 9 |
| Train 25-48, test 1-24 | 5 | 0.60 | 21 / 9 |

0.50 is the same as guessing. A model trained on one half of the recordings does poorly on the other half, so cross-validation scores may be optimistic for new data.

## HMM phases (real data)

A 5-state left-to-right Gaussian HMM on the commanded left-arm joints, fitted without labels.

| HMM change compared with `find_phases` | Median | Middle half |
|---|---|---|
| Start of phase 2 vs grasp | +0.58 s | +0.23 to +0.81 s |
| Start of last phase vs release | +0.43 s | +0.37 to +0.50 s |

The arm starts to move away a steady 0.4 s after the hand release, which supports the release frame that most features are built on. The grasp match is looser.

## Break test of `predict.py`

`python scripts/09_break_test.py`. No case ended in a Python traceback.

| Input | Result |
|---|---|
| One file, extra column, reversed columns, subfolders | Runs, one row per file |
| 20 rows, 1 row, blank cells | Runs and writes a row. With 1 row or blank cells there are no features, so the answer comes from filled-in values |
| Empty or junk file next to a good one | Bad files skipped with a warning |
| Header only, or a missing joint column (only file) | Stops with a clear error, no output |
| Two files with the same name in different subfolders | Two rows with the same `episode` name |

**For P3 (blocking):** retrain on the current `features.csv`. In `load_training_data()`, also drop `is_sim`, and add `errors="ignore"` to the `drop`, then run `python src/classify.py` and commit `model.joblib`. I tried this on a throwaway copy: cross-validated balanced accuracy 0.64, and the sim files got 33 fail and 10 success.

**For P5 (your call):**
- A skipped file gets no row in `predictions.csv`. A neutral row may be safer on demo day.
- Duplicate file names cannot be told apart in the output.

## Caveats

- The augmentation and order results use a simple logistic regression, not P3's final model.
- The HMM was only run on the real data and the left arm.
- The break test was run on Linux with the pinned package versions, not yet on the demo computer.
