# P3: Classification (Task 2)

Dec 11, 2026

**In one line:** one random forest predicts success or fail for real and sim episodes from the 17 joint features, without `is_sim`; balanced accuracy is about 0.64–0.67 (guessing = 0.5), better on sim than on real.

> **Status:** retrained on P1's rebuilt features.csv (Dec 10, #27: real training files resampled to 9.37 rows/s, like the demo test files). 91 episodes (48 real + 43 sim). Tested end to end with `predict.py` on the 48 real and the 43 sim CSVs.

## What P3 hands over

| File | What it is |
|---|---|
| `outputs/model.joblib` | The final model (trained on all 91 episodes), its 17 feature names and the 0.5 threshold |
| `outputs/p_success.csv` | Cross-validated `p_success`, `pred_label` and `confidence` for all 91 episodes (for P5's score) |
| `outputs/top_features.csv` | All 17 features ranked by importance |
| `outputs/classification_errors.csv` | The 30 cross-validated mistakes, joined with P1's real and sim video notes |
| `src/classify.py` | `load_classifier()` and `predict()` for `predict.py`; `python src/classify.py` retrains |
| `scripts/04_classify.py` | Retrains, saves the outputs and figures, and runs a demo check on unlabelled CSVs |
| `notebooks/classification_real_sim.ipynb` | How the model was chosen (real + sim) |
| `notebooks/classification.ipynb` | The first model on the 48 real episodes |

## The model

`SimpleImputer(median)` → `RandomForest(500 trees, min_samples_leaf=5, max_features="sqrt", class_weight="balanced")` on all 17 features.

- **One model for real and sim, `is_sim` not an input** (P1's rule: demo data is a mix and we are not told which is which). `is_sim` is used only to report scores per dataset. Because the model never uses the frame rate or `is_sim`, the TA's resampling of real test files does not change how it works.
- **No SelectKBest:** it scores features on real + sim pooled, so it drops features whose direction flips between the datasets.
- **`min_samples_leaf=5`:** every leaf holds at least 5 episodes, so the trees cannot memorise single episodes.
- **No augmentation:** P2's `make_train_set` gave no reliable gain.
- Missing features are filled with the training median, so a broken file still gets a prediction.

## Results

Balanced accuracy (average of fail recall and success recall; guessing = 0.5).

| | All | Real | Sim |
|---|---|---|---|
| Accuracy baseline (always the bigger class) | 0.516 | 0.562 | 0.605 |
| Team folds: accuracy | 0.670 | 0.625 | 0.721 |
| Team folds: balanced accuracy | 0.671 | 0.603 | 0.688 |
| 50 repeated splits: balanced accuracy | 0.669 | 0.625 | 0.647 |
| Nested CV (honest lower estimate) | 0.637 | 0.585 | 0.629 |

ROC AUC 0.699 on the team folds. Before the resampling (Dec 9) the team-fold balanced accuracy was 0.681; the change is within the normal split-to-split variation.

**Candidates compared** (50 repeated splits, balanced accuracy all / real / sim):

| Model | All | Real | Sim |
|---|---|---|---|
| **RF, all 17, leaf 5 (final)** | **0.669** | **0.625** | **0.647** |
| RF, all 17, depth 2 | 0.652 | 0.642 | 0.567 |
| Old setup: SelectKBest k=10, depth 2 | 0.638 | 0.622 | 0.551 |
| kNN (k=7) | 0.626 | 0.625 | 0.577 |
| LogReg, 5 agreeing features only | 0.617 | 0.527 | 0.649 |
| Logistic regression, all 17 | 0.589 | 0.621 | 0.503 |
| RF, 5 agreeing features only | 0.577 | 0.528 | 0.586 |

Using only the 5 features that agree in both datasets (P1's suggestion) makes the real robot unpredictable (about 0.5), so it cannot be the single model.

## Where it goes wrong

30 mistakes out of 91 (`outputs/classification_errors.csv`):

- **Real (18):** 12 missed fails, of which 9 wobble then tip and 4 land on the rim (25, 35, 44, 45). 5 of the 6 successes called fail wobble then stand. Whether a wobbling bottle stands is decided after release.
- **Sim (12):** mostly successes called fail (8). Green object 9 of 25 wrong, red cube 3 of 18.
- In each dataset the model leans towards that dataset's bigger class: it misses real fails and sim successes.
- Only 3 mistakes are on P1's 7 borderline sim labels. In sim 48 (labelled success, clear tilt in the video) the model says fail.

## What each role should know

| Role | What to take from this |
|---|---|
| **P5: score and pipeline** | `predict.py` needs no change. `p_success.csv` is new, so rerun `scripts/06_score_check.py`. `higher_means` in `top_features.csv` is over real + sim pooled; for the direction in each dataset use `outputs/effect_sizes.csv`. The `confidence` column helps only a little (high 69.5% vs low 62.5% correct). |
| **P1** | Most real mistakes are wobble cases and rim landings, as in your notes. A feature about the bottle after release would help, if the joint data allows it. |
| **Presentation** | One model for both datasets; the opposite-direction chart (notebook Step 3); results per dataset; errors are decided after release. |

## Limitations

- 91 episodes is small: scores move by about ±0.02 between repeated splits, and the nested estimate is a few points lower.
- Train early / test late: the model does not transfer between the two sim objects, and in this check the old, simpler setup held up a little better (0.62 vs 0.59).
- Joint sensors cannot see the object; in sim the failure happens in the air.

## Open issues

- [x] Test `predict.py` on raw sim CSVs (needs the `26_2_machinelearning_2nd_data` folder)
- [x] Retrain after P1's resampling (#27)
- [ ] Dry run on a fresh install
- [ ] Use these results in the P3 report section