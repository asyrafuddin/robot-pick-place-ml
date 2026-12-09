# P5: Quality score (Task 4)

## Formula

The same formula is used in every environment:

```
score = 100 × ( 0.5 × p_success  +  0.5 × motion_quality )

motion_quality = Σ weight × q(feature)        3 features, chosen per environment

q(x) = clip( (x − p5) / (p95 − p5), 0, 1 )    flipped to 1 − q when a LOW value is good
                                              missing value → 0.5 (neutral)
```

`p5` and `p95` are the 5th and 95th percentiles of the feature over the training episodes **of the same environment**, saved in `outputs/score_params.json`, so new episodes are scaled exactly like the training data. The environment (real or sim) is detected from the frame rate (`ep.source`, `src/load.py`).

## Why different motion features for real and sim

The real robot places a **bottle**; the simulation places a **cube**, in two different scenes (`notes/P4_clusters.md`). Most of our features mean **opposite things** in the two environments:

| Feature | Real: high value means | Sim: high value means |
|---|---|---|
| `speed_post_release` (arm pull-away speed) | success (AUC 0.68) | fail (AUC 0.30) |
| `open_time_s` (how slowly the hand opens) | success (0.66) | fail (0.38) |
| `wr_r_turn_release` (wrist roll at release) | success (0.72) | fail (0.36) |

One shared set of features would cancel itself out. We tested both designs, with the scaling learned on training folds only:

| Design | AUC real | AUC sim |
|---|---|---|
| Same 3 features in both (the only 3 that point the same way) | 0.66 | 0.65 |
| **3 features per environment (chosen)** | **0.70** | **0.75** |

So the **structure** of the score is shared (50/50 split, percentile scaling, 0 to 100), and only the motion features differ. This matches P4, who also clusters each environment separately.

## Parts and weights

| Part | Weight | What it measures | Why this weight |
|---|---|---|---|
| `p_success` | 0.5 | P3's classifier: probability the object stays upright | Our best single predictor, but far from perfect, so it should not decide the score alone |
| `motion_quality` | 0.5 | How the arm moved around the release | Keeps the score explainable: it shows *which* movement lowered it, and separates a clean success from a lucky one |

### Real robot (bottle)

| Feature | Weight | Good when | Meaning | Why |
|---|---|---|---|---|
| `sh_r_pre_change` | 0.4 | high | How much the shoulder rolls in the last second before release | Cleanest real feature: largest link to success after removing recording order (0.23) |
| `open_time_s` | 0.3 | high | How long the hand takes to open after release starts | Successes open more gently; link after removing order 0.20 |
| `speed_post_release` | 0.3 | high | How fast the arm pulls away in the 1 s after release | Strongest raw separation (AUC 0.68), but partly linked to recording order (0.19), so not the top weight |

### Simulation (cube)

| Feature | Weight | Good when | Meaning | Why |
|---|---|---|---|---|
| `speed_post_ratio` | 0.4 | low | Arm speed after release ÷ carrying speed | A fast pull-away knocks the cube over; matches P4's cluster 4 ("fast pull-away: mostly fails"). Strongest sim feature (AUC 0.26, i.e. strong in the fail direction) |
| `speed_pre_ratio` | 0.3 | low | Arm speed just before release ÷ carrying speed | Still moving when letting go makes the cube tilt while falling |
| `el_p_pre_change` | 0.3 | high | Elbow pitch change in the last second before release (positive = elbow straightens, lowering the cube) | Lowering the cube more before letting go means a shorter fall and less tilt (AUC 0.66) |

## Design choices

- **Only features that mean the same thing inside one environment and survive the order check.** Recording order (and, in sim, the scene) is linked to success, so every feature was checked after removing order.
- **No raw height or angle features.** P1's new feature set uses only changes, speeds and timings, which mean the same thing for both arms and both objects.
- **Percentiles, not min/max**, so one unusual episode does not squeeze the others into a small range.
- **Robust on demo day.** Values outside the training range are clipped to 0 or 1; a missing value or column counts as neutral (0.5); an unknown environment gets a neutral motion part.

## Check (Stage 4)

`python scripts/06_score_check.py`. The score's scaling is learned on training folds only, and `p_success` is P3's cross-validated value.

Final results, with P3's model retrained on all 91 episodes (PR #25):

| | Real (48) | Sim (43) |
|---|---|---|
| Mean score: success | **54.3** | **57.1** |
| Mean score: fail | **42.7** | **44.3** |
| Gap (success − fail) | 11.6 points | 12.8 points |
| AUC: final score | **0.700** | **0.747** |
| AUC: `p_success` only (model) | 0.694 | 0.702 |
| AUC: motion part only | 0.704 | 0.747 |
| Top 3 | 42, 38, 26: all success | 4, 6 success; 22 fail |
| Bottom 3 | 4, 5, 6: all fail | 35, 40, 53: all fail |

(AUC = the chance that a random success scores higher than a random fail; 0.5 = guessing.)

**What this shows**

- **The score separates success from fail in both environments**: successes score about 12 points higher on average, and the bottom 3 are all fails in both.
- **Both parts carry signal on their own** (AUC about 0.70 each), so neither part is dead weight.
- **Mixing them does not raise the ranking above the motion part alone** (real 0.700 vs 0.704, sim 0.747 vs 0.747). We still keep the 50/50 mix: the motion part uses only 3 features chosen on all labelled episodes, so its AUC is somewhat optimistic, while `p_success` is cross-validated and uses all 17 features. Mixing them makes the score less dependent on 3 hand-picked features on new data.
- **Before P3's retrain** (motion part only, `p_success` = 0.5) the gap was only 6 to 8 points (real 49.0 vs 42.8, sim 58.2 vs 50.1). The model's part makes the scores spread out more.

**Episodes to watch:** sim 22 (a fail in the top 3) and sim 53 (the lowest sim score, labelled fail) are both on P1's list of 7 sim labels to re-check (`notes/P1_findings_real_vs_sim.md`). If their labels change, rerun `python scripts/06_score_check.py`.

Figure: `outputs/figures/score_by_label.png`. Full table: `outputs/score_check.csv`.
