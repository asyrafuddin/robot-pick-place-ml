# P5: Quality score (Task 4)

## Formula

```
score = 100 × ( 0.5 × p_success  +  0.5 × motion_quality )

motion_quality = 0.4 × q(l_el_p_at_release)
               + 0.4 × q(l_sh_r_range)
               + 0.2 × q(speed_post_release)

q(x) = clip( (x − low) / (high − low), 0, 1 )      missing value → 0.5
```

`low` and `high` are the 5th and 95th percentiles of each feature over the 48 training episodes, saved in `outputs/score_params.json`, so new episodes are scaled exactly like the training data.

## Parts and weights

| Part | Weight | What it measures | Why this weight |
|---|---|---|---|
| `p_success` | 0.5 | P3's classifier: probability the bottle stays upright | Our best single predictor (CV AUC 0.74), but right only about 2 times in 3, so it should not decide the score alone |
| `motion_quality` | 0.5 | How the arm moved around the release | Keeps the score explainable: it shows *which* movement lowered it, and separates a clean success from a lucky one |

| Feature | Weight | Meaning | Success vs fail (median) | Why |
|---|---|---|---|---|
| `l_el_p_at_release` | 0.4 | Elbow angle when the hand opens | −0.74 vs −0.80 rad | P3's most important feature; still linked to success after removing recording order (0.33) |
| `l_sh_r_range` | 0.4 | How far the shoulder swings sideways | 0.54 vs 0.49 rad | P3's 2nd feature; also clean of recording order (0.33) |
| `speed_post_release` | 0.2 | How fast the arm pulls away after release | 0.68 vs 0.56 rad/s | P1's strongest single feature, but partly linked to recording order (0.19 after removing order), so a smaller weight |

For all three features, a **low** value means more likely to fail, so a low value lowers the score.

## Design choices

- **Only clean, physical features.** Order-linked features (for example `duration_s`) are left out, so the score does not reward the recording session instead of the motion.
- **Not release height.** Video notes show height explains only 1 of 21 fails (`notes/P1_findings_for_team.md`).
- **Percentiles, not min/max**, so one unusual episode does not squeeze the others into a small range.
- **Robust on demo day.** Values outside the training range are clipped to 0 or 1, and a missing value counts as neutral (0.5) instead of crashing.

## Check (Stage 4)

`python scripts/06_score_check.py`, on the 48 training episodes. `p_success` is P3's **cross-validated** value, so each episode's probability comes from a model that never saw it.

| | Successes (27) | Fails (21) |
|---|---|---|
| Mean score | **59.7** | **40.6** |
| Median | 57.0 | 42.3 |
| Range | 29.7 – 84.9 | 10.9 – 71.9 |

| Ranking quality (ROC AUC, 0.5 = random) | |
|---|---|
| Final score | **0.772** |
| `p_success` only | 0.740 |
| `motion_quality` only | 0.802 |

- Successes score about **19 points higher** on average.
- The **top 3** (episodes 26, 30, 22) are all successes and the **bottom 3** (5, 8, 6) are all fails; P1's video notes describe the bottom 3 as tipping (tilted release or wobble).
- The ranges overlap: some fails score above some successes. This matches the classifier's limit (about 2 in 3 correct): the joint data does not show everything about how the bottle lands.

**Why keep 50/50 even though motion alone scores higher (0.802)?** The motion features, their directions and their weights were chosen by looking at all 48 labelled episodes, so 0.802 is optimistic. `p_success` (0.740) is fully cross-validated. Mixing the two is safer on new data than trusting either alone.

Figure: `outputs/figures/score_by_label.png`. Full table: `outputs/score_check.csv`.
