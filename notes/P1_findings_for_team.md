# P1 findings: what the data and videos tell the team

From P1 (Data and features). Read this before you train a model, cluster, augment or design the score.

**In one line:** the brief assumed fails come from the hand opening too high. Watching all 48 videos shows that explains only 1 of 21 fails. Most fails come from **how the bottle lands**: tilted, or unbalanced, then it tips within 0.25 s of release.

---

## 1. What P1 hands over

| File | What it is |
| --- | --- |
| `outputs/features.csv` | 48 rows (one per episode): `episode`, `label` (1 = success, 0 = fail), then 36 features |
| `outputs/folds.csv` | 5 stratified folds, `SEED = 42`. Everyone uses these |
| `outputs/order_check.csv` | Each feature's correlation with episode number and with the label |
| `outputs/p1_video_notes.csv` | Video notes for all 48 episodes |
| `extract_features(ep)` in `src/features.py` | Works on unlabelled episodes (checked: identical results) |

**Data size:** 27 success, 21 fail. Folds hold 9 or 10 episodes each, with 5 or 6 successes.

---

## 2. Phase detection is reliable

Grasp and release found by `find_phases()` were checked against all 48 videos, frame by frame.

| | Largest difference | Median difference |
| --- | --- | --- |
| Grasp | 12 frames (0.40 s) | — |
| Release | 4 frames (0.13 s) | 2.5 frames |

The video release is about 2–3 frames after the code's release. That is expected: the code detects the **command** to open (`action`), and the real fingers follow a few frames later.

**So:** you can trust features measured around grasp and release.

---

## 3. What the videos show

| | Fails (21) | Successes (27) |
| --- | --- | --- |
| After release | 8 tip at once, 13 wobble then tip | 6 stand, 20 wobble then stand, 1 unsure |
| Release height | 17 low, 3 touching, **1 high** | 18 low, 8 touching, 1 high |
| Landing spot | 16 left wall, 5 rim | 22 left wall, 4 rim, 1 middle |

Fail reasons noted: mostly **tilted** when landing, then wobble, rim, and 1 too high (episode 18).

**Key points:**

- **Height and landing spot barely differ** between success and fail. They will not separate the classes.
- **Almost every bottle wobbles**, success or fail. The difference is whether it recovers.
- **Every fail tips 1–7 frames after release** (under 0.25 s). The failure happens right at the landing.
- The box's walls matter: several successes were saved by leaning on the back or left wall, and some fails hit the rim.

---

## 4. Feature warnings

### Features that may only reflect recording order

Episodes 1–13 are mostly fails, later ones mostly successes. The label itself correlates 0.41 with episode number. These 8 features correlate **more** with episode number than with the label:

`l_wr_r_range`, `l_sh_y_range`, `duration_s`, `after_release_s`, `t_release_s`, `arm_path_length`, `t_grasp_s`, `l_wr_y_range`

They may look useful on our 48 episodes but mean nothing on new data. Full numbers: `outputs/order_check.csv`.

### Duplicate

`duration_s` and `t_release_s`: r = 0.97. Keep one (suggest `duration_s`).

### Never use as features

`episode_index`, `frame_index`, `index`, `task_index`: they are IDs, and would leak recording order.

### Current best features (effect size)

| Feature | Effect size |
| --- | --- |
| `speed_post_release` | 0.753 |
| `l_sh_r_range` | 0.725 (but order-linked) |
| `track_err_arm_mean` | 0.649 |
| `after_release_s` | -0.638 (order-linked) |
| `l_el_p_at_release` | 0.635 |

No single feature is strong (0.8 would be "large"). Models that combine features should do better.

---

## 5. Notes for each role

### P2: augmentation

- **Noise and scaling are safest.** Small noise or a 0.95–1.05 scale keeps the landing realistic.
- **Be careful with `stretch`.** The failure happens in 1–7 frames after release. Stretching an episode stretches that moment too, and the speed features (`speed_post_release`, `speed_pre_release`) change with it. Keep stretch small (90–110%) and check that copies keep the label's meaning.
- **Be careful with `crop`.** Cropping the end can cut the second after release, where the most useful feature is measured. Crop the start more than the end, or check that release + 30 frames is still inside the episode.
- **Re-run `find_phases` on every copy**, never reuse the original's frames.
- **Augment training folds only.** A copy of a test episode in training is leakage.
- In the order check (train on 1–24, test on 25–48), a big drop would mean the model learned "early vs late", which our order-linked features make likely.

### P3: classification

- **Run with and without the 8 order-linked features** (section 4). Report both. If the score drops a lot without them, the model was partly learning recording order.
- **Drop `t_release_s`** or `duration_s` (duplicates).
- **Use the shared folds** and keep `StandardScaler` inside the Pipeline.
- **Report balanced accuracy and F1**, not just accuracy: 27 vs 21 is mildly unbalanced, and always predicting "success" already scores 56%.
- **Expect moderate scores.** With 48 episodes and no very strong feature, a simple model (logistic regression, shallow tree) is likely as good as a complex one, and easier to explain.
- **For misclassified episodes**, check `p1_video_notes.csv`: rows marked `wobbles_tips` or `rim` are the borderline cases and the hardest to predict.
- **For `top_features.txt`**, prefer features that make physical sense and are not order-linked.

### P4: clustering

- **Use `p1_video_notes.csv` to name clusters.** It already describes every episode, so you may not need to rewatch all videos.
- **Likely natural groups** from the notes: lands clean and stands; wobbles and recovers (often helped by a wall); tilted and tips at once; unbalanced, wobbles and tips; hits the rim.
- **Landing spot will probably not form clusters**: 38 of 48 ended near the left wall.
- **Watch for order clusters.** If a cluster is mostly episodes 1–13, it may reflect recording order, not a behaviour type.
- **Do not create `outputs/video_notes.csv` from scratch**: `p1_video_notes.csv` already has the content. Copy from it if you need that exact file.

### P5: score and pipeline

- **Penalise how the bottle lands, not release height.** Height explains only 1 fail.
- **`speed_post_release` is the strongest single feature**: in our data, successes move more after release (the arm pulls away cleanly).
- **Do not base the score on order-linked features** (section 4), especially `duration_s`: early recordings are slower and mostly fail, so a "faster is better" score would partly reward recording order.
- **Demo files:** `extract_features` works on unlabelled data and clips its windows, so short files will not crash it. A file shorter than about 2 seconds after release will still give features, but less reliable ones.

---

## 6. Possible next feature (before the Dec 3 freeze)

The videos point to the bottle's **tilt at landing**. Tilt is controlled mostly by the wrist, but the current single-moment wrist features are weak (`l_wr_p_at_release` 0.02, `l_wr_r_at_release` -0.23). Better candidates: wrist motion in the short window around release, or how quickly the fingers open (an uneven, slow opening may tilt the bottle). P1 will test these if time allows; tell P1 if you need the feature list fixed earlier.
