# Humanoid Robot Pick-and-Place: Classify, Cluster, Evaluate

2026 Fall MMT3007 Machine Learning, IC-PBL project (Hanyang University ERICA × Aei Robot).

The Alice M1 humanoid robot picks up a bottle and tries to place it upright in a yellow box. Using **only the robot's joint logs (CSV)**, not the videos, we:

1. **Preprocess** each recording into a fixed set of features.
2. **Classify** each episode as success (bottle upright) or fail (bottle tips over).
3. **Cluster** the episodes into types, each with a human-readable name backed by video evidence.
4. **Score** each episode from 0 to 100 with a formula we can justify.

All four come together in one program, `predict.py`, which runs on a folder of new, unlabelled CSV files.

## Team

| Role | Member | Owns |
|---|---|---|
| P1 Data and features | 이크완 | `src/load.py`, `src/features.py`, `scripts/01_explore.py`, `scripts/02_make_features.py` |
| P2 Augmentation and robustness | 무하마드 하이칼 | `src/augment.py`, `src/phases_hmm.py`, `scripts/03_augment_check.py` |
| P3 Classification | 누르소피아빈티바하누딘  | `src/classify.py`, `scripts/04_classify.py` |
| P4 Clustering | 하킴 와피크 | `src/cluster.py`, `scripts/05_cluster.py` |
| P5 Score and pipeline (leader) | 아시라푸딘 파딜 | `predict.py`, `src/score.py`, `README.md`, `requirements.txt` |

## Quick start: run the demo program

```bash
python predict.py <folder_with_csv_files>
```

- Reads every `.csv` in the folder **and its subfolders**.
- A file that cannot be read is skipped with a warning; the other files still run.
- Writes `outputs/predictions.csv` (change it with `--out other.csv`):

| Column | Meaning |
|---|---|
| `episode` | File name without `.csv` |
| `pred_label` | 1 = success, 0 = fail |
| `p_success` | Model's probability of success (0 to 1) |
| `cluster` | Cluster number |
| `cluster_name` | Human-readable name of the cluster |
| `score` | Quality score, 0 to 100 |

Example:

```bash
python predict.py ../26_2_machinelearning_1st_data/fail
```

## Setup

Requires Python 3.10 or newer.

**1. Get the code**

```bash
git clone https://github.com/asyrafuddin/robot-pick-place-ml.git
cd robot-pick-place-ml
```

**2. Put the data next to the repo folder, not inside it.** The data belongs to Aei Robot and is not in this repo; get it from the team. Keep the folder names exactly as below. The repo folder itself can have any name.

```
<any parent folder>/
├── 26_2_machinelearning_1st_data/     real robot: success/*.csv, fail/*.csv
├── 26_2_machinelearning_2nd_data/     simulation: data/{success,fail}/*.csv, video/{success,fail}/*.mp4
├── observation.images.left_view/      real-robot videos, episode_XXXXXX.mp4
└── robot-pick-place-ml/               this repo
```

**3. Create a virtual environment and install the packages**

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**4. Check that it works**

```bash
python scripts/02_make_features.py
```

It should print `saved features.csv: 48 episodes x 36 features` and a table of the top features.

| Problem | Fix |
|---|---|
| `No CSVs found` | The data folder is inside the repo, renamed, or double-nested after unzipping. Move it next to the repo |
| `No module named pandas` | Run `source .venv/bin/activate` first |

## Data

Two datasets, collected in different environments. **Demo-day test data is a random mix of both, and we are not told which is which**, so the program must handle both.

| | 1st dataset: real robot | 2nd dataset: simulation |
|---|---|---|
| Episodes | 48 (27 success, 21 fail) | 43 (17 success, 26 fail) |
| Rows per second | 30 | about 9.3 |
| Measured-joint columns | `state.<joint>` | `observation.state.<joint>` |
| Finger columns | `l_hand_index`, `l_hand_thumb_y`, ... | `left_index`, `left_thumb`, `left_thumb_aux`, ... |
| Episode names | `episode_000001` to `000048` | `episode_000003` to `000055` (overlap with the real names) |

> **Status:** the code currently supports the **real-robot format only**. Support for the simulation format is in progress (P1).

Notes:

- `action.*` columns are **commanded** joint positions; `state.*` columns are **measured** positions.
- The **left arm** does the task. The right arm barely moves.
- In the real data, row N of a CSV is frame N of the matching video. Videos are for checking and naming clusters only, never model input.
- `episode_index`, `frame_index`, `index` and `task_index` are IDs. **Never use them as features.**
- Episodes 1–13 of the real data are mostly fails and later ones mostly successes. Some features follow this recording order rather than real quality; see `notes/P1_findings_for_team.md`.

## Training pipeline

Run from the repo folder, in this order:

| Step | Command | Output |
|---|---|---|
| 1. Explore | `python scripts/01_explore.py` | Plots in `outputs/figures/` |
| 2. Features | `python scripts/02_make_features.py` | `outputs/features.csv`, `outputs/folds.csv`, `outputs/order_check.csv` |
| 3. Augmentation check | `python scripts/03_augment_check.py` | _in progress (P2)_ |
| 4. Classification | `python scripts/04_classify.py` | `outputs/model.joblib` _(in progress, P3)_ |
| 5. Clustering | `python scripts/05_cluster.py` | `outputs/cluster_model.joblib` _(in progress, P4)_ |

`predict.py` loads the saved model files, so steps 2, 4 and 5 must have been run first.

## Project structure

```
predict.py                 demo program: folder of CSVs → outputs/predictions.csv
src/
  config.py                paths, joint lists, SEED = 42, number of folds
  load.py                  read CSVs into Episode objects (labelled and unlabelled)
  features.py              grasp/release detection and the 36 per-episode features
  augment.py               realistic extra training copies (noise, stretch, crop, scale)
  classify.py              success/fail models and cross-validation     (in progress)
  cluster.py               clustering and cluster names                 (in progress)
  score.py                 0–100 quality score                          (in progress)
scripts/                   numbered steps of the training pipeline
notes/                     findings shared with the team
outputs/                   features, folds, saved models, predictions, figures
```

## Progress

| Part | Status |
|---|---|
| Features (P1) | ✅ Done for real data · ⬜ simulation format |
| Augmentation (P2) | ✅ 4 methods · ⬜ training-set helper, experiments |
| Classification (P3) | ⬜ |
| Clustering (P4) | ⬜ |
| `predict.py` (P5) | ✅ Reads folders, computes features · ⬜ model, cluster, score |
| Score (P5) | ⬜ waiting for P3's top features |

## How we work

- Each member works on **their own branch** (for example `p3-classification`) and only edits the files they own.
- Commit after each stage and push. Commits are our record of who did what.
- Merge into `main` through a **pull request**, reviewed and merged by the leader.
- Everyone uses `outputs/folds.csv` for cross-validation and `SEED = 42`.
- Augment **only training folds**. A copy of an episode always stays in the same fold as its original.

## Key dates

| Date | What |
|---|---|
| Sat Dec 5 | P3 and P4 hand over their model files |
| Wed Dec 9 | All parts plugged into `predict.py` |
| Thu Dec 10 | Dry run on a fresh install |
| **Sun Dec 13, 23:59** | **Code freeze**: final code uploaded to the PBL platform |
| Mon Dec 14, 14:30 | Live demo |
| Wed Dec 16, 23:59 | Repository and final report |
| Thu Dec 17 | Individual reflective journals |
