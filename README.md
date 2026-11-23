# Humanoid Robot Pick-and-Place: Classify, Cluster, Evaluate

2026 Fall MMT3007 Machine Learning, IC-PBL project (Hanyang University ERICA × Aei Robot).

We analyse 48 pick-and-place episodes from the Alice M1 humanoid robot (27 success, 21 fail) using only the joint logs, and:

1. **Preprocess** the joint time series and engineer features.
2. **Classify** each episode as success or fail.
3. **Cluster** the episodes into interpretable groups, each with a human-readable name.
4. **Score** each episode from 0 to 100 with a formula we can justify.

## Setup

```bash
cd machine_learning
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The data folders must sit next to this project folder:

```
기계학습/
├── 26_2_machinelearning_1st_data/   success/*.csv, fail/*.csv
├── observation.images.left_view/    episode_XXXXXX.mp4 (for checking only, not model input)
└── machine_learning/                this project
```

## Run

```bash
python scripts/01_explore.py        # plots in outputs/figures/
python scripts/02_make_features.py  # outputs/features.csv and outputs/folds.csv
```

## Data notes

- One CSV row is one video frame (30 fps). Row N of the CSV is frame N of the matching video.
- `action.*` columns are the **commanded** joint positions. `state.*` columns are the **measured** ones.
- The **left arm** does the task. The right arm barely moves, and its fingers never move.
- `episode_index`, `index` and `task_index` are IDs. Never use them as features.

## Structure

| File | Owner | Purpose |
|---|---|---|
| `src/config.py` | all | Paths, joint lists, seed, number of folds |
| `src/load.py` | P1 | Load episodes (labelled training data and unlabelled test data) |
| `src/features.py` | P1, P2 | Phase detection (grasp/release) and per-episode features |
| `src/augment.py` | P2 | Data augmentation (training folds only) |
| `src/classify.py` | P3 | Success/fail classifiers with cross-validation |
| `src/cluster.py` | P4 | Clustering and cluster naming |
| `src/score.py` | P5 | 0–100 quality score formula |
| `predict.py` | P5 | Demo day: folder of CSVs → prediction, cluster and score per episode |

## Team rules

- Everyone uses `outputs/folds.csv` for cross-validation and `SEED = 42`.
- Augment **only** the training folds. Augmented copies of an episode stay in the same fold as the original.
