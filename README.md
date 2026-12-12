# Humanoid Robot Pick-and-Place: Classify, Cluster, Evaluate

2026 Fall MMT3007 Machine Learning, IC-PBL project (Hanyang University ERICA × Aei Robot).

The Alice M1 humanoid robot picks up an object and places it in a box: a bottle that must stay upright (real robot), or a cube or green object that must not tilt or rotate when let go (simulation). Using **only the robot's joint logs (CSV)**, not the videos, we:

1. **Preprocess** each recording into a fixed set of features.
2. **Classify** each episode as success or fail.
3. **Cluster** the episodes into types, each with a human-readable name backed by video evidence.
4. **Score** each episode from 0 to 100 with a formula we can justify.

All four come together in one program, `predict.py`, which runs on a folder of new, unlabelled CSV files from **either** environment.

## Team

| Role | Member | Owns |
|---|---|---|
| P1 Data and features | 이크완 | `src/load.py`, `src/features.py`, `scripts/01_explore.py`, `scripts/02_make_features.py` |
| P2 Augmentation and robustness | 무하마드 하이칼 | `src/augment.py`, `src/phases_hmm.py`, `scripts/03_augment_check.py`, `scripts/04_augment_experiment.py`, `scripts/07_order_check.py` |
| P3 Classification | 누르소피아빈티바하누딘 | `src/classify.py`, `scripts/04_classify.py` |
| P4 Clustering | 하킴 와피크 | `src/cluster.py`, `scripts/05_cluster.py`, `scripts/08_cluster_stability.py` |
| P5 Score and pipeline (leader) | 아시라푸딘 파딜 | `predict.py`, `src/score.py`, `src/detect_env.py`, `scripts/06_score_check.py`, `README.md`, `requirements.txt` |

## Quick start: run the demo program

```bash
python predict.py <folder_with_csv_files>
python predict.py <file.zip>          # a zip of CSV files works too
```

- Reads every `.csv` in the folder or zip **and their subfolders**, in the real or the simulation column format. Mac junk files (`__MACOSX`, `._*`) are skipped.
- Real files recorded at 30 rows/s are resampled to 9.37 rows/s, the simulation rate (`src/load.py`).
- Decides for each file whether it is real or simulation **from how the robot moves** (`src/detect_env.py`), not from the frame rate, because demo-day real files are already resampled to 9.37 rows/s.
- A file that cannot be read is skipped with a warning; the other files still run.
- Stops with a clear message if a saved model file is missing, naming the command that creates it.
- Writes `outputs/predictions.csv` (change it with `--out other.csv`):

| Column | Meaning |
|---|---|
| `episode` | File name without `.csv` |
| `pred_label` | 1 = success, 0 = fail |
| `p_success` | Model's probability of success (0 to 1) |
| `cluster` | Cluster number (real 0–3, simulation 4–5) |
| `cluster_name` | Human-readable name of the cluster |
| `score` | Quality score, 0 to 100 |

Example:

```bash
python predict.py ../26_2_machinelearning_2nd_data/data
```

## Setup

Requires **Python 3.12 or newer** (needed by the pinned numpy and scipy).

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

**3. Create a virtual environment and install the exact package versions**

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The versions are pinned because the saved models (`.joblib`) may not load under a different scikit-learn version.

**4. Check that it works**

```bash
python scripts/02_make_features.py
```

It should print `saved features.csv: 91 episodes (48 real, 43 sim) x 17 features`.

| Problem | Fix |
|---|---|
| `No CSVs found` | The data folder is inside the repo, renamed, or double-nested after unzipping. Move it next to the repo |
| `No module named pandas` | Run `source .venv/bin/activate` first |
| `pip` cannot find a version | Your Python is older than 3.12. Install a newer Python and create the `.venv` again |

## Data

Two datasets, collected in different environments. **Demo-day test data is a mix of both, all in the simulation column format, and we are not told which is which**, so the program must handle both.

| | 1st dataset: real robot | 2nd dataset: simulation |
|---|---|---|
| Episodes | 48 (27 success, 21 fail) | 43 (17 success, 26 fail) |
| Object | Bottle, must stay upright | Red cube (episodes 3–24) or green object (25–55), must not tilt or rotate |
| Active hand | Left | Right |
| Rows per second | 30 (resampled to 9.37 when loaded) | about 9.37 |
| Measured-joint columns | `state.<joint>` | `observation.state.<joint>` |
| Finger columns | `l_hand_index`, `l_hand_thumb_y`, ... | `left_index`, `left_thumb`, `left_thumb_aux`, ... |
| Episode names | `episode_000001` to `000048` | `episode_000003` to `000055` (overlap with the real names) |

Notes:

- `src/load.py` reads both formats and sets each episode's environment (`ep.source`), active hand and frame rate. Inside the code an episode is called `real_episode_...` or `sim_episode_...`, because the names overlap.
- `action.*` columns are **commanded** joint positions; `state.*` columns are **measured** positions.
- Videos are for checking labels and naming clusters only, never model input.
- `episode_index`, `frame_index`, `index` and `task_index` are IDs. **Never use them as features.**
- Episodes 1–13 of the real data are mostly fails and later ones mostly successes. Some features follow this recording order rather than real quality; see `notes/P1_findings_for_team.md`.
- Many features separate success and fail in **opposite directions** in real and simulation, so the clusters and the score treat each environment separately; see `notes/P1_findings_real_vs_sim.md`.

## Training pipeline

Run from the repo folder. The steps in **bold** create the files `predict.py` needs.

| Step | Owner | Command | Output |
|---|---|---|---|
| 1. Explore | P1 | `python scripts/01_explore.py` | Plots in `outputs/figures/` |
| **2. Features** | P1 | `python scripts/02_make_features.py` | `outputs/features.csv`, `folds.csv`, `effect_sizes.csv`, `order_check.csv` |
| 3. Augmentation check | P2 | `python scripts/03_augment_check.py` | `outputs/figures/augment_methods.png` |
| 4a. Augmentation experiment | P2 | `python scripts/04_augment_experiment.py` | `outputs/augment_experiment.csv` |
| 4b. Recording-order check | P2 | `python scripts/07_order_check.py` | `outputs/order_split.csv` |
| 4c. HMM phases | P2 | `python -m src.phases_hmm` | `outputs/hmm_phases.csv` |
| **5. Classification** | P3 | `python scripts/04_classify.py` | `outputs/model.joblib`, `p_success.csv`, `top_features.csv` |
| **6. Clustering** | P4 | `python scripts/05_cluster.py` | `outputs/cluster_model.joblib`, `clusters.csv` |
| 6b. Cluster stability | P4 | `python scripts/08_cluster_stability.py` | `outputs/cluster_stability.csv` |
| **7. Score** | P5 | `python src/score.py` | `outputs/score_params.json` |
| 7b. Score check | P5 | `python scripts/06_score_check.py` | `outputs/score_check.csv`, `figures/score_by_label.png` |
| **8. Real/sim detector** | P5 | `python src/detect_env.py` | `outputs/env_model.joblib` |

The script numbers follow the order they were written in, not the order above. Use the table.

## Project structure

```
predict.py                 demo program: folder of CSVs → outputs/predictions.csv
src/
  config.py                paths, joint lists, SEED = 42, number of folds
  load.py                  read real and simulation CSVs into Episode objects
  features.py              grasp/release detection and the per-episode features
  augment.py               realistic extra training copies (noise, stretch, crop, scale)
  phases_hmm.py            task phases with a Hidden Markov Model (check on features.py)
  classify.py              success/fail model and cross-validation
  cluster.py               clustering per environment and cluster names
  score.py                 0–100 quality score per environment
  detect_env.py            real or simulation, from the movement (not the frame rate)
scripts/                   training pipeline steps (see the table above)
notes/                     findings shared with the team
outputs/                   features, folds, saved models, predictions, figures
```

## Progress

| Part | Status |
|---|---|
| Features (P1) | ✅ Real and simulation formats, 91 episodes · ✅ Video notes for both · ✅ Labels checked, kept · ✅ Real resampled to 9.37 rows/s |
| Augmentation (P2) | ✅ 4 methods, experiment, recording-order check, HMM phases |
| Classification (P3) | ✅ Retrained on 91 resampled episodes (balanced accuracy 0.671) |
| Clustering (P4) | ✅ Real k = 4, simulation k = 2, named with video evidence, stability checked, refit on resampled data |
| Score (P5) | ✅ Per-environment formula, refit on resampled data (`notes/P5_score.md`) |
| `predict.py` (P5) | ✅ All parts connected · ✅ Movement-based real/sim detector · ✅ Zip input · ✅ Demo rehearsal: 91 of 91 environments right |

## How we work

- Each member works on **their own branch** (for example `p3-classification`) and only edits the files they own.
- Commit after each stage and push. Commits are our record of who did what.
- Merge into `main` through a **pull request**, reviewed and merged by the leader.
- Everyone uses `outputs/folds.csv` for cross-validation and `SEED = 42`.
- Augment **only training folds**. A copy of an episode always stays in the same fold as its original.

## Key dates

| Date | What |
|---|---|
| Sat Dec 12 | Final test: resampled real + simulation files, zipped, through `predict.py` |
| Sun Dec 13 | Code freeze |
| **Mon Dec 14, 11:59 AM** | **Upload**: code zip (with model files, no data), GitHub link, slides, mentoring report |
| Dec 14 or 15 | Live demo: 5 min explanation, live run, Q&A |
| Wed Dec 16, 23:59 (to confirm) | Repository and final report |
| Thu Dec 17 (to confirm) | Individual reflective journals |
