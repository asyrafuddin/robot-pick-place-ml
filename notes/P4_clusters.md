# P4: Clusters (Task 3)

**In one line:** 6 behaviour types, 4 for the real robot and 2 for simulation, each named from the joint data and checked against the video notes.

> **Status:** the 4 real clusters (0–3) are checked against P1's and P4's notes on all 48 real episodes. The 2 sim clusters (4–5) are checked against P1's sim notes on all 43 sim episodes (`outputs/p1_sim_video_notes.csv`) and P4's scene check from the last frames (`outputs/p4_sim_scene.csv`).

## What P4 hands over

| File | What it is |
|---|---|
| `outputs/cluster_model.joblib` | One KMeans model per environment, plus the cluster names |
| `outputs/clusters.csv` | Cluster of each of the 91 training episodes |
| `outputs/p4_episode_notes.csv` | P4's own video notes on the 48 real episodes (pre-grip nudges, lowering, tilt, tray, jitter) |
| `src/cluster.py` | `load_clusterer()` and `assign()` for `predict.py` |
| `scripts/05_cluster.py` | Refits, prints the evidence below, saves the files |

## The clusters

| Id | Name | Episodes | Success | What sets it apart (joint data) | What the videos show |
|---|---|---|---|---|---|
| 0 | Slows down and lifts wrist before release: wobbles but stands | 18 real | 78% | Wrist pitches up and the arm slows down just before letting go; hand opens more slowly | 10 of 18 wobble then stand. No tilt-in-hand notes |
| 1 | Short hold, arm dips into release: mixed results | 13 real | 54% | Short hold; shoulder and wrist pitch down before release; shoulder swings sideways | Both "high release" episodes are here (incl. ep. 18, the only height fail). 7 of 13 lowered "a lot". 4 of P4's "bottle tilted in the hand" notes |
| 2 | Wrist twists at release: bumps the tray | 3 real (22, 37, 45) | 67% | Very large wrist yaw/roll before and at release (z-score > +2) | 2 of 3 nudged the tray; the fail hit the rim |
| 3 | Long hold, slow pull-away: bottle often tips | 14 real | 29% | Holds the bottle longer; arm moves slowly after release; little wrist turning at release | 10 of 14 tip (6 wobble then tip, 4 tip at once). 3 of P4's "bottle tilted in the hand" notes |
| 4 | Sim: wide arm swing, fast pull-away: cube tilts while falling, mostly fails | 17 sim | 18% | Bigger shoulder and wrist-yaw motion before release; arm pulls away fast after it | 16 of 17 are green-cube scene. 16 of 17 tilt while falling (13 clearly); 12 of 17 noted "tilted since the grasp is not strong". All land flat |
| 5 | Sim: compact arm motion, gentle pull-away: about half succeed | 26 sim | 54% | Smaller, slower motion around release | 17 red-cube scene + 9 green-cube scene. 14 of 26 tilt (7 clearly), 10 drop clean; 3 "grasp not strong" notes. All land flat |

### The two sim scenes

The last frame of every sim video shows that the 2nd dataset has **two scenes**:

| Scene | Episodes | Success |
|---|---|---|
| Red cube into the box (green cube on the table) | 3–24 (18 episodes) | 50% |
| Green cube into the box (red ball on the table) | 25–55 (25 episodes) | 32% |

This is the "green box" in P1's notes for episodes 25 and 26, and it explains why the sim clusters follow episode number. The clusters are **not just the scene**, though. Within the green-cube scene, the compact motion of cluster 5 succeeds 5 of 9 times (56%), while the wide swing of cluster 4 succeeds 3 of 16 times (19%). The full video notes show the same split: in the green-cube scene, 15 of 16 cluster-4 episodes tilt while falling (12 with a "grasp not strong" note), against 4 of 9 in cluster 5. Tilt goes with failing: 7 of 30 tilted episodes succeed (23%), against 10 of 13 clean drops (77%). So the names describe the motion and what the videos show, and the scene is listed as context.

> **Refit after P1's resampling (PR #27).** Real episodes are now resampled to 9.37 rows/s, so the features changed and the model was refit. The real clusters got new ids (old 0→3, 1→0, 2→1, 3→2) and 3 episodes moved: 10 and 39 from long hold to short hold, 46 from long hold to lifts-wrist. Names unchanged; sim clusters identical.

## Design choices

- **One model per environment** (the professor also asks us to analyse how real and sim differ and handle it). Clustering all 91 episodes together just separated real from sim: at k=4, one cluster held all 43 sim episodes and no real ones. Real and sim are scaled separately, and `predict.py` already knows each file's environment from its column format (`ep.source`).
- **k = 4 for real, k = 2 for sim.** The silhouette score measures how well the clusters separate (1 = clearly separate, 0 = overlapping):

| k | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|
| real | 0.41 | 0.17 | 0.15 | 0.16 | 0.16 |
| sim | 0.20 | 0.20 | 0.18 | 0.19 | 0.17 |

  - For real, k=2 only splits off the 3 wrist-twist episodes, which does not help explain anything. k=4 keeps those 3 and splits the other 45 into 3 groups with clearly different success rates (29%, 54%, 78%).
  - For sim, k=3 or more adds clusters that hold a single episode (sim 14), so k=2. Clustering each scene separately found no behaviour groups inside a scene, only a 2-episode wrist-twist outlier (silhouette 0.13 at k=3).
- **All 17 features.** Dropping the order-linked features did not remove the order effect in sim (see below), and it removed the only structure there.

## Stability check

`python scripts/08_cluster_stability.py` makes 5 realistic copies of each episode with each of P2's augmentation methods, recomputes the features, and assigns the copies with the saved model (no refitting). Share of copies that keep their original cluster:

| | crop | noise | scale | stretch |
|---|---|---|---|---|
| real | 100% | 100% | 100% | 94% |
| sim | 100% | 100% | 100% | 95% |

- Every cluster keeps at least 98% of its copies, and no episode changes cluster in more than half of its copies.
- **Stretch** (recordings made 10% slower or faster) is the only method that moves any episodes, mostly in clusters 1 and 3. That fits, because those clusters differ partly in how long the bottle is held.
- **What this shows:** a slightly different recording of the same motion lands in the same cluster.
- **What it does not show:** that refitting on a different set of episodes would find the same groups. Noise and scaling are deliberately small (P2's settings), so passing them is expected.

Full table: `outputs/cluster_stability.csv`.

## Caveats

- **The clusters overlap.** A silhouette score of about 0.16 means the behaviours blend into each other; they are not cleanly separate groups. The names describe each cluster's average episode, not every member.
- **The sim clusters partly reflect the scene.** Cluster 4 is 16 of 17 green-cube episodes, which is why it correlates with episode number (+0.56). The green-cube scene seems to need a wider arm motion. If the demo's sim files come from a third scene, these two clusters may not describe them well.
- **Real cluster 3 leans early** (correlation with episode number −0.52): it holds episodes 1–8, which are mostly fails. Its joint-data profile and the tilt-in-hand notes support the name, but recording order is part of it too.
- **Cluster 2 has only 3 episodes.** It is the clearest group in the data, but a sample of 3 is too small for its success rate to mean much.
- **Two sim notes are unsure.** P1 could not confirm the label of episode 38 (lands on its edge) or 55 (camera does not show the landing). Both are in cluster 5 and stay labelled fail.

## How `predict.py` uses it

```python
from src.cluster import load_clusterer, assign
clu = load_clusterer()
clu_out = assign(clu, features, [ep.source for ep in episodes])   # episode, cluster, cluster_name
```

Missing values or missing feature columns are filled with the training median, so a strange file still gets a cluster.
