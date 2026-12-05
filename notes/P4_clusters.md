# P4: Clusters (Task 3)

**In one line:** 6 behaviour types, 4 for the real robot and 2 for simulation, each named from the joint data and checked against the video notes.

> **Status:** the 4 real clusters (0–3) are final; they are checked against P1's and P4's notes on all 48 real episodes. The 2 sim clusters (4–5) are **provisional**: they are in the model so `predict.py` works on sim files, but their names will be checked once the sim video notes are finished.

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
| 0 | Long hold, slow pull-away: bottle often tips | 17 real | 35% | Holds the bottle longer; arm moves slowly after release; little wrist turning at release | 11 of 17 tip (7 wobble then tip, 4 tip at once). All 5 "bottle tilted in the hand" notes from P4 are here |
| 1 | Slows down and lifts wrist before release: wobbles but stands | 17 real | 76% | Wrist pitches up and the arm slows down just before letting go; hand opens more slowly | 10 of 17 wobble then stand. No tilt-in-hand notes |
| 2 | Short hold, arm dips into release: mixed results | 11 real | 55% | Short hold; shoulder and wrist pitch down before release; shoulder swings sideways | Both "high release" episodes are here (incl. ep. 18, the only height fail). 6 of 11 lowered "a lot" |
| 3 | Wrist twists at release: bumps the tray | 3 real (22, 37, 45) | 67% | Very large wrist yaw/roll before and at release (z-score > +2) | 2 of 3 nudged the tray; the fail hit the rim |
| 4 | Sim: fast pull-away after release: mostly tips | 17 sim | 18% | Arm pulls away fast after release; more shoulder and wrist-yaw motion before release | Sim notes on 3 of 17: clear tilt while falling |
| 5 | Sim: gentle pull-away after release: about half succeed | 26 sim | 54% | Slower, smaller motion around release | Sim notes on 17 of 26: all land flat; 10 tilt slightly or clearly while falling |

## Design choices

- **One model per environment.** Clustering all 91 episodes together just separated real from sim: at k=4, one cluster held all 43 sim episodes and no real ones. Real and sim are scaled separately, and `predict.py` already knows each file's environment from its column format (`ep.source`).
- **k = 4 for real, k = 2 for sim.** The silhouette score measures how well the clusters separate (1 = clearly separate, 0 = overlapping):

| k | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|
| real | 0.38 | 0.15 | 0.16 | 0.17 | 0.16 |
| sim | 0.20 | 0.20 | 0.18 | 0.19 | 0.17 |

  - For real, k=2 only splits off the 3 wrist-twist episodes, which does not help explain anything. k=4 keeps those 3 and splits the other 45 into 3 groups with clearly different success rates (35%, 55%, 76%).
  - For sim, k=3 or more adds clusters that hold a single episode (sim 14), so k=2.
- **All 17 features.** Dropping the order-linked features did not remove the order effect in sim (see below), and it removed the only structure there.

## Stability check

`python scripts/08_cluster_stability.py` makes 5 realistic copies of each episode with each of P2's augmentation methods, recomputes the features, and assigns the copies with the saved model (no refitting). Share of copies that keep their original cluster:

| | crop | noise | scale | stretch |
|---|---|---|---|---|
| real | 100% | 100% | 100% | 94% |
| sim | 100% | 100% | 100% | 96% |

- Every cluster keeps at least 97% of its copies, and no episode changes cluster in more than half of its copies.
- **Stretch** (recordings made 10% slower or faster) is the only method that moves any episodes, mostly in clusters 0 and 2. That fits, because those clusters differ partly in how long the bottle is held.
- **What this shows:** a slightly different recording of the same motion lands in the same cluster.
- **What it does not show:** that refitting on a different set of episodes would find the same groups. Noise and scaling are deliberately small (P2's settings), so passing them is expected.

Full table: `outputs/cluster_stability.csv`.

## Caveats

- **The clusters overlap.** A silhouette score of about 0.16 means the behaviours blend into each other; they are not cleanly separate groups. The names describe each cluster's average episode, not every member.
- **The sim clusters follow recording order.** Cluster 4 is mostly sim episodes 25–53 and cluster 5 mostly 3–24 (correlation with episode number ±0.56). P1 found that the sim features that separate the two clusters, such as `speed_post_release`, also follow recording order. The simulation setup probably changed between sessions, so the sim names describe a real difference in motion, but it may be a difference between sessions rather than a type of behaviour.
- **Real cluster 0 leans early** (correlation with episode number −0.43): it holds most of episodes 1–10, which are mostly fails. Its joint-data profile and the tilt-in-hand notes support the name, but recording order is part of it too.
- **Cluster 3 has only 3 episodes.** It is the clearest group in the data, but a sample of 3 is too small for its success rate to mean much.
- **Sim video notes are incomplete**, so the sim names rely mainly on the joint data.

## How `predict.py` uses it

```python
from src.cluster import load_clusterer, assign
clu = load_clusterer()
clu_out = assign(clu, features, [ep.source for ep in episodes])   # episode, cluster, cluster_name
```

Missing values or missing feature columns are filled with the training median, so a strange file still gets a cluster.
