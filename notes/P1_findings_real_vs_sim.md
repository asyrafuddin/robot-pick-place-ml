# P1 Findings: Real vs Sim Video Analysis

Dec 6, 2026 · @Wamossssss

## Summary

In both datasets, failure means the object does not stay steady when it is let go: the real bottle tips over, and the sim cube or green object tilts or rotates while falling. Neither failure is caused by releasing too high or landing in the wrong place.

- **Phase detection works in both datasets.** Release found by the code matches the video within 4 frames in all 48 real episodes. In sim, the object starts falling 2 to 6 frames after the code's release, because the sim fingers open slowly.
- **Sim labels mostly follow the professor's rule.** Clear tilt or rotation matches fail in 34 of 41 judged episodes (83%). The other 7 were borderline, so all labels are kept as given.
- **In sim, the failure happens in the air.** 22 of 26 fails tilted while falling, and every episode, success or fail, ended flat in the box. Final pose and position do not separate the classes.
- **Real and sim differ in almost everything else:** format, frame rate (30 vs about 9.3 fps), active hand (left vs right), object (bottle vs cube or green object) and joint offsets. Many features separate success and fail in opposite directions in the two datasets.
- **Weak grasps** appear in the green-object sim episodes: 15 notes say the object was already tilted in the hand because the grasp was not strong (11 fails, 4 successes).

## Data and method

We checked every one of the 91 episodes against its video, frame by frame, and recorded what happened to the object at release.

|  | Real (1st dataset) | Sim (2nd dataset) |
| --- | --- | --- |
| Episodes | 48 (27 success, 21 fail) | 43 (17 success, 26 fail) |
| Object | Bottle, placed upright | Red cube (episodes 3 to 24) or green object (25 to 55) |
| Active hand | Left | Right |
| Frame rate | 30 fps | 9.31 to 9.43 fps |
| Episode length | 9 to 17 s | 17 to 38 s |
| Column format | `state.*`, `l_hand_index` | `observation.state.*`, `left_index` (also used by the test data) |
| Labelling rule | Not stated; from the videos: fail = the bottle falls over | Professor: fail = the object rotates or tilts significantly after release, including while falling |

**How each episode was checked:**

1. The code (`find_phases`) finds grasp and release from the active hand's finger commands: the longest period the hand stays closed.
2. In the video, we found the grasp frame and the release frame, using `frame_sheet.py` to show labelled frames around each moment.
3. We recorded what the object did: tilt or rotation (`none`, `slight`, `clear`), when it happened, final pose, position in the box, and whether the given label agrees with the rule.

**Our sim rule, applied to every episode:** `clear` tilt or rotation (about a quarter turn or more, landing on an edge, or ending on another face) means fail. `none` or `slight` (a small tilt or slide) means success. When we could not tell, we wrote `unsure` and left the label unchanged.

Files: `outputs/p1_video_notes.csv` (real) and `outputs/p1_sim_video_notes.csv` (sim).

## Phase detection

The code finds the right grasp and release in both datasets, once missed grasps and re-grips are handled.

|  | Real (48) | Sim (43) |
| --- | --- | --- |
| Grasp: video minus code | at most 12 frames (0.40 s) | median 4, at most 8 frames (0.85 s) |
| Release: video minus code | median 2.5, at most 4 frames (0.13 s) | median 4 frames (0.43 s); 2 to 6 frames in 41 episodes |
| Why there is a gap | The fingers follow the open command a few frames later | The sim fingers open slowly, so the object falls about 0.4 s after the command |

The frames are compared in seconds because sim records about 3 times fewer frames per second.

**Episodes the first version of the code got wrong:**

| Episode | What happened | Fix |
| --- | --- | --- |
| sim 3 | Hand closed at frame 162 and missed the cube; real grasp at 200 | Use the longest closed period, not the first (done) |
| sim 11 | Missed at frame 103; real grasp at 178 | Same fix (done) |
| sim 14 | Hand opened for 4 frames at 117 and gripped again; object falls at 139 | Join closed periods less than 0.5 s apart (still to do) |
| sim 25, 51 | The object slips out of the hand: in 51 it falls 6 frames before the code's release | Not a detection error: a slip is itself a failure type |

In the green-object episodes the video grasp is later than in the red-cube ones (median 5 vs 2.5 frames). The notes suggest a weaker, slower grasp on the green object.

## What the sim videos show

Tilt or rotation during the fall is what separates success from fail in sim; where and how the object ends up does not.

| Tilt / rotation | Fail (26) | Success (17) |
| --- | --- | --- |
| clear | 19 | 1 |
| slight | 4 | 6 |
| none | 2 | 9 |
| unsure | 1 | 1 |

| When it tilted | Fail | Success |
| --- | --- | --- |
| while falling | 22 | 8 |
| on landing | 2 | 0 |
| none | 1 | 9 |
| unsure | 1 | 0 |

- **Every episode ended flat** (43 of 43), and 38 of 43 ended in the middle of the box. So the final state looks the same for success and fail: the failure is visible only during the fall.
- **Landing on an edge is a fail sign.** 7 fails were noted as hitting the box on an edge before falling flat; no success was.
- **Weak grasp (green object).** In 15 episodes the object was already tilted in the hand at release because the grasp was not strong; 11 of them failed. In episode 53 the robot did not use all fingers.
- **Touching the box first.** In 4 episodes (3 fails) the object touched the box or its wall before landing.
- **The two sim objects behave alike:** clear tilt goes with fail for both the red cube (6 of 6) and the green object (13 of 14).

## Label check

All 43 sim labels are kept as given. 41 were marked as agreeing with the rule and 2 as unsure (sim 38 and 55).

In 7 episodes the observed tilt did not fully match the rule, but we kept the given label because the cases were borderline or the view was limited:

| Episode | Label | Tilt observed | Why the label is kept |
| --- | --- | --- | --- |
| sim 11 | fail | none, lands on an edge | Landing on an edge counts as a tilt |
| sim 22 | fail | slight, lands on an edge | Landing on an edge counts as a tilt |
| sim 23 | fail | slight, on landing | Borderline: small tilt on landing |
| sim 38 | fail | slight, lands on an edge | Borderline; marked unsure |
| sim 45 | fail | slight, already tilted in a weak grasp | Borderline: object tilted before release |
| sim 53 | fail | none, did not use all fingers | Weak grasp; no clear evidence against the label |
| sim 48 | success | clear, already tilted in a weak grasp | Tilt began in the hand, not after release |

Sim 55 is also kept as fail: the camera does not show the landing clearly.

**Our rule for corrections, to state in the presentation:** we would change a label only when the video clearly contradicts it. None did, so no label was changed. This also fits the professor's note that the test data contains only clear cases.

## Real vs sim

The two datasets share one failure idea, the object not staying steady at release, but the robot's motion around release means opposite things in each.

**What we observed in the videos:**

|  | Real | Sim |
| --- | --- | --- |
| How it fails | Bottle lands tilted or unbalanced and tips over within 0.25 s | Object tilts or rotates while falling (22 of 26 fails) |
| Release too high? | Only 1 of 21 fails | Not a factor: all released at a similar height |
| Final state | Fails end on their side | All end flat in the box |
| Grasp problems | None seen | Missed grasps (2), re-grip (1), slips (2), weak grasp on the green object |

**What the features show** (effect size: success mean minus fail mean, divided by the standard deviation; from `outputs/effect_sizes.csv`):

| Feature | Real | Sim | Same direction? |
| --- | --- | --- | --- |
| `speed_post_release`: arm speed in the 1 s after release | +0.75 | -0.54 | no |
| `speed_post_ratio`: same, relative to carrying speed | +0.30 | -0.70 | no |
| `wr_r_turn_release`: wrist roll turning around release | +0.63 | -0.29 | no |
| `open_time_s`: time for the hand to open | +0.61 | -0.41 | no |
| `el_p_pre_change`: elbow change in the 1 s before release | +0.21 | +0.57 | yes |
| `speed_pre_ratio`: arm still moving when letting go | -0.20 | -0.47 | yes |
| `wr_y_pre_change`: wrist yaw change before release | -0.16 | -0.42 | yes |

- **Real:** successes move more after release, because the arm pulls away cleanly. In fails the arm stops or hesitates while the bottle tips.
- **Sim:** successes move less around release. In fails, motion at release goes with the object rotating.
- **Shared:** in both, fails let go while the arm is still moving relative to its own carrying speed. Successes place the object more deliberately. This is the most environment-independent finding.

This is why the professor warned that a model tuned to one dataset will struggle: pooling all 91 episodes partly cancels out the features that matter most.

## What each role should do

| Role | What to take from this |
| --- | --- |
| **P2: augmentation** | Set augmentation strength per dataset: one frame is 0.03 s in real but 0.11 s in sim. Keep `stretch` and `crop` small: in sim the failure happens in the 2 to 6 frames after release. Augment training folds only. |
| **P3: classification** | Train one model for both datasets. Do not use `is_sim` or the active arm as inputs: test data is "future" data and may not follow real = left, sim = right. Prefer the features that agree in both datasets. Use `is_sim` only to report scores per dataset. Expect the 7 borderline sim episodes (11, 22, 23, 38, 45, 48, 53) to be the hardest. |
| **P4: clustering** | Expect separate clusters for real and sim. Use the video notes to name them: in sim, "clean drop", "tilts while falling", "lands on edge", "weak grasp" and "slip"; in real, "stands", "wobbles and recovers" and "tips over". Check that clusters are not just the red vs green object. |
| **P5: score and pipeline** | Base the score on how steadily the object is placed: an arm still moving relative to its carrying speed at release should lower the score in both datasets. `predict.py` must read the sim column format and use `load.py`, which detects frame rate and active hand. |
| **Presentation** | One failure definition for both datasets, a frame-by-frame check of all 91 videos, and the opposite-direction table above as the reason a single pooled model is risky. |

## Open issues and next steps

- [x] Judge all 43 sim episodes; all labels kept as given
- [x] Correct sim 14's code release in the sheet: 117 to 134
- [ ] Change `find_phases` to join closed periods less than 0.5 s apart (fixes the sim 14 re-grip in the code); check that no real episode changes
- [ ] Push `outputs/p1_sim_video_notes.csv` and this doc to the repo
- [ ] Tell the team: do not use `is_sim` or the active arm as model inputs; prefer the features that agree in both datasets
- [ ] Use these findings in the P1 slide and the final submission (Mon Dec 14, 11:59 AM)
