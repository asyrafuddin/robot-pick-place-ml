"""P2 Stage 6: split every episode into task phases with a Hidden Markov Model (HMM).

Idea in simple words
--------------------
The robot does the same steps every time: reach -> grasp -> lift/carry -> release -> retreat.
Each step looks different in the 7 left-arm joint angles. An HMM learns a few hidden "states"
(one per step) from the data WITHOUT being told the labels, then tells us which state
every frame belongs to.

We use it as a second opinion on find_phases() in features.py, which only looks at the hand.

How to run (from the repo folder, Git Bash):
    python -m src.phases_hmm

Everything below uses SECONDS (ep.time), never "30 frames", so it also works on data
recorded at a different speed (the 2nd dataset is about 9.3 fps).
"""
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")                      # draw to a file, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

from .config import FIGURE_DIR, LEFT_ARM, OUTPUT_DIR, SEED
from .features import find_phases
from .load import Episode, load_all

N_STATES = 5          # the brief says 4 or 5


@dataclass
class PhaseHMM:
    """Everything we need to label a new episode: the scaler + the fitted HMM."""
    scaler: StandardScaler
    hmm: GaussianHMM


def _arm(ep: Episode) -> np.ndarray:
    """Commanded left-arm joint angles, shape (n_frames, 7)."""
    return ep.action[LEFT_ARM].to_numpy()


def fit_hmm(episodes: list[Episode], n_states: int = N_STATES, seed: int = SEED) -> PhaseHMM:
    """Fit ONE left-to-right HMM on all given episodes (no labels are used, so no leakage).

    Left-to-right = a phase can only stay or move on to the NEXT phase, never go back.
    Why: the arm starts and ends at the same "home" pose, so a free HMM cannot tell the
    start from the end and jumps around. Forcing the order fixes that, and phase k is
    then always the k-th step of the task.
    """
    # 1) put every joint on the same scale (mean 0, std 1) so no joint dominates
    scaler = StandardScaler().fit(np.vstack([_arm(e) for e in episodes]))
    scaled = [scaler.transform(_arm(e)) for e in episodes]
    X = np.vstack(scaled)
    lengths = [e.n_frames for e in episodes]          # tells hmmlearn where each episode ends

    # 2) starting guess: cut every episode into n_states equal-time chunks;
    #    chunk k of all episodes gives the starting mean / spread of state k
    chunks = [np.vstack([x[k * len(x) // n_states:(k + 1) * len(x) // n_states] for x in scaled])
              for k in range(n_states)]
    means = np.array([c.mean(axis=0) for c in chunks])
    covars = np.array([c.var(axis=0) + 1e-3 for c in chunks])   # +1e-3 avoids a zero spread

    # 3) left-to-right rules: always start in state 0; from state k only stay or go to k+1.
    #    (EM keeps zeros at zero, so these rules stay true after fitting.)
    startprob = np.zeros(n_states)
    startprob[0] = 1.0
    stay = 1 - n_states / np.mean(lengths)            # about "one move on per chunk length"
    transmat = np.zeros((n_states, n_states))
    for k in range(n_states - 1):
        transmat[k, k], transmat[k, k + 1] = stay, 1 - stay
    transmat[-1, -1] = 1.0                            # last phase = end of the task, stays

    # 4) fit (diag = each joint has its own spread; simple and stable)
    hmm = GaussianHMM(n_components=n_states, covariance_type="diag", n_iter=200,
                      init_params="", random_state=seed)   # "" = we set the start ourselves
    hmm.startprob_, hmm.transmat_, hmm.means_, hmm.covars_ = startprob, transmat, means, covars
    hmm.fit(X, lengths)
    return PhaseHMM(scaler, hmm)


def decode(model: PhaseHMM, ep: Episode) -> np.ndarray:
    """Most likely phase (0..n_states-1) for every frame of one episode."""
    return model.hmm.predict(model.scaler.transform(_arm(ep)))   # Viterbi = best path


def phase_start_times(ep: Episode, phases: np.ndarray) -> list[float]:
    """Time (s) when phase 1, 2, 3, ... first appears. Phase 0 starts at 0 s, so it is skipped."""
    t = ep.time.to_numpy()
    n_phases = int(phases.max()) + 1
    return [float(t[np.argmax(phases >= k)]) for k in range(1, n_phases)]


def compare_with_find_phases(ep: Episode, phases: np.ndarray) -> dict:
    """How far (in seconds) are the HMM phase changes from find_phases' grasp and release?

    Positive = the HMM changes phase AFTER the hand event. We compare
        start of phase 2     with the grasp   (the arm starts to lift the bottle)
        start of last phase  with the release (the arm starts to move away)
    """
    t = ep.time.to_numpy()
    grasp, release = find_phases(ep)
    starts = phase_start_times(ep, phases)          # [phase1, phase2, phase3, phase4] start times
    row = {"episode": ep.name, "label": ep.label,
           "grasp_s": float(t[grasp]), "release_s": float(t[release])}
    for k, st in enumerate(starts, start=1):
        row[f"phase{k}_start_s"] = st
    row["phase2_minus_grasp_s"] = starts[1] - t[grasp]
    row["last_phase_minus_release_s"] = starts[-1] - t[release]
    return row


def plot_phases(model: PhaseHMM, episodes: list[Episode], path) -> None:
    """One row per episode: HMM phase over time + find_phases' grasp (green) and release (red)."""
    fig, axes = plt.subplots(len(episodes), 1, figsize=(10, 2.6 * len(episodes)), sharex=False)
    axes = np.atleast_1d(axes)
    n_states = model.hmm.n_components
    for ax, ep in zip(axes, episodes):
        t = ep.time.to_numpy()
        ph = decode(model, ep)
        grasp, release = find_phases(ep)
        ax.step(t, ph, where="post", color="tab:blue", lw=2)
        ax.axvline(t[grasp], color="green", ls="--", label="find_phases: grasp")
        ax.axvline(t[release], color="red", ls="--", label="find_phases: release")
        ax.set_yticks(range(n_states))
        ax.set_ylabel("HMM phase")
        ax.set_title(f"{ep.name}  ({'success' if ep.label == 1 else 'fail'})", fontsize=10)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("time (s)")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    episodes = load_all()
    model = fit_hmm(episodes)

    rows = [compare_with_find_phases(e, decode(model, e)) for e in episodes]
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / "hmm_phases.csv", index=False)

    print(f"HMM with {N_STATES} states (left-to-right), fitted on {len(episodes)} episodes, SEED={SEED}")
    for col, text in [("phase2_minus_grasp_s", "start of phase 2 vs grasp  "),
                      ("last_phase_minus_release_s", "start of last phase vs release")]:
        x = df[col]
        print(f"{text}: median {x.median():+.2f}s   "
              f"middle half {x.quantile(0.25):+.2f}s to {x.quantile(0.75):+.2f}s")
    print("saved", OUTPUT_DIR / "hmm_phases.csv")

    # 3 episodes for the plot: a success, an early fail, a late fail (change if you prefer others)
    by_name = {e.name: e for e in episodes}
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plot_phases(model, [by_name["episode_000002"], by_name["episode_000001"],
                        by_name["episode_000048"]], FIGURE_DIR / "hmm_phases.png")
    print("saved", FIGURE_DIR / "hmm_phases.png")


if __name__ == "__main__":
    main()
