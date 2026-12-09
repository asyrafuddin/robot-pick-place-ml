"""P2 stage 7: feed predict.py strange input and check it does not crash.

Run from the repo folder:  python scripts/09_break_test.py
Reads sample files from the training data and writes only to a temporary folder.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src.config import DATA_DIR
from src.load import SIM_DATA_DIR

# one normal file from each dataset to start from
REAL = sorted((DATA_DIR / "success").glob("*.csv"))
SIM = sorted((SIM_DATA_DIR / "success").glob("*.csv"))


def run(name, make_files, tmp):
    """Make a test folder, run predict.py on it, print what happened."""
    folder = tmp / name
    folder.mkdir()
    make_files(folder)
    out = tmp / f"{name}.csv"
    done = subprocess.run([sys.executable, "predict.py", str(folder), "--out", str(out)],
                          cwd=REPO, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    rows = len(pd.read_csv(out)) if out.exists() else 0
    n_csv = len(list(folder.rglob("*.csv")))
    crashed = "Traceback" in done.stderr
    print(f"\n[{name}] files={n_csv} rows={rows} exit={done.returncode} crashed={crashed}")
    for line in (done.stdout + done.stderr).splitlines():
        if line.startswith(("WARNING", "ERROR")) or "Error:" in line:
            print("   ", line[:150])


def edit(change, source):
    """Return a function that saves a changed copy of one sample file."""
    def make(folder):
        change(pd.read_csv(source)).to_csv(folder / "episode_test.csv", index=False)
    return make


def subfolders(folder):
    for sub, source in [("a", REAL[0]), ("b/c", SIM[0])]:
        (folder / sub).mkdir(parents=True)
        shutil.copy(source, folder / sub / source.name)


def same_name(folder):
    for sub, source in [("a", SIM[0]), ("b", SIM[1])]:
        (folder / sub).mkdir()
        shutil.copy(source, folder / sub / "episode_000001.csv")


def good_plus_broken(folder):
    shutil.copy(SIM[0], folder / SIM[0].name)
    (folder / "empty.csv").write_text("")
    (folder / "junk.csv").write_text("hello,world\n1,2\n")


def main():
    cases = {
        "one_real_file": edit(lambda d: d, REAL[0]),
        "one_sim_file": edit(lambda d: d, SIM[0]),
        "very_short_20_rows": edit(lambda d: d.head(20), SIM[0]),
        "one_row": edit(lambda d: d.head(1), SIM[0]),
        "header_only": edit(lambda d: d.head(0), SIM[0]),
        "extra_column": edit(lambda d: d.assign(extra=1), SIM[0]),
        "missing_joint": edit(lambda d: d.drop(columns=["action.right_index"]), SIM[0]),
        "blank_cells": edit(lambda d: d.mask(d.index.to_series().between(40, 60)
                                             .to_numpy()[:, None] & (d.columns != "timestamp")), SIM[0]),
        "columns_reversed": edit(lambda d: d[d.columns[::-1]], SIM[0]),
        "subfolders": subfolders,
        "same_name_twice": same_name,
        "good_plus_broken": good_plus_broken,
        "empty_folder": lambda folder: None,
    }
    with tempfile.TemporaryDirectory() as tmp:
        for name, make_files in cases.items():
            run(name, make_files, Path(tmp))


if __name__ == "__main__":
    main()
