"""Shared paths and constants. Every team member imports from here."""
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
COURSE_DIR = PROJECT_DIR.parent

# Default data locations (sit next to this project folder).
DATA_DIR = COURSE_DIR / "26_2_machinelearning_1st_data"   # success/ and fail/ CSVs
VIDEO_DIR = COURSE_DIR / "observation.images.left_view"   # episode_XXXXXX.mp4

OUTPUT_DIR = PROJECT_DIR / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"

FPS = 30
SEED = 42          # use this everywhere so results are reproducible
N_FOLDS = 5

# The LEFT arm performs the pick-and-place; the right arm barely moves.
LEFT_ARM = ["l_sh_p", "l_sh_r", "l_sh_y", "l_el_p", "l_wr_y", "l_wr_p", "l_wr_r"]
LEFT_FINGERS = ["l_hand_index", "l_hand_middle", "l_hand_pinky", "l_hand_ring"]
LEFT_THUMB = ["l_hand_thumb_y", "l_hand_thumb_p"]
RIGHT_ARM = ["r_sh_p", "r_sh_r", "r_sh_y", "r_el_p", "r_wr_y", "r_wr_p", "r_wr_r"]

# Hand counts as "closed" when finger closure exceeds this fraction of its max.
GRASP_THRESHOLD = 0.5
