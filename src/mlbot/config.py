"""Settings shared by training, the in-game bot and the visualizer.

Training and the in-game bot MUST agree on the observation builder, the action
parser and ACTION_REPEAT, otherwise a trained network gets inputs it never saw.
Everything that has to match lives here.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = ROOT / "data" / "checkpoints"
LIVE_POLICY_FILE = ROOT / "data" / "live_policy.pt"  # newest weights, rewritten every iteration

# --- Environment -----------------------------------------------------------
TEAM_SIZE = 1  # 1v1 self-play during training
ACTION_REPEAT = 8  # the policy picks a new action every 8 physics ticks (15 per second)
# Rewards, timeouts, learning rate etc. per training stage live in stages.py

# --- Network ---------------------------------------------------------------
# Bigger networks reach a higher skill ceiling but each step costs more compute.
# The strongest community bots use 1024-2048 wide layers on a GPU. Pick with
# `python train.py --net small|medium|large` when starting a fresh run; a resumed
# run always keeps the size of its checkpoint.
NETWORK_PRESETS = {
    "small": (256, 256, 256),          # ~0.2M weights, fine on CPU only
    "medium": (512, 512, 512, 512),    # ~1M weights, default without a GPU
    "large": (1024, 1024, 1024, 1024), # ~3.5M weights, default with an NVIDIA GPU
}
POLICY_LAYERS = NETWORK_PRESETS["small"]  # size the bot assumes when no checkpoint exists yet

# --- Visualizer ------------------------------------------------------------
VIZ_HOST = "127.0.0.1"
VIZ_PORT = 8765
VIZ_URL = f"http://{VIZ_HOST}:{VIZ_PORT}"

# Names of the 8 controller outputs, in the column order of RLGym's lookup table.
CONTROLS = ("throttle", "steer", "pitch", "yaw", "roll", "jump", "boost", "handbrake")
