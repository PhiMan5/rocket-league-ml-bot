"""Start a Rocket League match with the ML bot via RLBot v5.

    python play.py                  # you vs the bot
    python play.py psyonix          # bot vs a Psyonix bot
    python play.py selfplay         # bot vs itself
    python play.py --epic psyonix   # if you own the game on Epic

Needs RLBot v5 installed (https://rlbot.org/v5); it finds RLBotServer.exe in
%LOCALAPPDATA%\\RLBot5\\bin automatically. Rocket League is launched for you.
"""

import argparse
import sys
from pathlib import Path
from time import sleep

from rlbot import flat
from rlbot.config import load_match_config
from rlbot.managers import MatchManager

ROOT = Path(__file__).resolve().parent
MATCHES = {"human": "vs_human.toml", "psyonix": "vs_psyonix.toml", "selfplay": "selfplay.toml"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("match", nargs="?", default="human", choices=sorted(MATCHES))
    p.add_argument("--epic", action="store_true", help="launch Rocket League through Epic instead of Steam")
    args = p.parse_args()

    path = ROOT / "matches" / MATCHES[args.match]
    match_config = load_match_config(path)
    if args.epic:
        match_config.launcher = flat.Launcher.Epic

    with MatchManager() as man:
        print(f"Starting match: {path.name} (Ctrl+C to stop)")
        man.start_match(match_config)
        try:
            while man.packet is None or man.packet.match_info.match_phase != flat.MatchPhase.Ended:
                sleep(1.0)
        except KeyboardInterrupt:
            pass
        print("Stopping match...")
        man.stop_match()


if __name__ == "__main__":
    sys.exit(main())
