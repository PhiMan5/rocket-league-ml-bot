"""The in-game bot: runs the trained network inside Rocket League via RLBot v5.

Started automatically by RLBot (see bot.toml / play.py). It
  * loads the newest checkpoint from data/checkpoints and reloads it whenever
    training saves a newer one, so you can watch it improve while training runs,
  * draws a small HUD of the network in-game (needs enable_rendering = true),
  * streams its live activations to the dashboard (python -m viz.server).
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rlbot import flat  # noqa: E402
from rlgym_rlbot import RLGymBot  # noqa: E402

from mlbot import config  # noqa: E402
from mlbot.env import action_labels, make_action_parser, make_obs_builder  # noqa: E402
from mlbot.model import PolicyNet, find_latest_checkpoint, forward_with_activations  # noqa: E402
from mlbot.snapshot import NetworkSnapshotter  # noqa: E402
from mlbot.viz_client import VizPublisher  # noqa: E402

RELOAD_EVERY_S = 20
VIZ_EVERY_S = 0.1  # 10 updates per second to the dashboard
DETERMINISTIC = os.environ.get("MLBOT_SAMPLE", "0") != "1"  # set MLBOT_SAMPLE=1 to sample like in training
HUD = os.environ.get("MLBOT_HUD", "1") != "0"


class NetHud:
    """Draws the network as rows of coloured cells in the top-left of the screen."""

    X, Y, W = 0.012, 0.25, 0.25
    CELLS = 32

    def __init__(self, renderer):
        self.r = renderer
        self.bg = flat.Color(10, 10, 10, 170)
        self.text = flat.Color(239, 239, 239, 255)
        self.dim = flat.Color(156, 156, 156, 255)
        self.bar = flat.Color(51, 140, 237, 255)
        self.bar_bg = flat.Color(50, 50, 50, 200)

    @staticmethod
    def _cell_color(t: float) -> flat.Color:
        t = float(min(max(t, 0.0), 1.0))
        off, on = (38, 38, 38), (51, 140, 237)
        if t > 0.75:
            on, off, t = (204, 227, 253), (51, 140, 237), (t - 0.75) / 0.25
        else:
            t = t / 0.75
        return flat.Color(*(int(a + (b - a) * t) for a, b in zip(off, on)), 255)

    def draw(self, acts: list[np.ndarray], probs: np.ndarray, labels: list[str], title: str):
        r = self.r
        rows = acts[:-1]  # input + hidden layers; output is shown as top actions
        row_h, gap = 0.012, 0.006
        top_h = 0.03
        height = top_h + len(rows) * (row_h + gap) + 0.012 + 3 * 0.026 + 0.01
        r.begin_rendering("mlbot-hud")
        r.draw_rect_2d(self.X, self.Y, self.W, height, self.bg)
        r.draw_string_2d(title, self.X + 0.006, self.Y + 0.006, 0.8, self.text)
        cell_w = (self.W - 0.012) / self.CELLS
        y = self.Y + top_h
        for li, a in enumerate(rows):
            v = np.abs(a.reshape(-1))
            n = self.CELLS
            buckets = np.array_split(v, n)
            vals = np.array([b.mean() if len(b) else 0 for b in buckets])
            m = max(np.percentile(vals, 98), 1e-6)
            for k, val in enumerate(vals):
                r.draw_rect_2d(self.X + 0.006 + k * cell_w, y, cell_w * 0.85, row_h, self._cell_color(val / m))
            y += row_h + gap
        y += 0.004
        for i in np.argsort(-probs)[:3]:
            p = float(probs[i])
            r.draw_string_2d(f"{labels[i]}  {p * 100:4.0f}%", self.X + 0.006, y, 0.7, self.text if p == probs.max() else self.dim)
            r.draw_rect_2d(self.X + 0.006, y + 0.017, self.W - 0.012, 0.004, self.bar_bg)
            r.draw_rect_2d(self.X + 0.006, y + 0.017, (self.W - 0.012) * p, 0.004, self.bar)
            y += 0.026
        r.end_rendering()


class MLBot(RLGymBot):
    def __init__(self):
        super().__init__(
            obs_builder=make_obs_builder(),
            action_parser=make_action_parser(),
            default_agent_id="phiman5/ml-bot",
        )
        self.policy: PolicyNet | None = None
        self.checkpoint: Path | None = None
        self.checkpoint_mtime = 0.0
        self.last_reload_check = 0.0
        self.last_viz = 0.0
        self.labels = action_labels()
        self.viz = VizPublisher(config.VIZ_URL)
        self.snap = NetworkSnapshotter("game")
        self.hud: NetHud | None = None

    # -- model loading ---------------------------------------------------
    def _load_latest(self, force: bool = False) -> None:
        latest = find_latest_checkpoint()
        if latest is None:
            if self.policy is None:
                self.logger.warning("No trained checkpoint in data/checkpoints yet: playing with a RANDOM network.")
                obs_size = self.obs_builder.get_obs_space(None)[1]
                self.policy = PolicyNet(obs_size, list(config.POLICY_LAYERS), len(self.labels)).eval()
                self.checkpoint = None
                self.viz.publish(self.snap.network_message(self.policy))
            return
        mtime = (latest / "PPO_POLICY.pt").stat().st_mtime
        if not force and latest == self.checkpoint and mtime <= self.checkpoint_mtime:
            return
        try:
            self.policy = PolicyNet.load(latest)
        except Exception as e:  # file may still be being written by training
            self.logger.warning("Could not load %s yet (%s)", latest, e)
            return
        self.checkpoint, self.checkpoint_mtime = latest, mtime
        self.logger.info("Loaded checkpoint %s (%s steps)", latest.parent.name, latest.name)
        self.viz.publish(self.snap.network_message(self.policy, self._steps()))

    def _steps(self) -> int | None:
        return int(self.checkpoint.name) if self.checkpoint and self.checkpoint.name.isdigit() else None

    def initialize(self):
        self._load_latest(force=True)
        if HUD:
            self.hud = NetHud(self.renderer)

    # -- acting -----------------------------------------------------------
    def get_action(self, obs, game_state, packet: flat.GamePacket):
        now = time.time()
        if now - self.last_reload_check > RELOAD_EVERY_S:
            self.last_reload_check = now
            self._load_latest()

        probs, acts = forward_with_activations(self.policy, obs)
        probs = probs.reshape(-1)
        if DETERMINISTIC:
            action = int(np.argmax(probs))
        else:
            p = probs.astype(np.float64)
            action = int(np.random.choice(len(p), p=p / p.sum()))

        steps = self._steps()
        title = f"ML Bot  |  {steps / 1e6:.1f}M steps" if steps else "ML Bot  |  untrained"
        if self.hud is not None:
            try:
                self.hud.draw(acts, probs, self.labels, title)
            except Exception as e:
                self.logger.warning("HUD disabled: %s", e)
                self.hud = None

        if now - self.last_viz > VIZ_EVERY_S:
            self.last_viz = now
            self.viz.publish(self.snap.activations_message(
                self.policy, obs, timestep=steps, chosen=action, extra={"game": self._game_info(packet)}))
        return np.array([action])

    def _game_info(self, packet: flat.GamePacket) -> dict:
        info = {"checkpoint": f"{self._steps() / 1e6:.1f}M" if self._steps() else "random"}
        try:
            me = packet.players[self.index]
            v = me.physics.velocity
            info.update(car_speed=float(np.sqrt(v.x ** 2 + v.y ** 2 + v.z ** 2)), boost=float(me.boost))
            scores = {t.team_index: t.score for t in packet.teams}
            info.update(score_blue=scores.get(0, 0), score_orange=scores.get(1, 0))
        except (IndexError, AttributeError):
            pass
        return info


if __name__ == "__main__":
    MLBot().run()
