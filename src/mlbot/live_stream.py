"""Live view of training: one simulator process records whole matches and sends
them to the dashboard, which plays them back in real time on a 2D field.

Cost to training is tiny: only ONE of the worker processes ever records
(the first one to grab a local "lock" port), and it only records about as
many episodes as the dashboard can play back in real time. The simulator runs
~30x faster than real time, so that is roughly 1 in 30 of its episodes.
"""

from __future__ import annotations

import socket
import time
import uuid

import numpy as np
from rlgym.rocket_league import common_values as cv
from rlgym_ppo.util import RLGymV2GymWrapper

from . import config
from .viz_client import VizPublisher

LOCK_PORT = config.VIZ_PORT + 1  # a UDP port on localhost used only as a "who streams" lock
FPS = 120 / config.ACTION_REPEAT  # one frame per policy step = 15 per second of game time
MAX_FRAMES = int(FPS * 120)  # send long episodes in 2-minute chunks
# per car and frame: x, y, z, yaw, boost, flags (1 demoed, 2 in air, 4 touched ball), forward xyz, up xyz
CAR_STRIDE = 12

_lock_socket: socket.socket | None = None


def _claim_streamer() -> bool:
    """True for exactly one process on this machine (the one holding the port)."""
    global _lock_socket
    if _lock_socket is not None:
        return True
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.bind(("127.0.0.1", LOCK_PORT))
    except OSError:
        s.close()
        return False
    _lock_socket = s
    return True


def _pads_payload():
    return [[int(x), int(y), int(z > 71)] for x, y, z in cv.BOOST_LOCATIONS]


class StreamingWrapper(RLGymV2GymWrapper):
    """RLGymV2GymWrapper that (in one process only) records episodes for the dashboard."""

    def __init__(self, rlgym_env, stage_name: str = ""):
        super().__init__(rlgym_env)
        self.stage_name = stage_name
        self._is_streamer: bool | None = None  # decided lazily on the first step (workers only)
        self._pub: VizPublisher | None = None
        self._recording = False
        self._frames: list = []
        self._obs: list = []
        self._actions: list = []
        self._reward = 0.0
        self._cars: list = []
        self._watched_idx = 0
        self._next_record_at = 0.0
        self._last_obs = None

    # -- recording ---------------------------------------------------------
    def _start_recording(self):
        state = self.rlgym_env.state
        agents = [self.agent_map[i] for i in range(len(self.agent_map))]
        # watch the first blue agent
        self._watched_idx = next((i for i, a in enumerate(agents) if state.cars[a].is_blue), 0)
        self._cars = [{"id": str(a), "team": int(state.cars[a].team_num), "watched": i == self._watched_idx}
                      for i, a in enumerate(agents)]
        self._frames, self._obs, self._actions, self._reward = [], [], [], 0.0
        self._recording = True
        self._frames.append(self._frame(0.0))

    def _frame(self, reward: float) -> list:
        state = self.rlgym_env.state
        b = state.ball.position
        pads = state.boost_pad_timers
        mask = 0
        for i, t in enumerate(pads):
            if t <= 0:
                mask |= 1 << i
        f = [round(float(b[0])), round(float(b[1])), round(float(b[2])), mask, round(reward, 3)]
        for i in range(len(self.agent_map)):
            car = state.cars[self.agent_map[i]]
            p = car.physics.position
            fw, up = car.physics.forward, car.physics.up
            f += [round(float(p[0])), round(float(p[1])), round(float(p[2])),
                  round(float(car.physics.yaw), 3), round(float(car.boost_amount)),
                  int(bool(car.is_demoed)) | (int(not car.on_ground) << 1) | (int(car.ball_touches > 0) << 2),
                  *(round(float(v), 3) for v in (*fw, *up))]
        return f

    def _send(self, goal_team=None):
        if not self._actions:
            return
        duration = len(self._actions) / FPS
        self._pub.publish({
            "type": "episode",
            "source": "training",
            "id": uuid.uuid4().hex[:8],
            "time": time.time(),
            "fps": FPS,
            "car_stride": CAR_STRIDE,
            "stage": self.stage_name,
            "cars": self._cars,
            "pads": _pads_payload(),
            "frames": self._frames,
            "obs": self._obs,
            "actions": self._actions,
            "goal_team": goal_team,
        })
        # record the next one when this one has (almost) finished playing back
        self._next_record_at = time.time() + duration * 0.85
        self._recording = False

    # -- gym interface -----------------------------------------------------
    def reset(self):
        if self._recording:
            self._send()
        obs = super().reset()
        if self._is_streamer and time.time() >= self._next_record_at:
            self._start_recording()
            self._last_obs = obs[self._watched_idx].copy()
        return obs

    def step(self, actions):
        if self._is_streamer is None:
            self._is_streamer = _claim_streamer()
            if self._is_streamer:
                self._pub = VizPublisher(config.VIZ_URL, max_queue=2)
        recording = self._recording
        if recording:
            watched_obs = self._last_obs
            watched_action = int(np.asarray(actions[self._watched_idx]).reshape(-1)[0])
        obs, rews, done, truncated, info = super().step(actions)
        if recording:
            self._reward += float(rews[self._watched_idx])
            self._obs.append(np.round(watched_obs, 3).tolist())
            self._actions.append(watched_action)
            self._frames.append(self._frame(self._reward))
            self._last_obs = obs[self._watched_idx].copy()
            if done or len(self._actions) >= MAX_FRAMES:
                state = self.rlgym_env.state
                self._send(int(state.scoring_team) if state.goal_scored else None)
        return obs, rews, done, truncated, info
