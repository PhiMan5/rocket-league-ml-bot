"""How each training episode starts.

Only training from kickoffs wastes most of the time on the same situation.
Strong RLGym bots start most episodes from random states (ball and cars
anywhere, moving), which teaches recoveries, defence, shots and aerials far
faster. Kickoffs stay in the mix so the bot still learns them.
"""

from __future__ import annotations

import random
from typing import Any, Dict, Sequence

import numpy as np
from rlgym.api import StateMutator
from rlgym.rocket_league import common_values as cv
from rlgym.rocket_league.api import GameState

X_MAX = cv.SIDE_WALL_X - 300
Y_MAX = cv.BACK_WALL_Y - 600


class WeightedMutator(StateMutator[GameState]):
    """Pick one of several mutators at random, by weight, for every episode."""

    def __init__(self, choices: Sequence[tuple[StateMutator, float]]):
        self.mutators = [m for m, _ in choices]
        w = np.array([w for _, w in choices], dtype=np.float64)
        self.weights = (w / w.sum()).tolist()

    def apply(self, state: GameState, shared_info: Dict[str, Any]) -> None:
        random.choices(self.mutators, weights=self.weights)[0].apply(state, shared_info)


def _place_car(car, pos, yaw, vel=None, boost=None):
    car.physics.position = np.asarray(pos, dtype=np.float32)
    car.physics.linear_velocity = np.asarray(vel if vel is not None else np.zeros(3), dtype=np.float32)
    car.physics.angular_velocity = np.zeros(3, dtype=np.float32)
    car.physics.euler_angles = np.array([0, yaw, 0], dtype=np.float32)
    car.boost_amount = float(random.uniform(0, 100) if boost is None else boost)


class RandomStateMutator(StateMutator[GameState]):
    """Ball and cars at random places on the field, moving in random directions."""

    def __init__(self, ball_air_chance: float = 0.3):
        self.ball_air_chance = ball_air_chance

    def apply(self, state: GameState, shared_info: Dict[str, Any]) -> None:
        z = random.uniform(200, 1400) if random.random() < self.ball_air_chance else cv.BALL_RESTING_HEIGHT
        state.ball.position = np.array([random.uniform(-X_MAX, X_MAX), random.uniform(-Y_MAX, Y_MAX), z], dtype=np.float32)
        state.ball.linear_velocity = np.array([*np.random.uniform(-1200, 1200, 2), random.uniform(-200, 600)], dtype=np.float32)
        state.ball.angular_velocity = np.zeros(3, dtype=np.float32)
        for car in state.cars.values():
            speed = random.uniform(0, 1800)
            yaw = random.uniform(-np.pi, np.pi)
            vel = np.array([np.cos(yaw) * speed, np.sin(yaw) * speed, 0.0])
            pos = [random.uniform(-X_MAX, X_MAX), random.uniform(-Y_MAX, Y_MAX), 17]
            _place_car(car, pos, yaw, vel)


class AerialMutator(StateMutator[GameState]):
    """Ball floating high and slow, cars on the ground with full boost: practice for aerials."""

    def apply(self, state: GameState, shared_info: Dict[str, Any]) -> None:
        bx, by = random.uniform(-2500, 2500), random.uniform(-3500, 3500)
        state.ball.position = np.array([bx, by, random.uniform(600, 1600)], dtype=np.float32)
        state.ball.linear_velocity = np.array([*np.random.uniform(-300, 300, 2), random.uniform(0, 300)], dtype=np.float32)
        state.ball.angular_velocity = np.zeros(3, dtype=np.float32)
        for car in state.cars.values():
            # start 1000-2500 uu away from the ball, roughly facing it
            dist, ang = random.uniform(1000, 2500), random.uniform(-np.pi, np.pi)
            x = float(np.clip(bx + np.cos(ang) * dist, -X_MAX, X_MAX))
            y = float(np.clip(by + np.sin(ang) * dist, -Y_MAX, Y_MAX))
            yaw = float(np.arctan2(by - y, bx - x) + random.uniform(-0.4, 0.4))
            _place_car(car, [x, y, 17], yaw, boost=100)
