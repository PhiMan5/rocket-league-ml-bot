"""Training curriculum: what the bot is rewarded for changes as it improves.

Based on the RLGym-PPO guide (ZealanL) and the GigaLearn guide (GGL), which
summarise what the strongest community bots do:

  1. touch    - learn to reach and hit the ball. Big touch reward, no scoring
                rewards yet (they are just noise to a bot that can't hit the ball).
  2. score    - push the ball toward the net and score. Touch reward is scaled
                down and by strength; ball-to-goal velocity and goals dominate.
  3. compete  - higher-level play: aggression bias, air touches, boost
                management, more aerial scenarios, longer horizon, lower LR.

train.py picks the stage from the timesteps already trained and moves on
automatically. The thresholds are rough. Override with --stage if you see the
bot already hitting the ball reliably (go to "score") or scoring often (go to
"compete").
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Stage:
    name: str
    starts_at: float  # cumulative timesteps
    rewards: dict = field(default_factory=dict)  # reward name -> weight
    lr: float = 2e-4
    ts_per_iteration: int = 50_000
    ent_coef: float = 0.01
    gamma: float = 0.99
    no_touch_timeout_s: float = 10
    episode_timeout_s: float = 300
    # episode start mix: (kickoff, random, aerial)
    start_mix: tuple = (0.3, 0.7, 0.0)
    concede: float = 1.0  # concede penalty as a fraction of the goal reward


STAGES = [
    Stage(
        name="touch",
        starts_at=0,
        rewards={"touch": 50, "speed_toward_ball": 5, "face_ball": 1, "in_air": 0.15},
        lr=2e-4,
        ts_per_iteration=50_000,
        no_touch_timeout_s=10,
        start_mix=(0.3, 0.7, 0.0),
    ),
    Stage(
        name="score",
        starts_at=75e6,
        rewards={
            "goal": 20, "ball_to_goal": 10, "touch_strength": 5, "speed_toward_ball": 2,
            "face_ball": 0.25, "in_air": 0.1, "boost": 0.3,
        },
        lr=1.5e-4,
        ts_per_iteration=100_000,
        no_touch_timeout_s=15,
        start_mix=(0.25, 0.65, 0.10),
    ),
    Stage(
        name="compete",
        starts_at=500e6,
        rewards={
            "goal": 20, "ball_to_goal": 6, "touch_strength": 2, "air_touch": 4,
            "speed_toward_ball": 0.5, "boost": 0.5, "in_air": 0.05,
        },
        lr=1e-4,
        ts_per_iteration=200_000,
        gamma=0.995,
        no_touch_timeout_s=20,
        start_mix=(0.2, 0.6, 0.2),
        concede=0.8,  # aggression bias 0.2
    ),
]
BY_NAME = {s.name: s for s in STAGES}


def stage_for(timesteps: int) -> Stage:
    current = STAGES[0]
    for s in STAGES:
        if timesteps >= s.starts_at:
            current = s
    return current


def next_stage_start(stage: Stage) -> float | None:
    later = [s.starts_at for s in STAGES if s.starts_at > stage.starts_at]
    return min(later) if later else None
