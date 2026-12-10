"""The RLGym v2 environment used for training, and the pieces the bot reuses."""

import numpy as np
from rlgym.api import RLGym
from rlgym.rocket_league import common_values
from rlgym.rocket_league.action_parsers import LookupTableAction, RepeatAction
from rlgym.rocket_league.done_conditions import (
    AnyCondition,
    GoalCondition,
    NoTouchTimeoutCondition,
    TimeoutCondition,
)
from rlgym.rocket_league.obs_builders import DefaultObs
from rlgym.rocket_league.reward_functions import CombinedReward
from rlgym.rocket_league.state_mutators import FixedTeamSizeMutator, KickoffMutator, MutatorSequence

from . import config
from .stages import BY_NAME, Stage
from .state_setters import AerialMutator, RandomStateMutator, WeightedMutator


def make_obs_builder() -> DefaultObs:
    # zero_padding=3 keeps the input size fixed (172 numbers) for 1v1, 2v2 and 3v3,
    # so a bot trained in 1v1 can still be dropped into a bigger match.
    # Layout: ball 9 | boost pads 34 | own jump/flip state 9 | 6 car slots x 20 = 172
    return DefaultObs(
        zero_padding=3,
        pos_coef=np.asarray(
            [1 / common_values.SIDE_WALL_X, 1 / common_values.BACK_NET_Y, 1 / common_values.CEILING_Z]
        ),
        ang_coef=1 / np.pi,
        lin_vel_coef=1 / common_values.CAR_MAX_SPEED,
        ang_vel_coef=1 / common_values.CAR_MAX_ANG_VEL,
        boost_coef=1 / 100.0,
    )


def make_action_parser() -> RepeatAction:
    return RepeatAction(LookupTableAction(), repeats=config.ACTION_REPEAT)


def make_reward(stage: Stage):
    from .rewards import (
        AirTouchReward, BoostReward, FaceBallReward, InAirReward, ScoringReward,
        SpeedTowardBallReward, TouchStrengthReward, VelocityBallToGoalReward,
    )
    from rlgym.rocket_league.reward_functions import TouchReward

    factories = {
        "goal": lambda: ScoringReward(concede=stage.concede),
        "touch": TouchReward,
        "touch_strength": TouchStrengthReward,
        "air_touch": AirTouchReward,
        "ball_to_goal": VelocityBallToGoalReward,
        "speed_toward_ball": SpeedTowardBallReward,
        "face_ball": FaceBallReward,
        "in_air": InAirReward,
        "boost": BoostReward,
    }
    return CombinedReward(*[(factories[name](), w) for name, w in stage.rewards.items()])


def make_state_mutator(stage: Stage):
    kickoff, rand, aerial = stage.start_mix
    choices = [(KickoffMutator(), kickoff), (RandomStateMutator(), rand), (AerialMutator(), aerial)]
    return MutatorSequence(
        FixedTeamSizeMutator(blue_size=config.TEAM_SIZE, orange_size=config.TEAM_SIZE),
        WeightedMutator([(m, w) for m, w in choices if w > 0]),
    )


def make_rlgym_env(stage: Stage | str = "touch") -> RLGym:
    from rlgym.rocket_league.sim import RocketSimEngine

    if isinstance(stage, str):
        stage = BY_NAME[stage]
    return RLGym(
        state_mutator=make_state_mutator(stage),
        obs_builder=make_obs_builder(),
        action_parser=make_action_parser(),
        reward_fn=make_reward(stage),
        termination_cond=GoalCondition(),
        truncation_cond=AnyCondition(
            NoTouchTimeoutCondition(timeout_seconds=stage.no_touch_timeout_s),
            TimeoutCondition(timeout_seconds=stage.episode_timeout_s),
        ),
        transition_engine=RocketSimEngine(),
    )


def build_env(stage_name: str = "touch"):
    """Entry point rlgym-ppo calls in each worker process
    (use functools.partial(build_env, stage_name) so it can be pickled)."""
    import os

    from rlgym_ppo.util import RLGymV2GymWrapper

    if os.environ.get("MLBOT_LIVE", "1") == "0":  # train.py --no-viz turns the live view off
        return RLGymV2GymWrapper(make_rlgym_env(stage_name))
    from .live_stream import StreamingWrapper

    return StreamingWrapper(make_rlgym_env(stage_name), stage_name)


def action_labels() -> list[str]:
    """Human-readable name for each of the 90 discrete actions."""
    table = LookupTableAction.make_lookup_table()
    labels = []
    for row in table:
        throttle, steer, pitch, yaw, roll, jump, boost, handbrake = row
        parts = []
        if boost:
            parts.append("BOOST")
        elif throttle:
            parts.append("fwd" if throttle > 0 else "back")
        if jump:
            parts.append("JUMP")
        if pitch or yaw or roll:
            if pitch:
                parts.append("nose " + ("up" if pitch > 0 else "down"))
            if yaw or steer:
                parts.append("turn " + ("R" if (yaw or steer) > 0 else "L"))
            if roll:
                parts.append("roll " + ("R" if roll > 0 else "L"))
        elif steer:
            parts.append("steer " + ("R" if steer > 0 else "L"))
        if handbrake:
            parts.append("drift")
        labels.append(" ".join(parts) or "coast")
    return labels


# Names for the 172 inputs of DefaultObs(zero_padding=3), used to label the input layer.
CAR_FEATURES = (
    "x", "y", "z", "fwd.x", "fwd.y", "fwd.z", "up.x", "up.y", "up.z",
    "vel.x", "vel.y", "vel.z", "angvel.x", "angvel.y", "angvel.z",
    "boost", "demo_timer", "on_ground", "boosting", "supersonic",
)
CAR_SLOTS = ("me", "ally1", "ally2", "opp1", "opp2", "opp3")


def obs_groups() -> list[tuple[str, int]]:
    """(group name, number of inputs) in observation order."""
    return [("ball", 9), ("boost pads", 34), ("my jump/flip state", 9)] + [
        (slot, len(CAR_FEATURES)) for slot in CAR_SLOTS
    ]


def obs_labels() -> list[str]:
    labels = [f"ball.{k}" for k in ("x", "y", "z", "vel.x", "vel.y", "vel.z", "angvel.x", "angvel.y", "angvel.z")]
    labels += [f"pad{i}" for i in range(34)]
    labels += [
        "holding_jump", "handbrake", "has_jumped", "is_jumping", "has_flipped",
        "is_flipping", "has_double_jumped", "can_flip", "air_time",
    ]
    for slot in CAR_SLOTS:
        labels += [f"{slot}.{f}" for f in CAR_FEATURES]
    return labels
