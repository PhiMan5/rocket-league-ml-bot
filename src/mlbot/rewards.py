"""Shaped rewards.

A goal alone is far too rare for a fresh network to ever discover, so these
small "dense" rewards teach it the basics first: drive toward the ball, face
it, touch it, push it toward the opponent's net. Tune the weights in env.py.
"""

from typing import Any, Dict, List

import numpy as np
from rlgym.api import AgentID, RewardFunction
from rlgym.rocket_league import common_values
from rlgym.rocket_league.api import GameState


class _PerAgentReward(RewardFunction[AgentID, GameState, float]):
    def reset(self, agents: List[AgentID], initial_state: GameState, shared_info: Dict[str, Any]) -> None:
        pass

    def get_rewards(self, agents, state, is_terminated, is_truncated, shared_info) -> Dict[AgentID, float]:
        return {agent: float(self._reward(agent, state)) for agent in agents}

    def _reward(self, agent: AgentID, state: GameState) -> float:
        raise NotImplementedError


class SpeedTowardBallReward(_PerAgentReward):
    """Velocity component toward the ball, normalised to [0, 1]."""

    def _reward(self, agent, state):
        car = state.cars[agent].physics
        to_ball = state.ball.position - car.position
        dist = np.linalg.norm(to_ball)
        if dist < 1e-6:
            return 0.0
        speed_toward = float(np.dot(car.linear_velocity, to_ball / dist))
        return max(speed_toward / common_values.CAR_MAX_SPEED, 0.0)


class FaceBallReward(_PerAgentReward):
    """Cosine between the car's nose and the direction to the ball, in [-1, 1]."""

    def _reward(self, agent, state):
        car = state.cars[agent].physics
        to_ball = state.ball.position - car.position
        dist = np.linalg.norm(to_ball)
        if dist < 1e-6:
            return 0.0
        return float(np.dot(car.forward, to_ball / dist))


class InAirReward(_PerAgentReward):
    """Small bonus for being airborne, so the bot does not forget how to jump."""

    def _reward(self, agent, state):
        return 0.0 if state.cars[agent].on_ground else 1.0


class VelocityBallToGoalReward(_PerAgentReward):
    """Ball velocity component toward the opponent's goal, normalised."""

    def _reward(self, agent, state):
        car = state.cars[agent]
        goal_y = common_values.BACK_NET_Y if car.is_blue else -common_values.BACK_NET_Y
        goal = np.array([0.0, goal_y, common_values.GOAL_HEIGHT / 2])
        to_goal = goal - state.ball.position
        to_goal /= np.linalg.norm(to_goal)
        return float(np.dot(state.ball.linear_velocity, to_goal) / common_values.BALL_MAX_SPEED)


class ScoringReward(RewardFunction[AgentID, GameState, float]):
    """+1 when your team scores, -concede when you concede.

    concede < 1 makes the bot more aggressive (the RLGym-PPO guide suggests
    concede = 1 - aggression_bias, with an aggression bias of about 0.2).
    """

    def __init__(self, concede: float = 1.0):
        self.concede = concede

    def reset(self, agents, initial_state, shared_info):
        pass

    def get_rewards(self, agents, state, is_terminated, is_truncated, shared_info):
        if not state.goal_scored:
            return {a: 0.0 for a in agents}
        return {
            a: 1.0 if state.scoring_team == state.cars[a].team_num else -self.concede
            for a in agents
        }


class TouchStrengthReward(RewardFunction[AgentID, GameState, float]):
    """Reward for touching the ball, scaled by how much the touch changed the
    ball's velocity, so light pushes and ball-dribbling farm little reward."""

    def __init__(self, min_reward: float = 0.1):
        self.min_reward = min_reward
        self._prev_ball_vel = np.zeros(3)

    def reset(self, agents, initial_state, shared_info):
        self._prev_ball_vel = np.array(initial_state.ball.linear_velocity, dtype=np.float64)

    def get_rewards(self, agents, state, is_terminated, is_truncated, shared_info):
        ball_vel = np.array(state.ball.linear_velocity, dtype=np.float64)
        dv = np.linalg.norm(ball_vel - self._prev_ball_vel) / common_values.BALL_MAX_SPEED
        self._prev_ball_vel = ball_vel
        strength = min(1.0, max(self.min_reward, dv * 2.0))
        return {a: strength if state.cars[a].ball_touches > 0 else 0.0 for a in agents}


class AirTouchReward(_PerAgentReward):
    """Touching the ball while airborne: min(time in air, ball height), both normalised.
    Cheap wall-taps score low, real aerials score high."""

    MAX_TIME_IN_AIR = 1.75

    def _reward(self, agent, state):
        car = state.cars[agent]
        if car.ball_touches == 0 or car.on_ground:
            return 0.0
        air_frac = min(car.air_time_since_jump, self.MAX_TIME_IN_AIR) / self.MAX_TIME_IN_AIR
        height_frac = state.ball.position[2] / common_values.CEILING_Z
        return float(min(air_frac, height_frac))


class BoostReward(_PerAgentReward):
    """sqrt(boost fraction): having some boost matters more than hoarding all of it."""

    def _reward(self, agent, state):
        return float(np.sqrt(max(state.cars[agent].boost_amount, 0.0) / 100.0))

