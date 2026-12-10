import numpy as np

from mlbot import live_stream
from mlbot.env import make_rlgym_env


class FakePub:
    def __init__(self):
        self.msgs = []

    def publish(self, m):
        self.msgs.append(m)


def test_streamer_records_an_episode(monkeypatch):
    monkeypatch.setattr(live_stream, "_claim_streamer", lambda: True)
    monkeypatch.setattr(live_stream, "VizPublisher", lambda *a, **k: FakePub())
    env = live_stream.StreamingWrapper(make_rlgym_env("touch"), "touch")
    obs = env.reset()
    for _ in range(3000):
        obs, rews, done, trunc, info = env.step(np.random.randint(0, 90, size=(len(obs), 1)))
        if env._pub and env._pub.msgs:
            break
        if done or trunc:
            obs = env.reset()
    ep = env._pub.msgs[0]
    assert ep["type"] == "episode"
    assert len(ep["frames"]) == len(ep["actions"]) + 1 == len(ep["obs"]) + 1
    assert len(ep["obs"][0]) == 172 and len(ep["pads"]) == 34
    assert len(ep["frames"][0]) == 5 + live_stream.CAR_STRIDE * len(ep["cars"])
