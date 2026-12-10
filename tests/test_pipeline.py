"""Fast checks that training, the bot and the dashboard fit together.
Run with:  python -m pytest -q   (no Rocket League needed)"""

import json

import numpy as np
import pytest
import torch

from mlbot import env, stages
from mlbot.model import PolicyNet, forward_with_activations
from mlbot.snapshot import NetworkSnapshotter, metrics_message


@pytest.mark.parametrize("stage", [s.name for s in stages.STAGES])
def test_every_stage_runs(stage):
    e = env.make_rlgym_env(stage)
    obs = e.reset()
    assert all(o.shape == (172,) for o in obs.values())
    for _ in range(50):
        obs, rew, term, trunc = e.step({k: np.array([np.random.randint(90)]) for k in obs})
        assert all(np.isfinite(r) for r in rew.values())
        if any(term.values()) or any(trunc.values()):
            obs = e.reset()


def test_labels_match_spaces():
    assert len(env.obs_labels()) == 172 == sum(n for _, n in env.obs_groups())
    assert len(env.action_labels()) == 90


def test_stage_selection():
    assert stages.stage_for(0).name == "touch"
    assert stages.stage_for(int(stages.BY_NAME["score"].starts_at)).name == "score"
    assert stages.stage_for(10**12).name == "compete"
    assert stages.next_stage_start(stages.BY_NAME["compete"]) is None


def test_policy_roundtrip_matches_rlgym_ppo(tmp_path):
    from rlgym_ppo.ppo.discrete_policy import DiscreteFF

    ppo_policy = DiscreteFF(172, 90, (64, 32), "cpu")
    torch.save(ppo_policy.state_dict(), tmp_path / "PPO_POLICY.pt")
    net = PolicyNet.load(tmp_path)
    assert net.layer_sizes == [172, 64, 32, 90]
    obs = np.random.randn(172).astype(np.float32)
    probs, acts = forward_with_activations(net, obs)
    assert np.allclose(probs, ppo_policy.get_output(obs).detach().numpy(), atol=1e-6)
    assert [a.shape[-1] for a in acts] == [172, 64, 32, 90]


def test_snapshots_are_json():
    net = PolicyNet(172, [1024, 1024], 90)
    snap = NetworkSnapshotter("training")
    batch = np.random.randn(64, 172).astype(np.float32)
    msgs = [
        snap.network_message(net, 0),
        snap.network_message(net, 1),
        snap.activations_message(net, batch[0], batch=batch, timestep=1),
        metrics_message(1, {"Policy Reward": 1.0, "bad": float("nan"), "text": "x"}),
    ]
    for m in msgs:
        json.dumps(m, allow_nan=False)
    assert msgs[1]["layers"][0]["relative_change"] == 0.0
    assert len(msgs[0]["layers"][0]["agg"]) <= 48


async def test_dashboard_hub(aiohttp_client, tmp_path):
    from viz.server import make_app

    client = await aiohttp_client(make_app(tmp_path / "history.jsonl"))
    ws = await client.ws_connect("/ws")
    assert (await ws.receive_json())["type"] == "history"
    r = await client.post("/api/publish", json=metrics_message(5, {"Policy Reward": 2.0}))
    assert (await r.json())["ok"]
    msg = await ws.receive_json()
    assert msg["type"] == "metrics" and msg["values"]["Policy Reward"] == 2.0
    assert (tmp_path / "history.jsonl").exists()
