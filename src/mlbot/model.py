"""Loading the trained policy and looking inside it.

rlgym-ppo saves the policy as a state_dict of an nn.Sequential stored under
`model` (Linear, ReLU, Linear, ReLU, ..., Linear, Softmax). PolicyNet rebuilds
the same structure from the saved weight shapes, so the bot does not need
rlgym-ppo installed and layer sizes never have to be configured twice.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from . import config

POLICY_FILE = "PPO_POLICY.pt"


class PolicyNet(nn.Module):
    def __init__(self, input_size: int, layer_sizes: list[int], n_actions: int):
        super().__init__()
        layers: list[nn.Module] = []
        prev = input_size
        for size in layer_sizes:
            layers += [nn.Linear(prev, size), nn.ReLU()]
            prev = size
        layers += [nn.Linear(prev, n_actions), nn.Softmax(dim=-1)]
        self.model = nn.Sequential(*layers)

    @property
    def linear_layers(self) -> list[nn.Linear]:
        return [m for m in self.model if isinstance(m, nn.Linear)]

    @property
    def layer_sizes(self) -> list[int]:
        lin = self.linear_layers
        return [lin[0].in_features] + [layer.out_features for layer in lin]

    @classmethod
    def from_state_dict(cls, state_dict: dict) -> "PolicyNet":
        weights = [state_dict[k] for k in sorted(
            (k for k in state_dict if k.endswith(".weight")),
            key=lambda k: int(k.split(".")[1]),
        )]
        input_size = weights[0].shape[1]
        hidden = [w.shape[0] for w in weights[:-1]]
        n_actions = weights[-1].shape[0]
        net = cls(input_size, hidden, n_actions)
        net.load_state_dict(state_dict)
        net.eval()
        return net

    @classmethod
    def load(cls, path: str | Path) -> "PolicyNet":
        path = Path(path)
        if path.is_dir():
            path = path / POLICY_FILE
        return cls.from_state_dict(torch.load(path, map_location="cpu", weights_only=True))


@torch.no_grad()
def forward_with_activations(model: nn.Module, obs) -> tuple[np.ndarray, list[np.ndarray]]:
    """Run `model` (a PolicyNet or rlgym-ppo DiscreteFF) and record every layer.

    Returns (action probabilities, [input, hidden1, hidden2, ..., output probs]).
    Hidden activations are taken after the ReLU, which is what the next layer sees.
    Works on a single observation or a batch.
    """
    seq: nn.Sequential = model.model
    device = next(seq.parameters()).device
    x = torch.as_tensor(np.asarray(obs), dtype=torch.float32, device=device)
    acts = [x]
    for module in seq:
        x = module(x)
        if isinstance(module, (nn.ReLU, nn.Softmax)):
            acts.append(x)
    return x.cpu().numpy(), [a.cpu().numpy() for a in acts]


def find_latest_checkpoint(root: Path = config.CHECKPOINT_DIR) -> Path | None:
    """Newest PPO_POLICY.pt below `root` (any run, any timestep)."""
    root = Path(root)
    if not root.exists():
        return None
    candidates = list(root.glob(f"*/*/{POLICY_FILE}"))
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime).parent


def find_latest_run_checkpoint(root: Path = config.CHECKPOINT_DIR) -> Path | None:
    """Highest-timestep checkpoint folder of the newest run, for resuming training.

    (rlgym-ppo's own "latest" lookup breaks when the save folder is not in the
    current directory, so we resolve it ourselves.)
    """
    root = Path(root)
    runs = [d for d in root.glob("run-*") if d.is_dir()] if root.exists() else []
    for run in sorted(runs, key=lambda d: d.stat().st_mtime, reverse=True):
        steps = [d for d in run.iterdir() if d.is_dir() and d.name.isdigit() and (d / POLICY_FILE).exists()]
        if steps:
            return max(steps, key=lambda d: int(d.name))
    return None
