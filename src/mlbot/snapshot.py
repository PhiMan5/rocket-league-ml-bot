"""Turns a policy network into small JSON messages for the visualizer.

Three kinds of message:
  network      structure + weight statistics (sent after every training iteration)
  activations  what every neuron is doing for one observation (+ batch stats)
  metrics      training curves (reward, entropy, ...), stored as history by the hub
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch.nn as nn

from . import env
from .model import forward_with_activations

MAX_NODES = 48  # columns in the graph view are bucketed down to at most this many nodes
TOP_ACTIONS = 8


def _bucket_size(n: int) -> int:
    return max(1, math.ceil(n / MAX_NODES))


def _bucket_vec(v: np.ndarray, size: int) -> np.ndarray:
    pad = (-len(v)) % size
    if pad:
        v = np.concatenate([v, np.full(pad, np.nan)])
    return np.nanmean(v.reshape(-1, size), axis=1)


def _bucket_matrix(w: np.ndarray, out_size: int, in_size: int) -> np.ndarray:
    o, i = w.shape
    po, pi = (-o) % out_size, (-i) % in_size
    w = np.pad(w, ((0, po), (0, pi)), constant_values=np.nan)
    blocks = w.reshape(w.shape[0] // out_size, out_size, w.shape[1] // in_size, in_size)
    return np.nanmean(blocks, axis=(1, 3))


def _r(a, nd=4):
    return np.round(np.asarray(a, dtype=np.float64), nd).tolist()


class NetworkSnapshotter:
    """Keeps the previous weights so it can report how much each layer moved."""

    def __init__(self, source: str):
        self.source = source
        self._prev: list[np.ndarray] | None = None
        self._labels = env.action_labels()

    def network_message(self, model: nn.Module, timestep: int | None = None) -> dict:
        linears = [m for m in model.model if isinstance(m, nn.Linear)]
        weights = [m.weight.detach().cpu().numpy() for m in linears]
        biases = [m.bias.detach().cpu().numpy() for m in linears]
        sizes = [weights[0].shape[1]] + [w.shape[0] for w in weights]
        buckets = [_bucket_size(n) for n in sizes]

        layers = []
        for li, (w, b) in enumerate(zip(weights, biases)):
            change = None
            if self._prev is not None and self._prev[li].shape == w.shape:
                diff = w - self._prev[li]
                change = float(np.linalg.norm(diff) / (np.linalg.norm(self._prev[li]) + 1e-12))
            counts, edges = np.histogram(w, bins=40)
            layers.append(
                {
                    "name": "output" if li == len(weights) - 1 else f"hidden {li + 1}",
                    "in": int(w.shape[1]),
                    "out": int(w.shape[0]),
                    "weight_mean_abs": float(np.abs(w).mean()),
                    "weight_std": float(w.std()),
                    "bias_mean": float(b.mean()),
                    "relative_change": change,
                    "hist_counts": counts.tolist(),
                    "hist_edges": _r(edges),
                    "agg": _r(_bucket_matrix(w, buckets[li + 1], buckets[li]), 5),
                }
            )
        self._prev = [w.copy() for w in weights]
        return {
            "type": "network",
            "source": self.source,
            "time": time.time(),
            "timestep": timestep,
            "layer_sizes": sizes,
            "bucket_sizes": buckets,
            "input_groups": env.obs_groups(),
            "input_labels": env.obs_labels(),
            "action_labels": self._labels,
            "layers": layers,
        }

    def activations_message(self, model: nn.Module, obs, batch=None, timestep: int | None = None,
                            chosen: int | None = None, extra: dict | None = None) -> dict:
        """`obs` is the single observation to show; `batch` (optional) a few hundred
        observations used for per-neuron averages and the dead-neuron count."""
        probs, acts = forward_with_activations(model, obs)
        probs = probs.reshape(-1)
        order = np.argsort(-probs)[:TOP_ACTIONS]
        msg = {
            "type": "activations",
            "source": self.source,
            "time": time.time(),
            "timestep": timestep,
            "layers": [_r(a.reshape(-1), 3) for a in acts],
            "chosen": int(order[0] if chosen is None else chosen),
            "top_actions": [[int(i), self._labels[i], round(float(probs[i]), 4)] for i in order],
            "entropy": float(-(probs * np.log(np.clip(probs, 1e-11, 1))).sum()),
        }
        if batch is not None and len(batch):
            _, bacts = forward_with_activations(model, batch)
            hidden = bacts[1:-1]
            msg["batch_mean"] = [_r(a.mean(axis=0), 3) for a in bacts]
            msg["dead_fraction"] = [float((a.max(axis=0) <= 0).mean()) for a in hidden]
            msg["active_fraction"] = [float((a > 0).mean()) for a in hidden]
        if extra:
            msg.update(extra)
        return msg


def metrics_message(timestep: int, values: dict) -> dict:
    clean = {}
    for k, v in values.items():
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        clean[k] = None if math.isnan(f) or math.isinf(f) else f
    return {"type": "metrics", "source": "training", "time": time.time(), "timestep": int(timestep), "values": clean}
