"""Train the bot with PPO in the RocketSim simulator.

    python train.py                 # resume the newest run, or start a new one
    python train.py --fresh         # start from a random network
    python train.py --n-proc 4      # fewer parallel simulators (weaker CPU)

While training runs:  p = pause,  c = save checkpoint,  q = save and quit.
Start the dashboard (python -m viz.server) to watch the network learn.
"""

import argparse
import functools
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from mlbot import config  # noqa: E402
from mlbot.stages import STAGES  # noqa: E402


def default_n_proc() -> int:
    """More processes than CPU threads keeps the CPU busy while others wait for the
    GPU, but each process needs ~0.85 GB of RAM on Windows (it loads PyTorch)."""
    threads = os.cpu_count() or 4
    try:
        import psutil

        ram_gb = psutil.virtual_memory().total / 1024**3
        by_ram = int((ram_gb - 4) / 0.85)
    except ImportError:
        by_ram = threads
    return max(1, min(32, threads + 2, by_ram))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-proc", type=int, default=default_n_proc(),
                   help="parallel simulator processes (default: CPU threads + 2, limited by RAM at ~0.85 GB each)")
    p.add_argument("--stage", choices=[s.name for s in STAGES], default=None,
                   help="force a curriculum stage (default: chosen from timesteps trained, advances automatically)")
    p.add_argument("--net", choices=sorted(config.NETWORK_PRESETS), default=None,
                   help="network size for a NEW run (default: large with an NVIDIA GPU, else medium)")
    p.add_argument("--timesteps", type=float, default=1e13, help="stop after this many steps in total")
    p.add_argument("--ts-per-iteration", type=int, default=None,
                   help="override the stage's steps collected per PPO iteration")
    p.add_argument("--minibatch", type=int, default=50_000,
                   help="PPO minibatch size; lower it if you run out of GPU memory (doesn't change learning)")
    p.add_argument("--epochs", type=int, default=2,
                   help="PPO passes over each batch (1 = faster updates, 2-3 = more learning per sample)")
    p.add_argument("--lr", type=float, default=None, help="override the stage's learning rate")
    p.add_argument("--save-every", type=float, default=5e6, help="checkpoint every N steps")
    p.add_argument("--fresh", action="store_true", help="ignore old checkpoints and start from scratch")
    p.add_argument("--device", default="auto", help="auto, cpu or cuda")
    p.add_argument("--viz-url", default=config.VIZ_URL, help="dashboard address")
    p.add_argument("--no-viz", action="store_true", help="don't send data to the dashboard")
    p.add_argument("--wandb", action="store_true", help="also log to Weights & Biases")
    return p.parse_args()


def _hours_from_history() -> float:
    """Older versions restarted the clock with every run: add up each run's
    final "Training Hours" from the dashboard history instead."""
    import json

    total, last = 0.0, 0.0
    try:
        with open(config.ROOT / "data" / "metrics_history.jsonl", encoding="utf-8") as f:
            for line in f:
                h = json.loads(line).get("Training Hours")
                if h is None:
                    continue
                if h < last:  # a new run started
                    total += last
                last = h
    except (OSError, ValueError):
        return 0.0
    return total + last


def attach_visualizer(learner, url: str, stage_name: str = "", enabled: bool = True):
    """Wrap PPO's learn() so every iteration sends the network state to the dashboard
    and prints where the time goes (simulation vs. network update)."""
    import numpy as np

    from mlbot.snapshot import NetworkSnapshotter, metrics_message
    from mlbot.viz_client import VizPublisher

    pub = VizPublisher(url, enabled=enabled)
    snap = NetworkSnapshotter("training")
    ppo = learner.ppo_learner
    original_learn = ppo.learn
    rng = np.random.default_rng(0)
    # Training time adds up across restarts (stored in data/training_time.json)
    time_file = config.ROOT / "data" / "training_time.json"
    try:
        import json

        previous_s = float(json.loads(time_file.read_text())["seconds"])
    except (OSError, ValueError, KeyError):
        previous_s = _hours_from_history() * 3600
    started = time.time()
    last = {"t": time.time(), "ts": learner.agent.cumulative_timesteps, "end": time.time()}

    pub.publish(snap.network_message(ppo.policy, learner.agent.cumulative_timesteps))

    def learn_and_publish(exp):
        t_update = time.time()
        report = original_learn(exp)
        update_s = time.time() - t_update
        try:
            ts = int(learner.agent.cumulative_timesteps)
            now = time.time()
            steps = ts - last["ts"]
            sps = steps / max(now - last["t"], 1e-6)
            collect_s = max(t_update - last["end"], 1e-6)  # simulation + inference (+ GAE)
            last.update(t=now, ts=ts)
            print(f"[speed] {sps:,.0f} steps/s overall | simulating {collect_s:.1f}s "
                  f"({steps / collect_s:,.0f} steps/s) | network update {update_s:.1f}s "
                  f"({update_s / max(collect_s + update_s, 1e-6):.0%} of the time)")

            states = exp.states
            n = len(states)
            batch = None
            if n:
                idx = rng.choice(n, size=min(512, n), replace=False)
                batch = states[idx].detach().cpu().numpy()
            values = dict(report)
            values["Policy Reward"] = learner.agent.average_reward
            values["Steps per Second"] = sps
            values["Simulation Steps per Second"] = steps / collect_s
            values["Collection Seconds"] = collect_s
            values["Update Seconds"] = update_s
            total_s = previous_s + (now - started)
            values["Training Hours"] = total_s / 3600
            try:
                import json

                time_file.parent.mkdir(parents=True, exist_ok=True)
                time_file.write_text(json.dumps({"seconds": total_s}))
            except OSError:
                pass
            values["Stage"] = [st.name for st in STAGES].index(stage_name) + 1 if stage_name else None
            values["Mean Step Reward"] = float(exp.rewards.mean().item()) if len(exp.rewards) else None

            if enabled:  # lets the dashboard show the CURRENT network for the live match view
                try:
                    import torch

                    tmp = config.LIVE_POLICY_FILE.with_suffix(".tmp")
                    torch.save(ppo.policy.state_dict(), tmp)
                    os.replace(tmp, config.LIVE_POLICY_FILE)
                except OSError:  # file briefly in use by the dashboard (Windows); next iteration
                    pass
            pub.publish(metrics_message(ts, values))
            pub.publish(snap.network_message(ppo.policy, ts))
            if batch is not None:
                pub.publish(snap.activations_message(ppo.policy, batch[0], batch=batch, timestep=ts))
        except Exception as e:  # visualisation must never kill a training run
            print(f"[viz] snapshot failed: {e!r}")
        last["end"] = time.time()
        return report

    ppo.learn = learn_and_publish
    return pub


def layer_sizes_from_checkpoint(folder: Path, file: str) -> tuple[int, ...]:
    import torch

    sd = torch.load(folder / file, map_location="cpu", weights_only=True)
    keys = sorted((k for k in sd if k.endswith(".weight")), key=lambda k: int(k.split(".")[1]))
    return tuple(int(sd[k].shape[0]) for k in keys[:-1])


def checkpoint_timesteps(folder: Path | None) -> int:
    return int(folder.name) if folder is not None and folder.name.isdigit() else 0


def run_stage(args, load_from: Path | None, stage, policy_layers, critic_layers, limit: int):
    """Train one curriculum stage until `limit` timesteps; returns the last checkpoint folder."""
    from rlgym_ppo import Learner

    from mlbot.env import build_env
    from mlbot.model import find_latest_run_checkpoint

    ts = args.ts_per_iteration or stage.ts_per_iteration
    lr = args.lr or stage.lr
    print(f"\n=== Stage '{stage.name}': lr {lr:g}, {ts:,} steps/iteration, network {policy_layers} ===\n")
    learner = Learner(
        functools.partial(build_env, stage.name),
        n_proc=args.n_proc,
        min_inference_size=max(1, int(round(args.n_proc * 0.9))),
        metrics_logger=None,
        ppo_batch_size=ts,
        ts_per_iteration=ts,
        exp_buffer_size=ts * 2,
        ppo_minibatch_size=min(args.minibatch, ts),
        policy_layer_sizes=policy_layers,
        critic_layer_sizes=critic_layers,
        ppo_ent_coef=stage.ent_coef,
        ppo_epochs=args.epochs,
        gae_gamma=stage.gamma,
        policy_lr=lr,
        critic_lr=lr,
        standardize_returns=True,
        standardize_obs=False,  # the bot feeds raw observations, so don't normalise them here
        save_every_ts=int(args.save_every),
        timestep_limit=limit,
        checkpoints_save_folder=str(config.CHECKPOINT_DIR / "run"),
        add_unix_timestamp=True,
        checkpoint_load_folder=str(load_from) if load_from else None,
        n_checkpoints_to_keep=10,
        log_to_wandb=args.wandb,
        wandb_project_name="rocket-league-ml-bot",
        device=args.device,
    )
    attach_visualizer(learner, args.viz_url, stage.name, enabled=not args.no_viz)
    interrupted = False
    try:
        learner.learn()
    except KeyboardInterrupt:  # Ctrl+C: keep the progress
        print("\nInterrupted, saving checkpoint...")
        interrupted = True
    # rlgym-ppo does not save when it reaches timestep_limit, so always save here
    learner.save(learner.agent.cumulative_timesteps)
    reached = learner.agent.cumulative_timesteps >= limit
    return find_latest_run_checkpoint(), (reached and not interrupted)


def main():
    args = parse_args()
    if args.no_viz:
        os.environ["MLBOT_LIVE"] = "0"  # inherited by the simulator processes
    import torch

    from mlbot.model import find_latest_run_checkpoint
    from mlbot.stages import BY_NAME, next_stage_start, stage_for

    config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    load_from = None if args.fresh else find_latest_run_checkpoint()
    if load_from:
        policy_layers = layer_sizes_from_checkpoint(load_from, "PPO_POLICY.pt")
        critic_layers = layer_sizes_from_checkpoint(load_from, "PPO_VALUE_NET.pt")
        print(f"Resuming from {load_from} (network {policy_layers})")
    else:
        net = args.net or ("large" if torch.cuda.is_available() else "medium")
        policy_layers = critic_layers = config.NETWORK_PRESETS[net]
        print(f"Starting a new run from a random '{net}' network {policy_layers}")

    while True:
        done = checkpoint_timesteps(load_from)
        stage = BY_NAME[args.stage] if args.stage else stage_for(done)
        nxt = None if args.stage else next_stage_start(stage)
        limit = int(min(args.timesteps, nxt) if nxt else args.timesteps)
        load_from, finished_stage = run_stage(args, load_from, stage, policy_layers, critic_layers, limit)
        if not finished_stage or limit >= args.timesteps:
            break
        print(f"\nStage '{stage.name}' complete, moving on to the next stage...")


if __name__ == "__main__":
    main()
