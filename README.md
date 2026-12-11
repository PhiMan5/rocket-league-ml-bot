# Rocket League ML Bot

A Rocket League bot that teaches itself to play through reinforcement learning, plus a live view of its neural network.

![Dashboard: a live training match in 3D above the policy network, with the bot's current decision on the right](docs/dashboard.jpg)

- **Training:** the bot plays millions of 1v1 self-play games in [RocketSim](https://github.com/ZealanL/RocketSim), a Rocket League physics simulator that runs much faster than real time. It learns with PPO ([rlgym-ppo](https://github.com/AechPro/rlgym-ppo)) on top of [RLGym v2](https://rlgym.org).
- **Playing:** the trained network drives a real car in Rocket League through [RLBot v5](https://wiki.rlbot.org/v5/). You can play against it, pit it against Psyonix bots, or watch it play itself.
- **Watching it learn:** a web dashboard shows every layer of the network live, while it trains and while it plays. You see which neurons fire, which weights are strongest, how much each layer changed, and what the bot is about to do. An in-game HUD shows a compact version on top of the game.

```
            training (RocketSim, 10 processes)               Rocket League (RLBot v5)
            ┌──────────────────────────────┐                ┌──────────────────────────┐
 train.py ─▶│ PPO updates the policy network│── checkpoints ─▶│ bot/bot.py loads newest  │
            └──────────────┬───────────────┘  data/checkpoints│ model, draws HUD in game │
                           │ weights, activations, metrics    └────────────┬─────────────┘
                           ▼                                               │ live activations
                    viz/server.py  ◀───────────────────────────────────────┘
                    http://127.0.0.1:8765   (dashboard, or ?overlay=1 for OBS / on-top window)
```

---

## 1. One-time setup (Windows)

**You need:**

| What | Where |
|---|---|
| Rocket League (Steam or Epic) | installed and launched at least once |
| Python **3.12** (not 3.13, which RLBot's RLGym wrapper doesn't support yet) | [python.org/downloads](https://www.python.org/downloads/). Tick "Add python.exe to PATH" and keep the "py launcher" option on. |
| RLBot v5 | [rlbot.org/v5](http://www.rlbot.org/v5). Run the installer. It puts `RLBotServer.exe` in `%LOCALAPPDATA%\RLBot5\bin`, where `play.py` finds it automatically. |
| An NVIDIA driver that's reasonably recent | for CUDA (GeForce Experience / NVIDIA App) |

**Then, in this folder:**

```bat
scripts\setup.bat
```

The script creates `.venv`, installs PyTorch with CUDA for your GPU, and installs RLGym, RocketSim, rlgym-ppo and RLBot. At the end it should print `GPU: "YOUR GPU"`. If it says `NOT FOUND`, update the NVIDIA driver and run the script again.

Check that everything fits together (no game needed):

```bat
scripts\test.bat
```

## 2. Train

Open two terminals (or double-click the scripts):

```bat
scripts\dashboard.bat      REM opens http://127.0.0.1:8765 in your browser
scripts\train.bat          REM starts / resumes training
```

- While training runs, press **p** to pause, **c** to save a checkpoint, and **q** to save and quit. Ctrl+C also saves.
- `train.bat` always **resumes** the newest run. To start over with a new random network, run `scripts\train.bat --fresh`.
- Checkpoints go to `data\checkpoints\run-<id>\<timesteps>\` every 5M steps. The last 10 are kept per run.

### How long?

These are rough numbers for a Ryzen 5 3600X with 10 simulator processes, at about 5–10k steps per second. 1 step is 1/15 s of game time. At 5k steps per second, double the times.

| Steps | Time | What you should see |
|---|---|---|
| 0 – 5M | minutes | random flailing, then driving toward the ball |
| ~20M – 75M | 1 – 3 h | chases and hits the ball reliably, jumps |
| 75M – 500M | ~3 h – 15 h | pushes the ball toward the net, scores on an empty goal, first saves |
| 500M – 2B | ~1 – 3 days | real 1v1 play: shots, challenges, boost management, early aerials |
| 5B+ | a week+ | strong mechanics. The best community bots train tens of billions of steps |

Training doesn't need the game open. You can play other things, but training slows down.

### The curriculum (how it learns fast)

The bot is rewarded for different things as it improves. `train.py` switches stage automatically based on the timesteps trained. Each stage follows what the strongest community bots do, as summarised in the [RLGym-PPO guide](https://github.com/ZealanL/RLGym-PPO-Guide) and the [GigaLearn guide](https://github.com/Kuenec/GGL-Guide). All values are in `src/mlbot/stages.py`.

| Stage | From | Rewards (weight) | LR | Steps / iteration | Episodes start as |
|---|---|---|---|---|---|
| **touch** | 0 | touch 50, speed toward ball 5, face ball 1, in air 0.15 | 2e-4 | 50k | 30% kickoff, 70% random |
| **score** | 75M | goal ±20, ball→goal velocity 10, touch *strength* 5, speed to ball 2, boost 0.3, ... | 1.5e-4 | 100k | 25% kickoff, 65% random, 10% aerial |
| **compete** | 500M | goal +20 / concede −16 (aggression bias), ball→goal 6, **air touch 4**, touch strength 2, boost 0.5, ... | 1e-4 | 200k | 20% kickoff, 60% random, 20% aerial |

Why it's set up this way:

- **Random start states** (`src/mlbot/state_setters.py`) are the biggest speed-up. If every episode starts as a kickoff, the bot spends almost all its time in one situation. Random positions and velocities teach recoveries, defence and shots much sooner, and the aerial scenario (high slow ball, full boost) teaches it to leave the ground.
- **No scoring reward in stage 1.** A bot that can't hit the ball never scores, so a goal reward is only noise at that point. A big touch reward gets it to the ball fast.
- **Touch strength instead of touch count** later on, so it can't farm reward by gently pushing the ball around.
- **Air touch = min(time in air, ball height)**: wall taps earn little and real aerials earn a lot.
- **Concede penalty < goal reward** in stage 3, an aggression bias of 0.2, so the bot plays for goals instead of only defending.
- **Lower learning rate and bigger batches** as it gets better. Refining skills needs smaller, more stable updates.

If the bot is clearly ahead of the schedule (it scores at 40M, say), jump ahead with `scripts\train.bat --stage score`. If it seems stuck, try a lower learning rate: `--lr 1e-4`.

### Defaults for your PC

| Setting | Default | Why / when to change |
|---|---|---|
| `--n-proc` | CPU threads + 2, limited by RAM (= **14** with 12 threads and 16 GB) | More processes than threads keeps the CPU busy while some wait for the GPU. Each process uses about 0.85 GB of RAM, so watch the RAM in Task Manager: above ~90% Windows starts swapping and everything gets slower. |
| `--net` | **large** (4 × 1024, ~3.5M weights) with a GPU, **medium** (4 × 512) without | Bigger networks reach a higher skill ceiling but each step costs more. Only matters for a *new* run (`--fresh`). A resumed run keeps its checkpoint's size. |
| `--minibatch` | 50,000 | Fits in 8 GB of VRAM. Lower it (25,000) if you get CUDA out-of-memory errors. It doesn't change what the bot learns. |
| `--save-every` | 5M steps | |

**Trade-offs worth knowing:**

- **Network size:** `large` learns early skills a bit slower per hour, because steps per second drop, but gets much further in the long run. If you mostly want to see something play quickly, `--fresh --net medium` gets there faster.
- **Learning rate:** higher learns faster but can become unstable. Watch the *KL divergence* and *clip fraction* charts. If clip fraction stays above ~0.2, the LR is too high.
- **Entropy (0.01):** keeps the bot exploring. Lower it only to polish a finished bot.
- **Reward farming:** a rising reward doesn't always mean a better bot. The real test is in the game. Run `scripts\play.bat psyonix` now and then and see which Psyonix level it beats.
- **What's not built in yet:** *self-play against older versions* (instead of always against its current self) and skill ratings. These help at high levels to avoid the bot "forgetting" how to beat old strategies. If you outgrow Python training, GigaLearnCPP (see the GigaLearn guide linked above) is a C++ trainer used by top bots that gets several times more steps per second, at the cost of a less friendly setup.

## 3. Play against it in Rocket League

```bat
scripts\play.bat            REM you (blue) vs the bot (orange)
scripts\play.bat psyonix    REM bot vs a Psyonix bot (change skill in matches\vs_psyonix.toml)
scripts\play.bat selfplay   REM bot vs bot, just spectate
scripts\play.bat --epic     REM add this if you own Rocket League on Epic
```

This starts RLBotServer, launches Rocket League and starts the match. Alternatively, open the RLBot v5 GUI, add `bot\bot.toml`, and start a match from there.

- The bot **loads the newest checkpoint** and **checks for a newer one every 20 s**, so you can leave a match running while training and watch it improve.
- With no checkpoint yet, it plays with a random network. That's useful for checking that everything works.
- By default it always picks its most likely action. Set `MLBOT_SAMPLE=1` to sample like during training, which plays a bit more chaotically.

### In-game HUD

The top-left of the screen shows the network live:

- One row of cells per layer (input, then each hidden layer). Brighter cells mean more active neurons.
- Below that are the 3 actions it is considering, with their probabilities.

This needs `enable_rendering = true` in the match file, which is already set. Set `MLBOT_HUD=0` to hide it.

## 4. The dashboard

`scripts\dashboard.bat` serves the dashboard at <http://127.0.0.1:8765>. It switches automatically to **Live game** while a match is running, and back to **Training** afterwards.

| Panel | What it shows |
|---|---|
| **Live training match** | One of the simulator's training games, replayed in real time, in **3D** (drag to rotate, scroll to zoom, *Ball cam* follows the watched car like the in-game camera) or as a **2D** view from above: ball, cars with full rotation and boost, and boost pads (yellow = available). The network panels below follow the **blue car with the white outline** frame by frame, so you see which neurons fire when it does something. You can speed it up (1×/2×/4×) or jump to the newest match. Only one simulator process records, and only as many games as you can watch, so training speed is practically unaffected. |
| **Policy network** | Every layer as a column. Nodes are neurons (groups of neurons for big layers). Lines are the strongest connections, blue for positive and red for negative, brighter when the neuron feeding them is active. The ring marks the chosen action. Hover for details. |
| **Decision** | The 8 most likely actions and the network's uncertainty (entropy). In live mode this also shows score, speed, boost and model version. |
| **Neuron activity** | Every single neuron as a cell. For the input layer, blue means positive and red negative. Hover to see what the input is (e.g. `ball.vel.y`, `opp1.boost`). |
| **Learning activity per layer** | How much each layer's weights changed in the last update, how many neurons are *dead* (never fire), and the weight distribution. Dead neurons creeping up is a sign the LR is too high. |
| **Training curves** | Reward, entropy, critic loss, KL, clip fraction, update size, steps per second, smoothed, with hover. History is saved in `data\metrics_history.jsonl`. |

**Overlay on top of the game:** open <http://127.0.0.1:8765/?overlay=1> for a compact version with a transparent background. You can:

- In **OBS**, add it as a *Browser Source* (1280×720).
- Or put a small browser window next to or over the game. Rocket League has to be in *borderless* mode for windows to show on top.

## Project layout

```
train.py               training entry point (curriculum, resume, dashboard hook)
play.py                starts a Rocket League match via RLBot v5
bot/bot.py             the in-game bot (+ HUD, hot reload);  bot/bot.toml for RLBot
matches/*.toml         match setups (vs human / vs Psyonix / self-play)
src/mlbot/
  config.py            shared settings (network presets, dashboard port)
  stages.py            curriculum: rewards, LR, batch size per stage
  env.py               RLGym environment: observations, actions, rewards, episode starts
  rewards.py           reward functions
  state_setters.py     random / aerial / kickoff episode starts
  model.py             loads checkpoints, records layer activations
  snapshot.py          turns the network into JSON for the dashboard
  viz_client.py        non-blocking sender to the dashboard
viz/server.py          dashboard hub (aiohttp + WebSocket);  viz/static/ the web page
tests/                 python -m pytest -q
```

**Changing what the bot sees or can do:** training and the bot share `make_obs_builder()` and `make_action_parser()` in `src/mlbot/env.py`. If you change either, old checkpoints no longer fit, so start with `--fresh`. Rewards and stages can be changed at any time, and the run continues.

## Troubleshooting

- **`play.py` can't find RLBotServer:** install RLBot v5 from [rlbot.org/v5](http://www.rlbot.org/v5). Antivirus software sometimes quarantines `RLBotServer.exe`, so add an exception for `%LOCALAPPDATA%\RLBot5`.
- **The bot just sits there:** check the bot's console window for errors. Make sure `.venv` exists, because `bot.toml` runs `..\.venv\Scripts\python.exe`.
- **No HUD in game:** rendering may be toggled off. Check that `enable_rendering = true` is set in the match file.
- **Dashboard says "Waiting for training…":** start the dashboard *before* or while `train.py` runs. It updates after each training iteration, every few seconds.
- **Training is slow:** every iteration prints a line like
  `[speed] 4,500 steps/s overall | simulating 9.0s (5,500 steps/s) | network update 2.1s (19% of the time)`.
  The same numbers are in the dashboard charts.
  - **Network update takes more than ~25% of the time:** the network is the bottleneck. Check that the console says `Using device cuda`. Then try `--epochs 1`, or start over with a smaller network: `--fresh --net medium`.
  - **Simulating is slow:** the CPU is the bottleneck. In Task Manager, the CPU should be near 100%. If it isn't, try `--n-proc 12` or `--n-proc 14`. Close Rocket League and other heavy programs, and use the Windows "High performance" power plan. Windows Defender scanning the Python processes can also cost speed, so you can add the project folder as an exclusion.
- **`Using device cpu` although you have a GPU:** the CPU build of PyTorch was installed. Run `.venv\Scripts\python -m pip install torch --force-reinstall --index-url https://download.pytorch.org/whl/cu126`.

## License

This project is licensed under the [MIT License](LICENSE).

Third-party code: `viz/static/vendor/three/` contains [three.js](https://threejs.org/) r187, copyright the three.js authors, also MIT licensed. Its license is in `viz/static/vendor/three/LICENSE`. Python dependencies (RLGym, rlgym-ppo, RocketSim, RLBot, PyTorch, aiohttp, NumPy) are installed from their own sources and keep their own licenses.

This is a fan project. It is not affiliated with or endorsed by Psyonix or Epic Games. Rocket League is a trademark of Psyonix LLC. This repository contains no game files or assets: the 3D view in the dashboard is drawn from simple shapes, and no collision meshes or other files from the game are included.
