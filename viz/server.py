"""Visualizer hub: receives snapshots from training and the in-game bot and
streams them to every open dashboard.

    python -m viz.server            # then open http://127.0.0.1:8765
    python -m viz.server --port 9000

Open http://127.0.0.1:8765/?overlay=1 for a compact, transparent view
(use it as an OBS browser source or put a small browser window on top of the game).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import deque
from pathlib import Path

from aiohttp import WSMsgType, web

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"
HISTORY_FILE = ROOT.parent / "data" / "metrics_history.jsonl"
LIVE_POLICY_FILE = ROOT.parent / "data" / "live_policy.pt"
MAX_HISTORY = 20_000


class ReplayBrain:
    """Runs the newest policy on the frames of the live training match, so the
    network view can follow the match the dashboard is playing back."""

    def __init__(self, policy_file: Path):
        self.policy_file = policy_file
        self.model = None
        self.mtime = 0.0
        self.checked = 0.0
        self.snap = None

    def _refresh(self):
        import time

        if time.time() - self.checked < 3:
            return
        self.checked = time.time()
        try:
            from mlbot.model import PolicyNet, find_latest_checkpoint
            from mlbot.snapshot import NetworkSnapshotter

            path = self.policy_file
            if not path.exists():
                ckpt = find_latest_checkpoint()
                if ckpt is None:
                    return
                path = ckpt / "PPO_POLICY.pt"
            mtime = path.stat().st_mtime
            if self.model is None or mtime > self.mtime:
                self.model = PolicyNet.load(path)
                self.mtime = mtime
                if self.snap is None:
                    self.snap = NetworkSnapshotter("replay")
        except Exception as e:  # torch missing, file being written, ...
            print(f"[replay] could not load policy: {e!r}")

    def activations(self, obs, action, extra) -> dict | None:
        self._refresh()
        if self.model is None or len(obs) != self.model.layer_sizes[0]:
            return None
        return self.snap.activations_message(self.model, obs, chosen=action, extra=extra)


class Hub:
    def __init__(self, history_file: Path | None = HISTORY_FILE):
        self.clients: set[web.WebSocketResponse] = set()
        self.episodes: dict[str, dict] = {}  # id -> obs/actions kept for the replay brain
        self.episode_order: deque = deque()
        self.brain = ReplayBrain(LIVE_POLICY_FILE)
        self.latest: dict[str, dict] = {}  # "<type>:<source>" -> last message
        self.history: deque = deque(maxlen=MAX_HISTORY)
        self.history_file = history_file
        if history_file and history_file.exists():
            for line in history_file.read_text(encoding="utf-8").splitlines():
                try:
                    self.history.append(json.loads(line))
                except json.JSONDecodeError:
                    pass

    async def publish(self, msg: dict) -> None:
        kind = msg.get("type")
        if kind == "episode":
            self.episodes[msg["id"]] = {"obs": msg.pop("obs", []), "actions": msg.get("actions", [])}
            self.episode_order.append(msg["id"])
            while len(self.episode_order) > 4:
                self.episodes.pop(self.episode_order.popleft(), None)
        if kind == "metrics":
            point = {"timestep": msg.get("timestep"), "time": msg.get("time"), **msg.get("values", {})}
            self.history.append(point)
            if self.history_file:
                self.history_file.parent.mkdir(parents=True, exist_ok=True)
                with self.history_file.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(point) + "\n")
        self.latest[f"{kind}:{msg.get('source')}"] = msg
        await self.broadcast(json.dumps(msg))

    async def broadcast(self, text: str) -> None:
        dead = []
        for ws in self.clients:
            try:
                await ws.send_str(text)
            except (ConnectionResetError, RuntimeError):
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)


async def publish_handler(request: web.Request) -> web.Response:
    try:
        msg = await request.json()
    except json.JSONDecodeError:
        return web.json_response({"ok": False, "error": "invalid json"}, status=400)
    if not isinstance(msg, dict) or "type" not in msg:
        return web.json_response({"ok": False, "error": "missing type"}, status=400)
    await request.app["hub"].publish(msg)
    return web.json_response({"ok": True})


async def ws_handler(request: web.Request) -> web.WebSocketResponse:
    hub: Hub = request.app["hub"]
    ws = web.WebSocketResponse(heartbeat=20)
    await ws.prepare(request)
    await ws.send_str(json.dumps({"type": "history", "points": list(hub.history)}))
    for msg in list(hub.latest.values()):
        await ws.send_str(json.dumps(msg))
    hub.clients.add(ws)
    try:
        async for m in ws:
            if m.type == WSMsgType.TEXT and m.data.startswith("{"):
                req = json.loads(m.data)
                if req.get("type") == "replay-frame":
                    ep = hub.episodes.get(req.get("episode"))
                    i = int(req.get("frame", 0))
                    if ep and 0 <= i < len(ep["obs"]):
                        msg = hub.brain.activations(ep["obs"][i], ep["actions"][i], {"frame": i, "episode": req["episode"]})
                        if msg:
                            await ws.send_str(json.dumps(msg))
            elif m.type == WSMsgType.TEXT and m.data == "clear-history":
                hub.history.clear()
                if hub.history_file and hub.history_file.exists():
                    hub.history_file.unlink()
                await hub.broadcast(json.dumps({"type": "history", "points": []}))
    finally:
        hub.clients.discard(ws)
    return ws


async def index(request: web.Request) -> web.FileResponse:
    return web.FileResponse(STATIC / "index.html")


def make_app(history_file: Path | None = HISTORY_FILE) -> web.Application:
    app = web.Application(client_max_size=16 * 1024 * 1024)
    app["hub"] = Hub(history_file)
    app.router.add_get("/", index)
    app.router.add_post("/api/publish", publish_handler)
    app.router.add_get("/ws", ws_handler)
    app.router.add_static("/static/", STATIC)
    return app


sys.path.insert(0, str(ROOT.parent / "src"))


def main():
    from mlbot import config

    p = argparse.ArgumentParser(description="Neural-network visualizer hub")
    p.add_argument("--host", default=config.VIZ_HOST)
    p.add_argument("--port", type=int, default=config.VIZ_PORT)
    args = p.parse_args()
    print(f"Dashboard: http://{args.host}:{args.port}   (overlay: http://{args.host}:{args.port}/?overlay=1)")
    web.run_app(make_app(), host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
