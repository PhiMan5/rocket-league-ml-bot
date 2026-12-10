"""Fire-and-forget publisher that sends snapshots to the visualizer hub.

Sending happens on a background thread and never blocks training or the bot.
If the hub is not running, messages are dropped quietly.
"""

from __future__ import annotations

import json
import queue
import threading
import time
import urllib.error
import urllib.request

from . import config


class VizPublisher:
    def __init__(self, url: str = config.VIZ_URL, max_queue: int = 32, enabled: bool = True):
        self.url = url.rstrip("/") + "/api/publish"
        self.enabled = enabled
        self._q: queue.Queue = queue.Queue(maxsize=max_queue)
        self._warned_at = 0.0
        self.sent = 0
        if enabled:
            threading.Thread(target=self._run, daemon=True, name="viz-publisher").start()

    def publish(self, message: dict) -> None:
        if not self.enabled:
            return
        try:
            self._q.put_nowait(message)
        except queue.Full:  # hub is slow or down: drop the oldest message
            try:
                self._q.get_nowait()
                self._q.put_nowait(message)
            except (queue.Empty, queue.Full):
                pass

    def _run(self) -> None:
        while True:
            msg = self._q.get()
            data = json.dumps(msg, separators=(",", ":")).encode()
            req = urllib.request.Request(self.url, data=data, headers={"Content-Type": "application/json"})
            try:
                urllib.request.urlopen(req, timeout=2).read()
                self.sent += 1
            except (urllib.error.URLError, OSError):
                now = time.time()
                if now - self._warned_at > 60:
                    self._warned_at = now
                    print(f"[viz] hub not reachable at {self.url} (start it with: python -m viz.server)")

    def flush(self, timeout: float = 5.0) -> None:
        end = time.time() + timeout
        while not self._q.empty() and time.time() < end:
            time.sleep(0.05)
        time.sleep(0.1)
