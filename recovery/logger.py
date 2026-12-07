"""Event log: one JSON object per event, shared by all shards of the process.

Each event records a startup, an episode start or end, a detection, or a recovery
start or end. It is written to two places:

- `logs/events-*.jsonl`, for local runs;
- stdout, as `RECOVERY_EVENT {json}`. Inside a Manifold container the file is lost
  when the run ends, but stdout is kept as the policy's log stream, so
  `tools/fetch_run.py` reads the events back with `manifold run logs search`.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time

STDOUT_PREFIX = "RECOVERY_EVENT "


class EventLog:
    def __init__(self, log_dir: str, echo: bool = True) -> None:
        os.makedirs(log_dir, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.path = os.path.join(log_dir, f"events-{stamp}.jsonl")
        self.echo = echo
        self._lock = threading.Lock()

    def write(self, **event) -> None:
        event.setdefault("t", round(time.time(), 3))
        line = json.dumps(event, ensure_ascii=False, default=str)
        with self._lock:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
            if self.echo:
                sys.stdout.write(STDOUT_PREFIX + line + "\n")
                sys.stdout.flush()
