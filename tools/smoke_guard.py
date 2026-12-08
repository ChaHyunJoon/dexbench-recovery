"""Cancel a Manifold run once it has done enough for a smoke test.

    py -3.15 tools\\smoke_guard.py <run_id> [--episodes 2] [--running-minutes 30] [--watch-hours 6]

Cancels when `completed_episodes` reaches --episodes, or when the run has been
`running` for --running-minutes in total. It does not stop at `failed`: a failed run
cannot be canceled (the API answers 409), yet it can be requeued and then run every
episode. That happened to run 7c2e4434 and cost $30.17. So it keeps watching until the
run is `canceled` or `completed`, or --watch-hours pass.

Uses the manifold CLI's own client and stored login, like fetch_run.py.
"""

from __future__ import annotations

import argparse
import datetime as dt
import time
from uuid import UUID

ACTIVE = {"queued", "dispatched", "preparing", "starting", "running"}


def log(msg: str) -> None:
    print(f"[{dt.datetime.now(dt.timezone.utc):%H:%M:%S}Z] {msg}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("run_id", type=UUID)
    p.add_argument("--episodes", type=int, default=2)
    p.add_argument("--running-minutes", type=float, default=30)
    p.add_argument("--watch-hours", type=float, default=6)
    p.add_argument("--interval", type=float, default=15)
    a = p.parse_args()

    from manifold_cli.dependencies import build_dependencies

    runs = build_dependencies().run_service
    deadline = time.time() + a.watch_hours * 3600
    running_s, last, last_seen = 0.0, None, None
    while time.time() < deadline:
        try:
            run = runs.get(a.run_id)
        except Exception as exc:  # network hiccup: try again next round
            log(f"get failed: {type(exc).__name__}: {exc}")
            time.sleep(a.interval)
            continue
        status, done = str(run.status), int(run.completed_episodes or 0)
        now = time.time()
        if status == "running" and last_seen is not None:
            running_s += now - last_seen
        last_seen = now
        if (status, done) != last:
            log(f"status={status} completed={done}/{run.episodes} running={running_s / 60:.1f}min")
            last = (status, done)
        if status in ("canceled", "completed"):
            log(f"terminal: {status}; charge_cents={getattr(run, 'charge_cents', None)}")
            return
        if status in ACTIVE and (done >= a.episodes or running_s >= a.running_minutes * 60):
            why = f"{done} episodes done" if done >= a.episodes else f"running {running_s / 60:.1f} min"
            try:
                runs.cancel(a.run_id)
                log(f"cancel sent ({why})")
            except Exception as exc:
                log(f"cancel failed: {type(exc).__name__}: {exc}")
        time.sleep(a.interval)
    log("watch window over without a terminal canceled/completed status; check the run by hand")


if __name__ == "__main__":
    main()
