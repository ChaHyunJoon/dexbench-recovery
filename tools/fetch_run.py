"""Download a Manifold run's episode results and the wrapper's events. Free: no run is started.

    py -3.15 tools\\fetch_run.py <run_id> [--out results]

Writes results/<run_id>/run.json, episodes.jsonl and events.jsonl. Events are
the `RECOVERY_EVENT {...}` lines that recovery/logger.py prints to the policy
container's stdout, found with the same search that `manifold run logs search` uses.

This runs on the Python that has the manifold CLI installed (py -3.15 here),
because it uses the CLI's own client and stored login. It relies on internals of
manifold-cli 0.0.50; if the CLI changes, `manifold run get <id> --episodes` and
`manifold run logs search <id> RECOVERY_EVENT` give the same data as text.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from uuid import UUID

PREFIX = "RECOVERY_EVENT "


def _retry(call, attempts: int = 4):
    for i in range(attempts):
        try:
            return call()
        except Exception as exc:  # httpx timeouts from a busy log index
            if i == attempts - 1:
                raise
            print(f"  retrying after {type(exc).__name__}...")
            time.sleep(5 * (i + 1))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("run_id", type=UUID)
    p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"))
    a = p.parse_args()

    from manifold_cli.dependencies import build_dependencies
    from manifold_cli.models.pagination import SortOrder

    runs = build_dependencies().run_service
    out = os.path.join(a.out, str(a.run_id))
    os.makedirs(out, exist_ok=True)

    run = runs.get(a.run_id)
    with open(os.path.join(out, "run.json"), "w", encoding="utf-8") as f:
        f.write(run.model_dump_json(indent=1, exclude={"organization_id", "started_by", "canceled_by"}))

    episodes = runs.episodes(a.run_id)
    with open(os.path.join(out, "episodes.jsonl"), "w", encoding="utf-8") as f:
        for e in sorted(episodes, key=lambda e: e.episode_idx):
            f.write(json.dumps({"episode_idx": e.episode_idx, "task_name": e.task_name, "success": e.success,
                                "steps": e.steps, "elapsed_sec": e.elapsed_sec,
                                "started_at": e.started_at.timestamp(), "ended_at": e.ended_at.timestamp()}) + "\n")

    # Search only the policy side: the simulator's streams are huge and make a
    # run-wide search time out.
    policy_assignments = sorted({s.assignment_id for s in runs.log_streams(a.run_id) if str(s.side) == "policy"})
    events, seen = [], set()
    for assignment in policy_assignments:
        cursor = None
        while True:
            page = _retry(lambda: runs.search_log(
                a.run_id, pattern=PREFIX.strip(), assignment_id=assignment, context_lines=0,
                since=None, until=None, order=SortOrder.ASC, cursor=cursor))
            for m in page.items:
                key = (m.assignment_id, m.worker_index, m.source, m.seq)
                line = next((l for l in m.lines if l.seq == m.seq), None)
                if key in seen or line is None or PREFIX not in line.text:
                    continue
                seen.add(key)
                try:
                    events.append(json.loads(line.text.split(PREFIX, 1)[1]))
                except json.JSONDecodeError:
                    pass  # a line cut by the log collector
            cursor = page.next_cursor
            if not cursor or not page.items:
                break
    with open(os.path.join(out, "events.jsonl"), "w", encoding="utf-8") as f:
        for ev in sorted(events, key=lambda ev: ev.get("t", 0)):
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")

    print(f"{run.policy_slug}:{run.policy_version} x {run.benchmark_slug}:{run.benchmark_version}  "
          f"status={run.status}  episodes={len(episodes)}  events={len(events)}  "
          f"charge_cents={getattr(run, 'charge_cents', None)}  -> {out}")


if __name__ == "__main__":
    main()
