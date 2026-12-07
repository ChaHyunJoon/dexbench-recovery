"""Compare the baseline run with the recovery run.

    python tools/compare_runs.py results/<baseline_run_id> results/<recovery_run_id>

Reads what tools/fetch_run.py saved. Reports:

1. success per task and overall, for each run;
2. a paired comparison on the same benchmark episodes (episode_idx), with an exact
   McNemar test on the episodes where the two runs disagree;
3. detector and recovery statistics. In the baseline the detector ran in shadow
   mode, so "fired" there means "would have fired": the share of those episodes
   that failed is how well the detector predicts failure.

Wrapper events are matched to Manifold episodes by instruction and start time
(the policy does not see Manifold's episode index). The match rate is printed;
the recovery statistics only cover matched episodes.
Standard library only.
"""

from __future__ import annotations

import json
import math
import os
import sys
from collections import defaultdict

MATCH_WINDOW_S = 180.0  # max gap between Manifold's episode start and our episode_start event
PROBE = "probe"


def load_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_run(d: str) -> dict:
    with open(os.path.join(d, "run.json"), encoding="utf-8") as f:
        run = json.load(f)
    run["episodes"] = load_jsonl(os.path.join(d, "episodes.jsonl"))
    run["events"] = load_jsonl(os.path.join(d, "events.jsonl"))
    return run


def wrapper_episodes(events: list[dict]) -> list[dict]:
    """Group events into episodes, keyed by (shard, episode)."""
    eps: dict[tuple, dict] = {}
    for ev in events:
        key = (ev.get("shard"), ev.get("episode"))
        if ev.get("event") == "episode_start" and ev.get("instruction") != PROBE:
            eps[key] = {"t": ev["t"], "instruction": ev.get("instruction"), "detect": [], "recover": [], "end": None}
    for ev in events:
        ep = eps.get((ev.get("shard"), ev.get("episode")))
        if ep is None:
            continue
        if ev.get("event") == "detect":
            ep["detect"].append(ev.get("failure"))
        elif ev.get("event") == "recovery_start":
            ep["recover"].append(ev.get("routine"))
        elif ev.get("event") == "episode_end":
            ep["end"] = ev
    return sorted(eps.values(), key=lambda e: e["t"])


def match(episodes: list[dict], weps: list[dict]) -> dict[int, dict]:
    """episode_idx -> wrapper episode, nearest start time, same instruction preferred."""
    out, used = {}, set()
    for e in sorted(episodes, key=lambda e: e["started_at"]):
        best, best_gap = None, MATCH_WINDOW_S
        same = [i for i, w in enumerate(weps) if i not in used and w["instruction"] == e["task_name"]]
        pool = same or [i for i in range(len(weps)) if i not in used]
        for i in pool:
            gap = abs(weps[i]["t"] - e["started_at"])
            if gap < best_gap:
                best, best_gap = i, gap
        if best is not None:
            used.add(best)
            out[e["episode_idx"]] = weps[best]
    return out


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def rate(xs: list[bool]) -> str:
    return f"{100 * sum(xs) / len(xs):5.1f}% ({sum(xs)}/{len(xs)})" if xs else "   -  "


def short(task: str, n: int = 60) -> str:
    return task if len(task) <= n else task[: n - 3] + "..."


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    base, rec = load_run(sys.argv[1]), load_run(sys.argv[2])
    for r, name in ((base, "baseline"), (rec, "recovery")):
        r["name"] = name
        r["by_idx"] = {e["episode_idx"]: e for e in r["episodes"]}
        r["matched"] = match(r["episodes"], wrapper_episodes(r["events"]))
        modes = {ev.get("recovery") for ev in r["events"] if ev.get("event") == "startup"}
        print(f"{name:9s} {r['policy_slug']}:{r['policy_version']} x {r['benchmark_slug']}:{r['benchmark_version']}"
              f"  status={r['status']}  episodes={len(r['episodes'])}  wrapper RECOVERY={modes or '?'}"
              f"  events matched to {len(r['matched'])}/{len(r['episodes'])} episodes")
    if base["benchmark_version"] != rec["benchmark_version"]:
        print("WARNING: different benchmark versions; the paired comparison is not valid")

    print("\n## 1. Success per task")
    tasks = sorted({e["task_name"] for r in (base, rec) for e in r["episodes"]})
    print(f"{'task':62s} {'baseline':>16s} {'recovery':>16s}")
    for t in tasks:
        print(f"{short(t):62s} {rate([e['success'] for e in base['episodes'] if e['task_name'] == t]):>16s} "
              f"{rate([e['success'] for e in rec['episodes'] if e['task_name'] == t]):>16s}")
    print(f"{'ALL':62s} {rate([e['success'] for e in base['episodes']]):>16s} "
          f"{rate([e['success'] for e in rec['episodes']]):>16s}")

    print("\n## 2. Paired on the same episodes")
    common = sorted(set(base["by_idx"]) & set(rec["by_idx"]))
    b = sum(1 for i in common if base["by_idx"][i]["success"] and not rec["by_idx"][i]["success"])
    c = sum(1 for i in common if not base["by_idx"][i]["success"] and rec["by_idx"][i]["success"])
    both = sum(1 for i in common if base["by_idx"][i]["success"] and rec["by_idx"][i]["success"])
    print(f"episodes in both runs: {len(common)}; both succeed: {both}; "
          f"only baseline: {b}; only recovery: {c}; exact McNemar p = {mcnemar_exact(b, c):.3f}")
    print("(p < 0.05 means the difference is unlikely to be chance. With 80 episodes only large effects reach it.)")

    print("\n## 3. Detector and recovery")
    for r in (base, rec):
        fired = [i for i, w in r["matched"].items() if w["detect"]]
        quiet = [i for i, w in r["matched"].items() if not w["detect"]]
        types = defaultdict(int)
        routines = defaultdict(int)
        for w in r["matched"].values():
            for f in w["detect"]:
                types[f] += 1
            for x in w["recover"]:
                routines[x] += 1
        verb = "would have fired (shadow)" if r is base else "fired"
        print(f"\n{r['name']}: detector {verb} in {len(fired)}/{len(r['matched'])} matched episodes; "
              f"detections by type {dict(types)}; recoveries started {dict(routines)}")
        print(f"  success when it fired:     {rate([r['by_idx'][i]['success'] for i in fired])}")
        print(f"  success when it was quiet: {rate([r['by_idx'][i]['success'] for i in quiet])}")
        if r is base and r["matched"]:
            failed = [i for i in r["matched"] if not r["by_idx"][i]["success"]]
            caught = [i for i in failed if r["matched"][i]["detect"]]
            print(f"  failures the detector flagged (recall): {rate([True] * len(caught) + [False] * (len(failed) - len(caught)))}")

    # Did recovery help on the episodes where the baseline detector predicted failure?
    flagged = [i for i in common if i in base["matched"] and base["matched"][i]["detect"]]
    if flagged:
        print(f"\nOn the {len(flagged)} episodes the baseline detector flagged: "
              f"baseline {rate([base['by_idx'][i]['success'] for i in flagged])}, "
              f"recovery {rate([rec['by_idx'][i]['success'] for i in flagged])}")


if __name__ == "__main__":
    main()
