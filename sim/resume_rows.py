#!/usr/bin/env python3
"""Episode-level resume for one task's shard after a simulator crash.

    resume_rows.py plan  <shard I/N> <full run dir> [attempt dir ...]  -> the --slices JSON still to run, or DONE
    resume_rows.py tally <task> <shard I/N> <full run dir> [attempt dir ...]

<full run dir> is a ``run_benchmark_cell.py --prepare_only`` run of the whole cell at the version: its
run_manifest.json lists every Run's kept frozen rows, which --shard and --slices index. Each attempt dir is a
run of some slice of them (run_manifest.json ``row_indices``) whose arena/<run>/episode_results*.jsonl count
``replay_source_record_index`` within that slice.

As DexBench's own eval launcher does (eval_launch/acceptance.py, charged_rows), a row that finished in any attempt
counts once (the first), and an attempt that crashed is charged the first row it did not finish in the Run it was
running, as a failure, so a crash that only some episodes trigger cannot be retried away. Everything else in the
shard that has not run is what ``plan`` returns, one contiguous slice per Run.
"""

from __future__ import annotations

import glob
import json
import os
import sys


def load(path):
    with open(path) as f:
        return json.load(f)


def shard_rows(full_dir, shard):
    index, parts = (int(x) for x in shard.split("/"))
    kept = load(os.path.join(full_dir, "run_manifest.json"))["row_indices"]
    return kept, {run: rows[len(rows) * index // parts: len(rows) * (index + 1) // parts] for run, rows in kept.items()}


def attempt_rows(attempt):
    """(finished {(run, frozen row): success}, charged {(run, frozen row)}) of one attempt."""
    selection = load(os.path.join(attempt, "run_manifest.json"))["row_indices"]
    finished, newest = {}, {}
    for run, rows in selection.items():
        for path in sorted(glob.glob(os.path.join(attempt, "arena", run, "episode_results*.jsonl"))):
            newest[run] = max(newest.get(run, 0), os.path.getmtime(path))
            for line in open(path):
                if not line.strip():
                    continue
                record = json.loads(line)
                i = record.get("replay_source_record_index")
                if type(i) is int and 0 <= i < len(rows) and record.get("success") is not None \
                        and type(record.get("episode_length")) is int:
                    finished.setdefault((run, rows[i]), bool(record["success"]))
    complete = os.path.exists(os.path.join(attempt, ".complete"))
    charged = set()
    unfinished = {run: [r for r in rows if (run, r) not in finished] for run, rows in selection.items()}
    running = [run for run in newest if unfinished[run]]
    if not complete and running:
        run = max(running, key=newest.get)
        charged.add((run, unfinished[run][0]))
    return finished, charged


def merge(attempts):
    finished, charged = {}, set()
    for attempt in attempts:
        f, c = attempt_rows(attempt)
        for key, ok in f.items():
            finished.setdefault(key, ok)
        charged |= c
    return finished, charged - set(finished)


def main(argv):
    if argv[0] == "plan":
        shard, full, attempts = argv[1], argv[2], argv[3:]
        kept, target = shard_rows(full, shard)
        finished, charged = merge(attempts)
        slices = {}
        for run, rows in target.items():
            left = [kept[run].index(r) for r in rows if (run, r) not in finished and (run, r) not in charged]
            if left:
                end = left[0]
                while end + 1 in left:
                    end += 1
                slices[run] = [left[0], end + 1]
        print(json.dumps(slices) if slices else "DONE")
        return 0
    if argv[0] == "tally":
        task, shard, full, attempts = argv[1], argv[2], argv[3], argv[4:]
        _, target = shard_rows(full, shard)
        rows = {(run, r) for run, rs in target.items() for r in rs}
        finished, charged = merge(attempts)
        finished = {k: v for k, v in finished.items() if k in rows}
        charged &= rows
        k, n = sum(finished.values()), len(rows)
        missing = n - len(finished) - len(charged)
        print(f"{task}: {k}/{n} successes ({100 * k / max(n, 1):.1f}%); {len(finished)} ran, "
              f"{len(charged)} crashed (counted as failures), {missing} not run, {len(attempts)} attempts")
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
