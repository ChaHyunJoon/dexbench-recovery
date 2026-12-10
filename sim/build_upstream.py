#!/usr/bin/env python3
"""Run DexBench's docker/build.py unchanged, but drop one line from the build context's Dockerfile.

`RUN chmod 777 -R /isaac-sim/kit/` rewrites the permissions of every file under /isaac-sim/kit, so the
overlay store copies the whole tree (most of Isaac Sim) into a new layer. On a GitHub runner that
doubling runs the disk out. Upstream runs the image as root (the Dockerfile ends on USER root and
sim/Dockerfile.runpod keeps it), so the chmod buys nothing here.

build.py refuses a dirty checkout, so the edit is made in the temporary context it builds from
(a `git archive` of the pinned commits), right before its `docker build` call. Everything else,
including the provenance build args, is build.py's own.

Usage (from the DexBench checkout): python3 /path/to/build_upstream.py --tag dexbench_arena:external
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

DROP = "RUN chmod 777 -R /isaac-sim/kit/\n"

sys.path.insert(0, str(Path.cwd() / "docker"))
import build  # noqa: E402  (DexBench docker/build.py)

_run = subprocess.run


def run(command, *args, **kwargs):
    if list(command[:2]) == ["docker", "build"]:
        dockerfile = Path(kwargs["cwd"]) / build.vr.EXTERNAL_DOCKERFILE
        text = dockerfile.read_text()
        if text.count(DROP) != 1:
            sys.exit(f"build_upstream: expected exactly one {DROP.strip()!r} in {dockerfile}")
        dockerfile.write_text(text.replace(DROP, ""))
        print(f"build_upstream: dropped {DROP.strip()!r}", flush=True)
    return _run(command, *args, **kwargs)


build.subprocess.run = run
sys.argv[0] = "docker/build.py"
sys.exit(build.main())
