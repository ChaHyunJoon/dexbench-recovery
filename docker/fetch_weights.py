"""Download a pinned Hugging Face snapshot while the image is built.

    python fetch_weights.py <repo> --revision <commit> [--local-dir DIR] [--include PATTERN ...] [--as-main]

Without --local-dir the files go to the Hugging Face cache ($HF_HOME/hub), which is
where `from_pretrained("<repo>")` looks when HF_HUB_OFFLINE=1. Downloading by commit
does not write the cache's `refs/main`, so --as-main writes it: offline loading by
repo name resolves "main" through that file.

HF_TOKEN (a BuildKit secret in the Dockerfile) is used for gated repos. The token
is only used for the download and never stored in the image.
"""

from __future__ import annotations

import argparse
import os

from huggingface_hub import snapshot_download
from huggingface_hub.constants import HF_HUB_CACHE


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("repo")
    p.add_argument("--revision", required=True, help="full commit sha, so rebuilds get the same files")
    p.add_argument("--local-dir")
    p.add_argument("--include", nargs="*")
    p.add_argument("--as-main", action="store_true")
    a = p.parse_args()

    path = snapshot_download(
        a.repo,
        revision=a.revision,
        local_dir=a.local_dir,
        allow_patterns=a.include,
        token=os.environ.get("HF_TOKEN") or None,
    )
    if a.as_main:
        if a.local_dir:
            raise SystemExit("--as-main applies to the cache, not to --local-dir")
        refs = os.path.join(HF_HUB_CACHE, "models--" + a.repo.replace("/", "--"), "refs")
        os.makedirs(refs, exist_ok=True)
        with open(os.path.join(refs, "main"), "w", encoding="utf-8") as f:
            f.write(a.revision)
    size = sum(os.path.getsize(os.path.join(d, n)) for d, _, ns in os.walk(path) for n in ns)
    print(f"{a.repo}@{a.revision[:10]} -> {path} ({size / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
