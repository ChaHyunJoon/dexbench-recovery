"""GR00T's ZMQ policy server for the head-camera checkpoint, as DexBench's gr00t client expects it.

Run in the Isaac-GR00T 708617f environment (the commit the checkpoint was trained with):

    python sim/groot_server.py --model-path <ckpt> --modality <contract>/head_modality.py --port 5810

It is gr00t.eval.run_gr00t_server's model path, plus registering the checkpoint's modality file first, as
recovery/base_policy.py does (GR00T allows one NEW_EMBODIMENT registration per process). The server takes
no token: it listens on 127.0.0.1 inside the pod only.
"""

from __future__ import annotations

import argparse
import runpy
import time

p = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
p.add_argument("--model-path", required=True)
p.add_argument("--modality", required=True)
p.add_argument("--host", default="127.0.0.1")
p.add_argument("--port", type=int, default=5810)
p.add_argument("--device", default="cuda")
a = p.parse_args()

runpy.run_path(a.modality)

from gr00t.data.embodiment_tags import EmbodimentTag  # noqa: E402
from gr00t.policy.gr00t_policy import Gr00tPolicy  # noqa: E402
from gr00t.policy.server_client import PolicyServer  # noqa: E402

t0 = time.time()
policy = Gr00tPolicy(embodiment_tag=EmbodimentTag.resolve("new_embodiment"), model_path=a.model_path,
                     device=a.device, strict=True)
print(f"groot_server: loaded {a.model_path} in {time.time() - t0:.0f} s", flush=True)
try:
    import torch

    print(f"groot_server: GPU memory after load {torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)
except Exception:  # noqa: BLE001
    pass

with PolicyServer(policy=policy, host=a.host, port=a.port) as server:
    # PolicyServer announces itself with an unflushed print, which a redirected stdout holds back: say it here.
    print(f"groot_server: Server ready on {a.host}:{a.port}", flush=True)
    server.run()
