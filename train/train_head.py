"""GR00T's own launch_finetune.py, with one change: the starting checkpoint's statistics stay.

    python train/train_head.py --base-model-path /opt/models/groot --dataset-path A:B:C \
        --embodiment-tag NEW_EMBODIMENT --modality-config-path train/dexbench_head_config.py ...

Takes exactly launch_finetune.py's arguments (gr00t/configs/finetune_config.py).

Why the change: launch_finetune.py always renormalizes state and action with statistics
recomputed from the new data (data.override_pretraining_statistics=True). Training here
continues from the CSI-Dex checkpoint, whose action head learned the normalization of
the full 15-task multitask set; four task folders give other q01/q99 values, which would
shift every input and target the head was trained on. So the checkpoint's statistics
are kept (KEEP_CKPT_STATS=0 restores GR00T's behavior). The processor saved with the
new checkpoint then carries those same statistics.

TRAIN_HEAD_DRY_RUN=N (N samples, e.g. 2) runs no training. It builds GR00T's own training
pipeline (model from the checkpoint, processor, dataset, collator), collates N samples,
does one forward and backward pass and reports what would be trained. The training
arguments force bf16/tf32, so this is how the pipeline is checked on a CPU runner.

GR00T source: /opt/gr00t in the policy image (GR00T_ROOT to override).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import runpy
import sys
import time

GR00T_ROOT = Path(os.environ.get("GR00T_ROOT", "/opt/gr00t"))
KEEP_STATS = os.environ.get("KEEP_CKPT_STATS", "1") == "1"
DRY_RUN = int(os.environ.get("TRAIN_HEAD_DRY_RUN", "0") or 0)


def log(msg: str) -> None:
    print(f"[train_head {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def dry_run(config, n: int) -> None:
    import numpy as np
    import torch

    import gr00t.experiment.experiment as exp

    exp.setup_logging()
    exp.set_seed(config.data.seed)
    config.validate()
    out = Path(config.training.output_dir)
    save_cfg_dir = out / "experiment_cfg"
    save_cfg_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    pipeline = exp.MODEL_REGISTRY.get(type(config.model))(config, save_cfg_dir)
    pipeline.setup()
    model = pipeline.return_model()
    train_dataset, _ = pipeline.return_dataset()
    collator = pipeline.return_collator()
    processor = pipeline.return_processor()
    log(f"pipeline built in {time.time() - t0:.0f}s")

    tag = config.data.datasets[0].embodiment_tag
    mc = processor.modality_configs[tag]
    report = {
        "cameras": list(mc["video"].modality_keys),
        "state": list(mc["state"].modality_keys),
        "action": list(mc["action"].modality_keys),
        "action_horizon": len(mc["action"].delta_indices),
    }

    total = sum(p.numel() for p in model.parameters())
    trainable = {}
    for name, p in model.named_parameters():
        if p.requires_grad:
            top = ".".join(name.split(".")[:2])
            trainable[top] = trainable.get(top, 0) + p.numel()
    report["params_total"] = total
    report["params_trainable"] = sum(trainable.values())
    report["trainable_by_module"] = dict(sorted(trainable.items(), key=lambda kv: -kv[1])[:12])

    t0 = time.time()
    it = iter(train_dataset)
    samples = [next(it) for _ in range(n)]
    log(f"{n} samples in {time.time() - t0:.0f}s; sample keys {sorted(samples[0])}")
    batch = collator(samples)
    report["batch"] = {k: (list(v.shape), str(v.dtype)) for k, v in batch["inputs"].items() if hasattr(v, "shape")}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).train()
    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch["inputs"].items()}
    t0 = time.time()
    with torch.autocast(device, dtype=torch.bfloat16):
        loss = model(inputs=inputs)["loss"]
    loss.backward()
    with_grad = {".".join(n_.split(".")[:2]) for n_, p in model.named_parameters() if p.grad is not None}
    report["loss"] = float(loss.detach().float())
    report["forward_backward_s"] = round(time.time() - t0, 1)
    report["modules_with_grad"] = sorted(with_grad)

    # The statistics the new checkpoint will ship (processor.save_pretrained is what training saves).
    processor.save_pretrained(out / "processor")
    tag_value = getattr(tag, "value", tag)
    saved = json.loads((out / "processor" / "statistics.json").read_text())[tag_value]
    start = json.loads((Path(config.training.start_from_checkpoint) / "statistics.json").read_text())[tag_value]
    diffs = [f"{m}/{g}/{k}" for m in start for g in start[m] for k in start[m][g]
             if not np.allclose(np.asarray(start[m][g][k], float), np.asarray(saved.get(m, {}).get(g, {}).get(k, np.nan), float))]
    report["stats_equal_checkpoint"] = not diffs if KEEP_STATS else f"{len(diffs)} entries differ (KEEP_CKPT_STATS=0)"
    if diffs:
        report["stats_differ"] = diffs[:10]
    report["ok"] = (bool(np.isfinite(report["loss"])) and report["params_trainable"] > 0 and bool(with_grad)
                    and (report["stats_equal_checkpoint"] is True or not KEEP_STATS))
    (out / "dry_run.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    if not report["ok"]:
        sys.exit("dry run failed")
    log("dry run passed")


def main() -> None:
    os.environ.setdefault("ACTION_HORIZON", "32")
    try:
        import torch

        if not torch.cuda.is_available():
            # The checkpoint config turns FlashAttention 2 on, which needs CUDA; GR00T's
            # backbone falls back to sdpa when flash_attn cannot be imported.
            sys.modules["flash_attn"] = None
    except ImportError:
        pass

    import gr00t.experiment.experiment as exp

    original_run = exp.run

    def run(config):
        if KEEP_STATS:
            config.data.override_pretraining_statistics = False
            log("keeping the starting checkpoint's normalization statistics")
        log(f"start from {config.training.start_from_checkpoint}; tune llm={config.model.tune_llm} "
            f"visual={config.model.tune_visual} projector={config.model.tune_projector} "
            f"dit={config.model.tune_diffusion_model}")
        if DRY_RUN:
            return dry_run(config, DRY_RUN)
        return original_run(config)

    exp.run = run  # launch_finetune.py does `from gr00t.experiment.experiment import run` when it starts
    script = GR00T_ROOT / "gr00t" / "experiment" / "launch_finetune.py"
    sys.argv = [str(script)] + sys.argv[1:]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
