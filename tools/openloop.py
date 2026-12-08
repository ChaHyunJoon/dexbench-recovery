"""Open-loop check of the deployed GR00T pipeline on DexBench training episodes.

Run inside the policy image, with no network and the dataset mounted read-only
(.github/workflows/openloop.yml does this on a CPU runner):

    python /work/tools/openloop.py --data /data --subsets db_l2,db_h1 --out /out

For sampled frames of RLWRLD/DexBench-datasets episodes it builds the observation
DexBench would send (62 joints in Manifold order, cameras by sensor name), passes it
through the wrapper's own adapter and the unchanged GR00T policy, and compares the
first 16 predicted actions with the 16 the dataset recorded. Each frame is predicted
once per setting, with the same noise seed. For a checkpoint that wants wrist cameras:

    wrist   the recorded wrist cameras (what the checkpoint was trained with)
    black   zeros, as image 0.1.0 sent on Manifold
    copy    the left head camera, as image 0.1.1 sends

For a checkpoint that uses only the head cameras (train/dexbench_head_config.py):

    head    the two recorded head cameras, exactly what Manifold sends

"hold" (repeat the current joint positions) is the do-nothing reference. If `wrist`
(or `head`) is not clearly better than `hold`, the pipeline or the model is broken.

--holdout-every N evaluates only the episodes train/prepare_data.py held out of
training (episode_index % N == N-1). --model points at another checkpoint directory
(its training/dexbench_config.py is used as the modality config).

The wrapper code is imported from the image (PYTHONPATH=/app), not from this
checkout, so what is checked is what Manifold ran.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time

import numpy as np

CAMS = {  # dataset video key -> DexBench sensor name given to the adapter
    "observation.images.camera_ego_left": "head_left",
    "observation.images.camera_ego_right": "head_right",
    "observation.images.camera_wrist_left": "wrist_left",
    "observation.images.camera_wrist_right": "wrist_right",
}
GROUPS = {  # Manifold index ranges reported separately
    "arms": np.r_[0:14],
    "hands": np.r_[16:56],
    "torso": np.r_[56:62],
    "neck": np.r_[14:16],
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def read_frame(path: str, ts: float, h: int, w: int) -> np.ndarray:
    """One RGB frame at time ts. -ss before -i decodes from the keyframe, so it is exact;
    the small offset picks the frame whose timestamp is ts rather than the next one."""
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{max(ts - 0.005, 0):.4f}", "-i", path,
         "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True,
    ).stdout
    if len(out) != h * w * 3:
        raise RuntimeError(f"{path} @ {ts:.3f}s: got {len(out)} bytes, expected {h * w * 3}")
    return np.frombuffer(out, np.uint8).reshape(h, w, 3)


class Subset:
    """One task folder of the dataset (LeRobot v3.0); only episodes whose files are on disk are used."""

    def __init__(self, root: str) -> None:
        import pandas as pd

        self.root = root
        self.info = json.load(open(os.path.join(root, "meta", "info.json")))
        self.fps = self.info["fps"]
        self.state_names = self.info["features"]["observation.joint_position"]["names"]
        self.action_names = self.info["features"]["action"]["names"]
        shape = self.info["features"]["observation.images.camera_ego_left"]["shape"]
        names = self.info["features"]["observation.images.camera_ego_left"].get("names") or []
        self.h, self.w = (shape[0], shape[1]) if names[:1] != ["channels"] else (shape[1], shape[2])
        ep_dir = os.path.join(root, "meta", "episodes")
        self.episodes = pd.concat(
            pd.read_parquet(os.path.join(d, f)) for d, _, fs in os.walk(ep_dir) for f in sorted(fs) if f.endswith(".parquet")
        ).sort_values("episode_index").reset_index(drop=True)
        tasks = pd.read_parquet(os.path.join(root, "meta", "tasks.parquet"))
        if "task" in tasks.columns:
            self.tasks = dict(zip(tasks["task_index"], tasks["task"]))
        else:  # v3.0 keeps the text as the index
            self.tasks = dict(zip(tasks["task_index"], tasks.index))

        # cameras whose videos were downloaded (the head-only training set has no wrist videos)
        self.cams = [k for k in CAMS if k in self.info["features"] and os.path.isdir(os.path.join(root, "videos", k))]

    def file(self, ep, kind: str, key: str | None = None) -> str:
        """Path of the data (kind="data") or video file holding episode `ep`."""
        prefix = "data" if kind == "data" else f"videos/{key}"
        idx = {p: int(ep[f"{prefix}/{p}"]) if f"{prefix}/{p}" in ep else 0 for p in ("chunk_index", "file_index")}
        pattern = self.info["data_path"] if kind == "data" else self.info["video_path"]
        return os.path.join(self.root, pattern.format(video_key=key, **idx))

    def pick(self, per_task: int, holdout_every: int = 0) -> list:
        """The first `per_task` episodes of each task whose files are on disk
        (only held-out ones when holdout_every > 0)."""
        out, seen = [], {}
        for _, ep in self.episodes.iterrows():
            if holdout_every and int(ep["episode_index"]) % holdout_every != holdout_every - 1:
                continue
            files = [self.file(ep, "data")] + [self.file(ep, "video", k) for k in self.cams]
            if not all(os.path.isfile(f) for f in files):
                continue
            task = ep["tasks"][0] if "tasks" in ep and len(ep["tasks"]) else str(ep["episode_index"])
            if seen.get(task, 0) < per_task:
                seen[task] = seen.get(task, 0) + 1
                out.append(ep)
        return out

    def load(self, ep) -> dict:
        import pandas as pd

        df = pd.read_parquet(self.file(ep, "data"), columns=["episode_index", "frame_index", "task_index",
                                            "observation.joint_position", "action"])
        df = df[df["episode_index"] == ep["episode_index"]].sort_values("frame_index")
        return {
            "state": np.stack(df["observation.joint_position"].to_numpy()).astype(np.float32),
            "action": np.stack(df["action"].to_numpy()).astype(np.float32),
            "instruction": self.tasks[int(df["task_index"].iloc[0])],
            "video": {k: (self.file(ep, "video", k), float(ep[f"videos/{k}/from_timestamp"])) for k in self.cams},
        }


def to_manifold(names: list[str]):
    from recovery import layout

    pos = {n: i for i, n in enumerate(names)}
    return np.array([pos[n] for n in layout.MANIFOLD_JOINT_NAMES])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--subsets", default="db_l2,db_h1")
    p.add_argument("--episodes-per-task", type=int, default=1)
    p.add_argument("--points", type=int, default=6, help="frames per episode, the first at t=0")
    p.add_argument("--budget-minutes", type=float, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--holdout-every", type=int, default=0, help="only episodes with index %% N == N-1")
    p.add_argument("--model", help="checkpoint directory (default: the image's GROOT_MODEL_PATH)")
    p.add_argument("--variants", default="auto", help="comma list of wrist,black,copy,head; auto = by checkpoint")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t_start = time.time()
    if a.model:  # before `import config`, which reads these
        os.environ["GROOT_MODEL_PATH"] = a.model
        os.environ["GROOT_MODALITY_CONFIG"] = os.path.join(a.model, "training", "dexbench_config.py")

    import torch

    import config
    from recovery.adapter import Gr00tAdapter, ModelSpec
    from recovery.base_policy import _load_gr00t

    # Episodes and frames first, so a data problem shows before the slow model load.
    jobs = []
    for name in a.subsets.split(","):
        sub = Subset(os.path.join(a.data, name))
        s_idx, a_idx = to_manifold(sub.state_names), to_manifold(sub.action_names)
        for ep in sub.pick(a.episodes_per_task, a.holdout_every):
            d = sub.load(ep)
            n = len(d["state"])
            ts = np.linspace(0, n - config.CHUNK_SIZE - 1, a.points).round().astype(int)
            log(f"{name} episode {int(ep['episode_index'])}: {n} frames, t={ts.tolist()}, {d['instruction']!r}")
            for k, t in enumerate(ts):
                jobs.append(dict(subset=name, episode=int(ep["episode_index"]), t=int(t), k=k, data=d, sub=sub,
                                 q=d["state"][t][s_idx], gt=d["action"][t:t + config.CHUNK_SIZE][:, a_idx]))
    if not jobs:
        raise SystemExit("no episodes to evaluate (files missing, or no held-out episodes)")
    jobs.sort(key=lambda j: (j["k"], j["subset"], j["episode"]))  # spread coverage if time runs out
    j = jobs[-1]
    for path, start in j["data"]["video"].values():
        read_frame(path, start + j["t"] / j["sub"].fps, j["sub"].h, j["sub"].w)
    log(f"{len(jobs)} frames to evaluate; video decoding works")

    if config.GROOT_DEVICE == "cpu":
        # The checkpoint's config turns FlashAttention 2 on, which needs CUDA. GR00T's
        # backbone falls back to sdpa when flash_attn cannot be imported, so hide it.
        import sys

        sys.modules["flash_attn"] = None
    log(f"loading GR00T on {config.GROOT_DEVICE} (threads={torch.get_num_threads()})")
    t0 = time.time()
    model = _load_gr00t()
    spec = ModelSpec.from_modality_config(model.get_modality_config())
    log(f"loaded in {time.time() - t0:.0f}s; cameras {spec.video_keys}, horizon {spec.action_horizon}")

    def adapter(camera_map, missing):
        return Gr00tAdapter(spec, camera_map=camera_map, missing_camera=missing,
                            image_shape=config.IMAGE_SHAPE, chunk_size=config.CHUNK_SIZE)

    real = {**config.GROOT_CAMERA_MAP, "camera_wrist_left": "wrist_left", "camera_wrist_right": "wrist_right"}
    makers = {
        "wrist": lambda: adapter(real, "black"),
        "black": lambda: adapter(config.GROOT_CAMERA_MAP, "black"),
        "copy": lambda: adapter(config.GROOT_CAMERA_MAP, "copy:head_left"),
        "head": lambda: adapter(config.GROOT_CAMERA_MAP, "black"),
    }
    wants_wrist = any(config.GROOT_CAMERA_MAP.get(k) is None for k in spec.video_keys)
    names = a.variants.split(",") if a.variants != "auto" else (["wrist", "black", "copy"] if wants_wrist else ["head"])
    have = set().union(*(set(CAMS[k] for k in j["sub"].cams) for j in jobs))
    if "wrist" in names and not {"wrist_left", "wrist_right"} <= have:
        log("wrist videos not downloaded: skipping the wrist setting")
        names.remove("wrist")
    if "head" in names and wants_wrist:
        raise SystemExit(f"setting 'head' needs a head-camera checkpoint; this one wants {spec.video_keys}")
    variants = {v: makers[v]() for v in names}
    for v, ad in variants.items():
        log(f"variant {v}: {ad.describe()['video']}")

    rows, results_path = [], os.path.join(a.out, "openloop.jsonl")
    open(results_path, "w").close()
    for i, j in enumerate(jobs):
        if (time.time() - t_start) / 60 > a.budget_minutes:
            log(f"budget reached after {i}/{len(jobs)} frames")
            break
        d, sub = j["data"], j["sub"]
        frame_t = j["t"] / sub.fps
        sensors = {CAMS[k]: read_frame(path, t0_ + frame_t, sub.h, sub.w) for k, (path, t0_) in d["video"].items()}
        if j["k"] == 0:
            try:
                from PIL import Image

                rows_img = [np.concatenate([sensors[a_], sensors[b_]], 1)
                            for a_, b_ in (("head_left", "head_right"), ("wrist_left", "wrist_right"))
                            if a_ in sensors and b_ in sensors]
                Image.fromarray(np.concatenate(rows_img, 0)).save(os.path.join(a.out, f"frames_{j['subset']}_ep{j['episode']}_t0.jpg"), quality=80)
            except Exception as exc:  # pictures are only for a human look
                log(f"frame picture skipped: {exc}")
        q, gt = j["q"], j["gt"]
        row = {"subset": j["subset"], "episode": j["episode"], "t": j["t"], "err": {}, "cos": {}, "sec": {}}
        targets = {"hold": np.repeat(q[None], config.CHUNK_SIZE, 0)}
        for v, ad in variants.items():
            torch.manual_seed(a.seed)
            np.random.seed(a.seed)
            t1 = time.time()
            action, _ = model.get_action(ad.to_model_obs(q, sensors, d["instruction"]))
            row["sec"][v] = round(time.time() - t1, 1)
            targets[v] = ad.to_chunk(action)
        move = gt[-1] - q
        for v, pred in targets.items():
            row["err"][v] = {g: float(np.abs(pred[:, idx] - gt[:, idx]).mean()) for g, idx in GROUPS.items()}
            if v != "hold":  # does the predicted motion point the same way as the recorded one?
                pm = pred[-1] - q
                row["cos"][v] = {g: float(pm[idx] @ move[idx] / (np.linalg.norm(pm[idx]) * np.linalg.norm(move[idx]) + 1e-9))
                                 for g in ("arms", "hands") for idx in [GROUPS[g]]}
        rows.append(row)
        with open(results_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        log(f"{i + 1}/{len(jobs)} {j['subset']} ep{j['episode']} t={j['t']}: "
            + "  ".join(f"{v} arms {row['err'][v]['arms']:.3f} hands {row['err'][v]['hands']:.3f}" for v in targets)
            + f"  ({sum(row['sec'].values()):.0f}s)")

    write_summary(rows, a.out, ["hold"] + list(variants))


def write_summary(rows: list[dict], out: str, settings: list[str]) -> None:
    """Mean absolute error (rad) over the 16-step chunk, per joint group, and how well the
    predicted motion lines up with the recorded one (cosine of the 16-step displacement)."""
    if not rows:
        log("no frames evaluated")
        return
    lines = [f"Open-loop: {len(rows)} frames, mean |pred - recorded| in rad over 16 steps (lower is better); "
             "cos = direction of predicted vs recorded 16-step motion (1 = same, 0 = unrelated)", ""]
    for subset in sorted({r["subset"] for r in rows}) + ["all"]:
        rs = [r for r in rows if subset in ("all", r["subset"])]
        lines += [f"### {subset} ({len(rs)} frames)", "",
                  "| setting | arms | hands | torso | neck | cos arms | cos hands |", "|---|---|---|---|---|---|---|"]
        for v in settings:
            e = {g: np.mean([r["err"][v][g] for r in rs]) for g in GROUPS}
            c = {g: np.mean([r["cos"][v][g] for r in rs]) if v != "hold" else float("nan") for g in ("arms", "hands")}
            lines.append(f"| {v} | {e['arms']:.4f} | {e['hands']:.4f} | {e['torso']:.4f} | {e['neck']:.4f} "
                         f"| {c['arms']:.2f} | {c['hands']:.2f} |")
        lines.append("")
    secs = [s for r in rows for s in r["sec"].values()]
    lines.append(f"seconds per GR00T call on this machine: median {np.median(secs):.1f}")
    text = "\n".join(lines)
    open(os.path.join(out, "summary.md"), "w").write(text + "\n")
    print(text, flush=True)


if __name__ == "__main__":
    main()
