# Design: GR00T + failure-recovery wrapper on Manifold

Status: image built (0.1.0, 0.1.1); run 1 (0.1.0-base) completed 0/80; open-loop check confirms the pipeline and blames the missing wrist cameras, see R1.
Written 2026-12-07. Read sections 7 and 8 before spending credits.

## 1. Goal

Measure whether a recovery layer around an **unchanged** GR00T N1.7 DexBench policy
raises success on DexBench Lite (4 tasks, 80 episodes), against the same GR00T
without the layer. GR00T's weights and inference code are never modified. Only
its inputs and outputs are converted, and its actions are sometimes replaced by
recovery motions.

## 2. Where things run

```
Your PC (Windows, VS Code)         GitHub Actions (free)             Manifold cloud (credits)
──────────────────────────         ─────────────────────             ────────────────────────
edit code                          docker build (x86_64 Linux)       pulls the image
tests/test_local.py  (no GPU)  ─▶  tools/selfcheck.py (CPU)      ─▶  runs it on a GPU, port 8000
manifold policy init / run         push ghcr.io/<you>/...:-base/-rec simulator sends obs, gets actions
tools/fetch_run.py, compare_runs                                     stdout kept as policy logs
```

No WSL, Docker Desktop or local GPU work is needed. Docker Desktop on Windows would
itself run a Linux VM (WSL2 or Hyper-V), so building locally would not save
memory. GitHub's runner builds the image instead.

## 3. One predict call

```
Manifold obs ── joint_pos (62, Manifold order), head_left, head_right (360x640 RGB), instruction
   │
   ▼ recovery/policy.py  RecoveryPolicy.predict
   1. record q in history; on the first call of an episode log episode_start (with q0)
   2. a recovery routine is running?  → its next chunk
   3. detector.check(history, last commanded target)
        RECOVERY=1: a detection starts a routine (library.py → routines.py)
        RECOVERY=0: shadow mode. Log the detection, change nothing
   4. otherwise the base policy:
        recovery/base_policy.py Gr00tPolicy
          adapter.to_model_obs  → {"video", "state", "language"}, B=T=1
          gr00t.policy.Gr00tPolicy.get_action   (unchanged, GPU, one lock)
          adapter.to_chunk      → (16, 62) absolute targets, Manifold order
   ▼
Action chunk (16 × 62); Manifold runs EXECUTION_STEPS=16 of them, then calls again
```

## 4. Interfaces

### 4.1 Container contract (from Bifrost's containerize-policy skill)

| Requirement | How it is met |
|---|---|
| Listen on `0.0.0.0:8000` within 10 min | `MANIFOLD_SERVER_URL=tcp:0.0.0.0:8000`; `serve.py` → `manifold.serve` (same server as `launch_server`) |
| `bash` present (readiness probe) | installed in the image |
| `PYTHONUNBUFFERED=1` | set |
| No network at load; no runtime credentials | weights baked in; `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` |
| Don't bake into `/opt/manifold/cache` (host mount) | `HF_HOME=/opt/hf`, checkpoint in `/opt/models/groot` |
| linux/amd64 | built on GitHub's x86_64 runner |
| Tag = version, never reused | `<version>-base`, `<version>-rec` |
| `--minimum-gpu-memory-gb` > 0 | 16 (same as Bifrost's hosted GR00T) |

### 4.2 Cameras

DexBench Lite and EA 0.1.6 publish only `head_left` and `head_right`.

| GR00T camera | Source | CSI-Dex checkpoint | RLWRLD checkpoint |
|---|---|---|---|
| camera_ego_left | head_left | used | used |
| camera_ego_right | head_right | not used | used |
| camera_wrist_left | **not published** | used → black frame | not used |
| camera_wrist_right | **not published** | used → black frame | not used |

`GROOT_MISSING_CAMERA=black|copy:<sensor>` sets the fill. See risk R1.

### 4.3 Joints

The Manifold 62-vector follows RLWRLD's documented DexBench layout. The evidence
is manifold-sdk's embodiment docstring for the group order, and RLWRLD's README
for the hand order inside the group.

```
0:7 left arm | 7:14 right arm | 14:16 head | 16:56 hands, stage-major | 56:62 torso
hands: for stage s in 0..3: left[thumb,index,middle,ring,pinky][s], right[...][s]
```

The CSI-Dex checkpoint uses the raw dataset order (torso, right arm, right hand,
left arm, left hand, neck). `recovery/layout.py` maps **by joint name** (names
from the dataset's `meta/info.json`), and refuses at startup any group set that
doesn't cover all 62 joints exactly once. The tests spot-check indices against the
documented layout, for example right_thumb_cmc_flex = 21.

### 4.4 Language and actions

- Language key = the checkpoint's own (`annotation.human.task_description`), value `[[instruction]]`.
- GR00T predicts 32 (CSI-Dex) or 40 (RLWRLD) steps. The first 16 form the chunk,
  all 16 are executed (`EXECUTION_STEPS=16`, as DexBench evaluates GR00T).
- Actions are absolute joint targets in radians; GR00T de-normalises them itself.

## 5. Image contents (`docker/Dockerfile`)

| Layer | Content | Size (approx.) |
|---|---|---|
| base | `nvidia/cuda:12.8.0-devel-ubuntu24.04` (pinned digest, same as NVIDIA's GR00T image) | ~5 GB |
| GR00T env | NVIDIA/Isaac-GR00T @ `708617f`, `uv sync --frozen` (Python 3.12, torch 2.9, transformers 4.57.3) | ~15 GB |
| SDK | manifold-sdk @ `0cd216b` (same as the local venv) | small |
| Cosmos | nvidia/Cosmos-Reason2-2B @ `9ce19a1` (gated; HF cache + refs/main) | 4.9 GB |
| checkpoint | CSI-Dex/groot-n17-dexbench-multitask @ `4b8ad0e` | 6.9 GB |
| wrapper | `config.py serve.py winshim.py recovery/ tools/selfcheck.py` | KB |
| last | `ENV RECOVERY=0` or `1` | 0 |

Every external input is pinned to a commit, so a rebuild gives the same image.
GR00T builds its backbone with `from_pretrained("nvidia/Cosmos-Reason2-2B")` at
construction, which is why the full Cosmos snapshot is baked in, weights included.

## 6. Evaluation protocol

| Run | Image tag | Behaviour |
|---|---|---|
| Baseline | `<v>-base` | GR00T acts alone; detector in **shadow** mode (logs only) |
| Recovery | `<v>-rec` | GR00T + detection + recovery routines |

Everything else is identical: weights, `EXECUTION_STEPS`, benchmark version, image layers.

Metrics (`tools/compare_runs.py`):

1. Success per task and overall.
2. Paired comparison on the same `episode_idx`, with an exact McNemar test.
3. Detector quality from the baseline's shadow log: P(fail | would fire) and
   recall. Recovery effect where it fired, and on episodes the baseline
   detector flagged.

How events get back: the wrapper prints `RECOVERY_EVENT {json}` to stdout,
Manifold keeps the policy container's stdout, and `tools/fetch_run.py` searches
it. Events are matched to episodes by instruction and start time.

Statistical power: 20 episodes per task. Only large effects reach significance,
for example about 15 or more points overall. Treat per-task differences as
descriptive.

## 7. Risks and open decisions (ranked)

| # | Risk | Impact | Mitigation / decision needed |
|---|---|---|---|
| R1 | **The only public DexBench GR00T checkpoint (CSI-Dex) was trained with two wrist cameras DexBench does not render** | Baseline may score near 0, leaving recovery nothing to recover | Ask RLWRLD or the organisers for the head-camera checkpoint behind Bifrost's hosted GR00T. The adapter already supports it: change only the two `GROOT_CKPT_*` build args. Otherwise accept and report it, and decide black vs `copy:head_left`. **Run 1 (0.1.0-base, black): 0/80.** 0.1.1 uses `copy:head_left` (`derive-image.yml`, same layers). **Open-loop check** (`tools/openloop.py`, 12 training frames of db_l2/db_h1): mean arm error 0.033 rad with the recorded wrist cameras, 0.108 black, 0.082 `copy:head_left`, against 0.061 for holding still; so the pipeline is right, and without wrist cameras the policy does worse than not moving. RLWRLD's own GA checkpoint (`RLWRLD/DexBench-GA-GR00T-N1.7-multitask`) also uses the wrist cameras, and Manifold's dexbench-lite/ea 0.1.6 publish only head_left/head_right |
| R2 | Joint order assumed from documentation, not observed. Sources disagree: manifold-sdk's `rby1_wuji2_joint_absolute` says left arm, right arm, neck, hands, torso (used here); the CSI-Dex README says its output is "the eval's 62-D action directly" in dataset order (torso, right arm, right hand, ...), probably meaning RLWRLD's own eval harness | Scrambled joints → ~0% success | Smoke run logs `q0` per episode; compare with the first dataset frames before full runs. If Manifold turns out to use dataset order, the fix is one table in `recovery/layout.py` |
| R3 | Unknown whether the policy container's GPU is billed on top of the simulator's | Each full run could cost ~2× ($72 instead of $36) | Check `charge_cents` / `manifold billing transactions` after the smoke run, before the full runs |
| R4 | Public ghcr image would redistribute Cosmos-Reason2-2B (NVIDIA Open Model License, gated) and the CSI-Dex weights | Licence | Check the licence terms, or keep the package private and ask Bifrost for pull access |
| R5 | CI self-check runs on CPU; the GPU/flash-attn path first runs on Manifold | A failed start costs load time | Smoke run first; read `manifold run logs` |
| R6 | Detector thresholds are guesses, counted in calls (0.53 s each) | False triggers hurt the recovery run | Tune with the baseline's shadow log before the recovery run |
| R7 | Bifrost's published GR00T numbers (49/76/29%) come from a different checkpoint | Not comparable to ours | Compare only our two runs |

## 8. Run plan and budget ($76, $6/GPU-h)

| Step | What | Cost | Verifies |
|---|---|---|---|
| 0 | `tests/test_local.py` | $0 | wrapper logic, adapter mapping (done) |
| 1 | GitHub workflow: build, self-check, push | $0 | image builds, offline load, processor, probe, RECOVERY per tag |
| 2 | `manifold policy init` ×2 | $0 | registration |
| 3 | Smoke: submit `-base` on dexbench-lite, cancel after ~2 episodes, then `fetch_run` | ~$2–4 | pull/start on GPU, q0 joint order (R2), cameras, latency, billing (R3) |
| 4 | Full baseline `-base` | ~$36 | baseline score + shadow detector statistics |
| 5 | (free) tune detector thresholds from step 4's log; rebuild as a new version if changed | $0 | R6 |
| 6 | Full recovery `-rec` | ~$36 | the comparison |

No `debug-dexbench` variant is listed, so the smoke test is a real run that gets cancelled.
If step 5 changes the wrapper, rebuild **both** tags under a new version but keep the
step-4 baseline; only the wrapper code differs, so this is documented, not hidden.
If R3 shows double billing, steps 4 and 6 don't both fit. Ask for credits first.

## 9. Files

| File | Role |
|---|---|
| `recovery/layout.py` | **new**: joint names, GR00T group → Manifold index mapping |
| `recovery/adapter.py` | **new**: obs → GR00T dict, GR00T actions → (16, 62) chunk |
| `recovery/base_policy.py` | `Gr00tPolicy` implemented (in-process, lock, fake-model hook for tests) |
| `recovery/policy.py` | shadow mode, episode_start/end events with q0 and latency, probe filtering |
| `recovery/logger.py` | events also to stdout (`RECOVERY_EVENT`) |
| `recovery/detector.py` | `StrEnum` from manifold-sdk (works on Python 3.10+) |
| `config.py` | real hand indices, GR00T settings, `EXECUTION_STEPS=16` |
| `docker/Dockerfile`, `docker/fetch_weights.py`, `.dockerignore` | **new**: the image |
| `.github/workflows/build-image.yml` | **new**: build, self-check, push both tags |
| `tools/selfcheck.py` | **new**: in-image checks before spending credits |
| `tools/fetch_run.py`, `tools/compare_runs.py` | **new**: evaluation |
| `tests/test_local.py` | + shadow mode, event echo, adapter tests with fake GR00T |
