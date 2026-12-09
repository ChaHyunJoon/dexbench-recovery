#!/bin/bash
# Head-camera GR00T fine-tune, start to finish, on one rented GPU (RunPod or similar).
#
# Runs inside the policy image, which already holds the GR00T training code (708617f,
# with deepspeed and flash-attn), Cosmos-Reason2-2B and the CSI-Dex checkpoint:
#
#   image          ghcr.io/chahyunjoon/dexbench-recovery:0.1.1-base
#   start command  bash -c "[ -d /workspace/repo ] || git clone https://github.com/ChaHyunJoon/dexbench-recovery /workspace/repo;
#                           git -C /workspace/repo pull -q; bash /workspace/repo/train/run_gpu.sh; sleep infinity"
#   env            HF_TOKEN (write access; RunPod: as a secret), OUT_REPO (e.g. <user>/groot-dexbench-head)
#   disk           volume >= 120 GB at /workspace; GPU >= 48 GB, CUDA 12.8 driver or newer
#
# Steps, each logged to $WORK/logs and skipped when its output already exists (a rerun resumes):
#   1. download the head-camera videos, data and metadata of $SUBSETS (public dataset)
#   2. convert each task folder to LeRobot v2.1 and hold out every 20th episode (train/prepare_data.py)
#   3. train from the CSI-Dex checkpoint with the head-camera modality config (train/train_head.py);
#      stops after $STEPS steps or $MAX_TRAIN_HOURS, whichever comes first
#   4. open-loop check of the newest checkpoint on the held-out episodes (tools/openloop.py)
#   5. upload the checkpoint, its config and the check results to the private HF repo $OUT_REPO
#   6. if RUNPOD_API_KEY is set: terminate the pod on success, stop it on failure (stops GPU billing)
set -uo pipefail

WORK=${WORK:-/workspace}
REPO_DIR=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
SUBSETS=${SUBSETS:-db_l2,db_h1,db_m1,db_r2}          # package, plates/bowls, drawer, fridge
DATASET_REVISION=${DATASET_REVISION:-55339ad880a9d658e4841c2650581e6b90c6488d}
BASE_MODEL=${BASE_MODEL:-/opt/models/groot}           # CSI-Dex/groot-n17-dexbench-multitask@4b8ad0e
STEPS=${STEPS:-15000}
GBS=${GBS:-64}
LR=${LR:-5e-5}
SAVE_STEPS=${SAVE_STEPS:-2500}
SAVE_TOTAL_LIMIT=${SAVE_TOTAL_LIMIT:-1}   # a checkpoint with optimizer state is ~12-20 GB; the old one goes after the new is saved
MAX_TRAIN_HOURS=${MAX_TRAIN_HOURS:-6}
WORKERS=${WORKERS:-$(( $(nproc) > 16 ? 12 : $(nproc) - 2 ))}
HOLDOUT_EVERY=${HOLDOUT_EVERY:-20}
EXTRA=${EXTRA:-}                                      # more launch_finetune.py flags, e.g. "--tune-visual"
export ACTION_HORIZON=32

RAW=$WORK/raw; PREP=$WORK/prep; OUT=$WORK/out; LOGS=$WORK/logs; PKG=$WORK/package
mkdir -p "$RAW" "$PREP" "$OUT" "$LOGS"
LOG=$LOGS/run_gpu.log
log() { echo "[$(date -u '+%F %T')Z] $*" | tee -a "$LOG"; }
online() { env HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 "$@"; }

finish() {
  local rc=$1
  log "finished rc=$rc"
  if [ -n "${OUT_REPO:-}" ] && [ -n "${HF_TOKEN:-}" ]; then   # logs are worth keeping either way
    online python - "$OUT_REPO" "$LOGS" <<'EOF' >>"$LOG" 2>&1 || true
import sys
from huggingface_hub import HfApi
api = HfApi()
api.create_repo(sys.argv[1], private=True, exist_ok=True)
api.upload_folder(repo_id=sys.argv[1], folder_path=sys.argv[2], path_in_repo="logs", commit_message="logs")
EOF
  fi
  if [ -n "${RUNPOD_API_KEY:-}" ] && [ -n "${RUNPOD_POD_ID:-}" ]; then
    # podStop returns a Pod (needs a selection), podTerminate returns nothing
    local m="podStop" sel="{ id desiredStatus }"; [ "$rc" = 0 ] && { m="podTerminate"; sel=""; }
    log "RunPod: $m $RUNPOD_POD_ID"
    curl -s -X POST "https://api.runpod.io/graphql?api_key=$RUNPOD_API_KEY" -H 'Content-Type: application/json' \
      -d "{\"query\":\"mutation { $m(input: {podId: \\\"$RUNPOD_POD_ID\\\"}) $sel }\"}" >>"$LOG" 2>&1 || true
    echo >>"$LOG"
  fi
  exit "$rc"
}
fail() { log "FAILED: $*"; finish 1; }

log "start: subsets=$SUBSETS steps=$STEPS gbs=$GBS lr=$LR workers=$WORKERS max_hours=$MAX_TRAIN_HOURS extra='$EXTRA'"
log "repo $(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo '?')"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee -a "$LOG" || fail "no GPU"
df -h "$WORK" | tee -a "$LOG"
[ -d "$BASE_MODEL" ] || fail "no starting checkpoint at $BASE_MODEL (use the policy image)"
[ -n "${HF_TOKEN:-}" ] || log "warning: HF_TOKEN unset: the dataset still downloads, nothing will be uploaded"

# Check the upload target before spending GPU time: the token must be able to create/write $OUT_REPO.
if [ -n "${OUT_REPO:-}" ] && [ -n "${HF_TOKEN:-}" ]; then
  HF_CHECK=$(online python - "$OUT_REPO" 2>&1 <<'EOF'
import sys
from huggingface_hub import HfApi
api, repo = HfApi(), sys.argv[1]
me = api.whoami()
role = me.get("auth", {}).get("accessToken", {}).get("role")
print(f"HF user '{me['name']}', token role '{role}'")
ns, orgs = repo.split("/")[0], [o.get("name") for o in me.get("orgs", [])]
if ns != me["name"] and ns not in orgs:
    sys.exit(f"HF CHECK FAILED: OUT_REPO namespace '{ns}' is neither your user '{me['name']}' nor one of your orgs")
api.create_repo(repo, private=True, exist_ok=True)
print(f"HF CHECK OK: {repo}")
EOF
)
  echo "$HF_CHECK" | grep -v '^\s*$' | tail -3 | cut -c1-300 | tee -a "$LOG"
  grep -q "HF CHECK OK: $OUT_REPO" <<<"$HF_CHECK" || fail "HF upload check (OUT_REPO / HF_TOKEN write access; see above)"
fi

# 1. Download: metadata, data and the two head-camera videos of each task folder (~13 GB for the Lite four).
if [ ! -f "$RAW/.done" ]; then
  log "1/5 download"
  online python - "$RAW" "$SUBSETS" "$DATASET_REVISION" <<'EOF' >>"$LOG" 2>&1 || fail "download"
import sys
from huggingface_hub import snapshot_download
raw, subsets, rev = sys.argv[1], sys.argv[2].split(","), sys.argv[3]
pats = ["tools/convert_lerobot_v30_to_v21.py"]
for s in subsets:
    pats += [f"{s}/meta/**", f"{s}/data/**",
             f"{s}/videos/observation.images.camera_ego_left/**", f"{s}/videos/observation.images.camera_ego_right/**"]
snapshot_download("RLWRLD/DexBench-datasets", repo_type="dataset", revision=rev, local_dir=raw,
                  allow_patterns=pats, max_workers=16)
EOF
  touch "$RAW/.done"
fi
du -sh "$RAW"/* | tee -a "$LOG"

# 2. Convert (in a separate venv: the converter needs PyAV, which GR00T's venv does not have).
if [ ! -x "$WORK/convenv/bin/python" ]; then
  uv venv -q -p python3.12 "$WORK/convenv" && \
  online uv pip install -q --python "$WORK/convenv/bin/python" "av>=14,<16" "numpy<2.3" "pandas>=2.2" "pyarrow>=15" \
    >>"$LOG" 2>&1 || fail "converter venv"
fi
DATASETS=()
for s in ${SUBSETS//,/ }; do
  if [ ! -f "$PREP/$s/meta/holdout.json" ]; then
    log "2/5 prepare $s"
    rm -rf "$PREP/$s"
    "$WORK/convenv/bin/python" "$REPO_DIR/train/prepare_data.py" "$RAW/$s" "$PREP/$s" \
      --converter "$RAW/tools/convert_lerobot_v30_to_v21.py" --holdout-every "$HOLDOUT_EVERY" \
      >>"$LOGS/prepare_$s.log" 2>&1 || fail "prepare $s (see logs/prepare_$s.log)"
    tail -1 "$LOGS/prepare_$s.log" | tee -a "$LOG"
  fi
  DATASETS+=("$PREP/$s")
done
DATASET_PATH=$(IFS=:; echo "${DATASETS[*]}")

# 3. Train. A rerun continues from the newest checkpoint in $OUT.
# A checkpoint is complete once the Trainer has written trainer_state.json (after weights and optimizer).
last_ckpt() { ls -d "$OUT"/checkpoint-* 2>/dev/null | sort -t- -k2 -n | while read -r c; do
  [ -f "$c/trainer_state.json" ] && echo "$c"; done | tail -1; }
if [ ! -f "$OUT/.done" ]; then
  # Disk: drop incomplete checkpoints (e.g. a save cut off by a full disk) and all but the newest complete one.
  KEEP=$(last_ckpt)
  for c in "$OUT"/checkpoint-*; do
    [ -d "$c" ] && [ "$c" != "$KEEP" ] && { log "removing $(basename "$c")"; rm -rf "$c"; }
  done
  RESUME=(); [ -n "$KEEP" ] && RESUME=(--resume-from-checkpoint)  # resumes from the newest checkpoint-* in $OUT
  log "3/5 train -> $OUT ${RESUME[*]}"
  timeout --signal=INT "$(awk "BEGIN{print int($MAX_TRAIN_HOURS*3600)}")" \
    python "$REPO_DIR/train/train_head.py" \
      --base-model-path "$BASE_MODEL" \
      --dataset-path "$DATASET_PATH" \
      --embodiment-tag NEW_EMBODIMENT \
      --modality-config-path "$REPO_DIR/train/dexbench_head_config.py" \
      --tune-projector --tune-diffusion-model \
      --num-gpus 1 --global-batch-size "$GBS" --learning-rate "$LR" --warmup-ratio 0.05 \
      --max-steps "$STEPS" --save-steps "$SAVE_STEPS" --save-total-limit "$SAVE_TOTAL_LIMIT" \
      --dataloader-num-workers "$WORKERS" --fast-decode-threads 2 \
      --output-dir "$OUT" --no-use-wandb "${RESUME[@]}" $EXTRA \
      >>"$LOGS/train.log" 2>&1
  rc=$?
  CKPT=$(last_ckpt)
  if [ "$rc" = 0 ]; then log "training done"
  elif [ "$rc" = 124 ] && [ -n "$CKPT" ]; then log "time cap ${MAX_TRAIN_HOURS}h reached; using $CKPT"
  else tail -40 "$LOGS/train.log" | tee -a "$LOG"; fail "train rc=$rc (see logs/train.log)"; fi
  touch "$OUT/.done"
fi
CKPT=$(last_ckpt); [ -n "$CKPT" ] || fail "no checkpoint saved"
log "checkpoint $CKPT"

# Make it a deployable checkpoint: the policy image reads training/dexbench_config.py from it.
rm -rf "$PKG"; mkdir -p "$PKG/training" "$PKG/dataset_meta"
cp "$CKPT"/*.json "$PKG"/ 2>/dev/null
cp -l "$CKPT"/*.safetensors "$PKG"/ 2>/dev/null \
  || { rm -f "$PKG"/*.safetensors; cp "$CKPT"/*.safetensors "$PKG"/; } || fail "packaging (disk?)"   # hard links: no extra disk
[ -d "$CKPT/experiment_cfg" ] && cp -r "$CKPT/experiment_cfg" "$PKG/"
cp "$REPO_DIR/train/dexbench_head_config.py" "$PKG/training/dexbench_config.py"
cp "$REPO_DIR/train/run_gpu.sh" "$REPO_DIR/train/train_head.py" "$REPO_DIR/train/prepare_data.py" "$PKG/training/"
for s in ${SUBSETS//,/ }; do
  mkdir -p "$PKG/dataset_meta/$s"; cp "$PREP/$s/meta/"{info.json,modality.json,holdout.json} "$PKG/dataset_meta/$s/"
done
cat > "$PKG/README.md" <<EOF
---
license: other
base_model: CSI-Dex/groot-n17-dexbench-multitask
---
GR00T N1.7 for DexBench with the two head cameras only (camera_ego_left, camera_ego_right),
fine-tuned from CSI-Dex/groot-n17-dexbench-multitask@4b8ad0e (which used ego_left + both wrist cameras).

- Data: RLWRLD/DexBench-datasets@${DATASET_REVISION}, folders ${SUBSETS}, LeRobot v2.1 via the dataset's own
  converter; every ${HOLDOUT_EVERY}th episode held out (dataset_meta/*/holdout.json).
- Training: Isaac-GR00T 708617f, projector + action head (backbone frozen), $(basename "$CKPT"),
  global batch ${GBS}, lr ${LR}, warmup 5 %, cosine, bf16, one GPU; normalization statistics kept from the
  starting checkpoint. Extra flags: '${EXTRA}'. Scripts: training/.
- Modality config: training/dexbench_config.py (62 joints, absolute positions, action horizon 32).
- Open-loop check on held-out episodes: eval/summary.md.
EOF

# 4. Open-loop check on held-out episodes (raw v3.0 files; the new checkpoint, head cameras only).
if [ ! -f "$WORK/openloop/summary.md" ]; then
  log "4/5 open-loop check"
  GROOT_DEVICE=cuda:0 python "$REPO_DIR/tools/openloop.py" --data "$RAW" --subsets "$SUBSETS" \
    --holdout-every "$HOLDOUT_EVERY" --episodes-per-task 3 --points 8 --budget-minutes 30 \
    --model "$PKG" --out "$WORK/openloop" >>"$LOGS/openloop.log" 2>&1 \
    || log "open-loop check failed (see logs/openloop.log); uploading the checkpoint anyway"
fi
[ -f "$WORK/openloop/summary.md" ] && { mkdir -p "$PKG/eval"; cp "$WORK/openloop/"*.md "$WORK/openloop/"*.jsonl "$PKG/eval/"; cat "$PKG/eval/summary.md" | tee -a "$LOG"; }

# 5. Upload.
if [ -n "${OUT_REPO:-}" ] && [ -n "${HF_TOKEN:-}" ]; then
  log "5/5 upload to $OUT_REPO (private)"
  online python - "$OUT_REPO" "$PKG" <<'EOF' >>"$LOG" 2>&1 || fail "upload"
import sys
from huggingface_hub import HfApi
api = HfApi()
api.create_repo(sys.argv[1], private=True, exist_ok=True)
info = api.upload_folder(repo_id=sys.argv[1], folder_path=sys.argv[2], commit_message="head-camera fine-tune")
print("UPLOADED", info.oid if hasattr(info, "oid") else info)
EOF
  grep UPLOADED "$LOG" | tail -1
else
  log "5/5 skipped upload (OUT_REPO or HF_TOKEN unset); checkpoint is in $PKG"
fi
finish 0
