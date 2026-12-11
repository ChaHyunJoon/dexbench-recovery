#!/bin/bash
# Closed-loop DexBench evaluation of the head-camera GR00T checkpoint, unattended, on one RunPod RT-core GPU
# (48 GB: the GR00T server and the simulator share it). Run inside the sim image (sim/Dockerfile.runpod):
#
#   start command  bash -c "[ -d /workspace/repo ] || git clone https://github.com/ChaHyunJoon/dexbench-recovery /workspace/repo;
#                           git -C /workspace/repo pull -q; bash /workspace/repo/sim/eval_head.sh; sleep infinity"
#   env            ACCEPT_EULA=Y, HF_TOKEN (write; Cosmos-Reason2-2B access), RUNPOD_API_KEY (to stop the pod)
#                  optional: TASKS ("l2 h1 r2 m1"), SHARD (0/3 = 20 of each Train cell's 60 v1 rows), MAX_HOURS (10)
#   volume         >= 80 GB at /workspace (GR00T env ~10 GB, weights ~18 GB, assets ~3 GB, outputs)
#
# Steps (each leaves a marker in the volume, so a restarted pod skips what is done):
#   1. sim/render_check.sh: GPU, inputs, RTX smoke, camera frames with a hold-still server
#   2. Isaac-GR00T 708617f env (uv, Python 3.12, torch 2.9) and the weights (checkpoint, Cosmos-Reason2-2B)
#   3. the client contract (sim/head_contract.py) and the GR00T server (sim/groot_server.py)
#   4. a few-row smoke on l2, then each task's Train cell at --shard, scored per task
# Logs, status and scores go to the private dataset $LOG_REPO under runs/<pod id>/ every few minutes.
# At the end, on a failure, or after MAX_HOURS the pod stops itself (the volume stays; terminate it when done).
set -uo pipefail
W=/workspace; D=${DEXBENCH_WORKDIR:-/workspaces/dexbench_arena}; R=$W/repo
LOGS=$W/logs; mkdir -p "$LOGS"; LOG=$LOGS/eval.log
CKPT_REPO=${CKPT_REPO:-chahj/groot-dexbench-head}
CKPT_REV=${CKPT_REV:-6fa4c459746340986ae432b53a8d366806d1e8d9}
COSMOS_REV=9ce19a195e423419c349abfc86fd07178b230561
GR00T_COMMIT=708617f5716c63fc0a327391492ea2b91977ae90
LOG_REPO=${LOG_REPO:-chahj/dexbench-sim-logs}
RUN=${RUNPOD_POD_ID:-local}
TASKS=${TASKS:-l2 h1 r2 m1}; SHARD=${SHARD:-0/3}; MAX_HOURS=${MAX_HOURS:-10}
CKPT=$W/models/groot-head; CONTRACT=$W/contract; OUT=outputs/eval/head
GV=$W/gr00t/.venv/bin/python; PORT=5810

log() { echo "[$(date -u '+%F %T')Z] $*" | tee -a "$LOG"; }
status() { echo "$(date -u '+%F %T')Z $*" > "$LOGS/status.txt"; log "== $*"; }
upload() {
  [ -n "${HF_TOKEN:-}" ] || return 0
  timeout 300 hf upload "$LOG_REPO" "$LOGS" "runs/$RUN/logs" --repo-type dataset --quiet >/dev/null 2>>"$LOGS/upload_errors.txt"
}
podctl() {  # stop | terminate
  [ -n "${RUNPOD_API_KEY:-}" ] && [ -n "${RUNPOD_POD_ID:-}" ] || { log "podctl $1: no RUNPOD_API_KEY/RUNPOD_POD_ID"; return 0; }
  local m=podStop sel="{ id desiredStatus }"; [ "$1" = terminate ] && { m=podTerminate; sel=""; }
  curl -s -H "Content-Type: application/json" -H "Authorization: Bearer $RUNPOD_API_KEY" https://api.runpod.io/graphql \
    -d "{\"query\":\"mutation { $m(input: {podId: \\\"$RUNPOD_POD_ID\\\"}) $sel }\"}" >>"$LOG" 2>&1
}
finish() {
  if [ "$1" = 0 ]; then status "EVAL DONE"; else status "EVAL FAILED: $2"; fi
  [ -n "${SERVER_PID:-}" ] && kill "$SERVER_PID" 2>/dev/null
  nvidia-smi >>"$LOG" 2>&1; df -h "$W" >>"$LOG" 2>&1
  upload; sleep 5; upload
  podctl stop
  exit "$1"
}
fail() { finish 1 "$*"; }

status "start (pod $RUN, tasks: $TASKS, shard $SHARD, cap ${MAX_HOURS} h)"
( while sleep 180; do upload; done ) &
( sleep $((MAX_HOURS * 3600)); echo "$(date -u '+%F %T')Z EVAL FAILED: time cap ${MAX_HOURS} h" > "$LOGS/status.txt";
  upload; podctl stop ) &
upload
[ -n "${HF_TOKEN:-}" ] || fail "HF_TOKEN is not set"
python3 - <<'EOF' >>"$LOG" 2>&1 || fail "HF_TOKEN cannot read nvidia/Cosmos-Reason2-2B (gated; see eval.log)"
from huggingface_hub import HfApi
api = HfApi(); print("HF user:", api.whoami()["name"])
print("Cosmos-Reason2-2B:", api.model_info("nvidia/Cosmos-Reason2-2B").sha)
EOF

# The inputs and outputs live in the volume; the links to them in the container do not survive a stop.
if [ -d "$W/dexbench/assets" ]; then
  for d in assets outputs; do
    [ -L "$D/$d" ] || { rm -rf "${D:?}/$d"; ln -s "$W/dexbench/$d" "$D/$d"; }
  done
fi

# 1. Render check (inputs, RTX smoke, camera frames).
if [ ! -f "$W/.render_ok" ]; then
  status "1/4 render check"
  bash "$R/sim/render_check.sh" >>"$LOG" 2>&1
  # Not a gate: its launcher smoke has its own GPU-memory rules; the l2 smoke below needs camera frames anyway.
  if tail -1 "$LOGS/render_check.log" | grep -q "RENDER CHECK PASSED"; then touch "$W/.render_ok"
  else log "render check did not pass ($(tail -1 "$LOGS/render_check.log")); going on to the l2 smoke"; fi
fi
# A gate: without NGX the RTX renderer runs with no DL denoiser and DLAA, and the cameras give speckled frames
# unlike anything the checkpoint saw (seen on an L40S host with driver 550.144). Deploy on a newer driver.
if grep -qs "Failed to create NGX context" "$LOGS/gpu_smoke.log"; then
  fail "NGX unavailable on this host (driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader)): camera frames are not denoised"
fi
upload

# 2. GR00T environment and weights.
if [ ! -f "$W/gr00t/.env_done" ]; then
  status "2/4 Isaac-GR00T ${GR00T_COMMIT:0:7} environment"
  mkdir -p "$W/bin" "$W/gr00t"
  [ -x "$W/bin/uv" ] || curl -LsSf https://astral.sh/uv/0.8.14/install.sh | env UV_INSTALL_DIR="$W/bin" UV_NO_MODIFY_PATH=1 sh >>"$LOG" 2>&1
  (
    set -e; cd "$W/gr00t"
    [ -d .git ] || { git init -q .; git remote add origin https://github.com/NVIDIA/Isaac-GR00T.git; }
    GIT_LFS_SKIP_SMUDGE=1 git fetch -q --depth 1 origin "$GR00T_COMMIT"; git checkout -q FETCH_HEAD
    export UV_PYTHON_INSTALL_DIR=$W/uv-python UV_CACHE_DIR=/tmp/uv-cache UV_PREVIEW=1 UV_HTTP_TIMEOUT=300
    "$W/bin/uv" sync --frozen --no-install-project --python 3.12
    "$W/bin/uv" pip install --python .venv/bin/python -e . --no-deps
    .venv/bin/python -c "import torch, flash_attn, gr00t; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
  ) >>"$LOG" 2>&1 || fail "GR00T environment (see eval.log)"
  rm -rf /tmp/uv-cache; touch "$W/gr00t/.env_done"
fi
if [ ! -f "$W/models/.weights_done" ]; then
  status "2/4 weights: $CKPT_REPO@${CKPT_REV:0:7} and Cosmos-Reason2-2B"
  HF_HOME=$W/hf "$GV" "$R/docker/fetch_weights.py" "$CKPT_REPO" --revision "$CKPT_REV" --local-dir "$CKPT" \
    --include "*.json" "*.safetensors" "training/dexbench_config.py" "dataset_meta/*" "experiment_cfg/*" >>"$LOG" 2>&1 \
    || fail "checkpoint download (see eval.log)"
  HF_HOME=$W/hf "$GV" "$R/docker/fetch_weights.py" nvidia/Cosmos-Reason2-2B --revision "$COSMOS_REV" --as-main >>"$LOG" 2>&1 \
    || fail "Cosmos-Reason2-2B download (see eval.log)"
  touch "$W/models/.weights_done"
fi
df -h "$W" | tee -a "$LOG"; upload

# 3. Contract and server.
status "3/4 contract and GR00T server"
cd "$D" || fail "cd $D"
/isaac-sim/python.sh "$R/sim/head_contract.py" "$CONTRACT" "$CKPT" >>"$LOG" 2>&1 || fail "contract (see eval.log)"
(cd "$W/gr00t" && HF_HOME=$W/hf HF_HUB_OFFLINE=1 GROOT_PATCH_MISTRAL=1 PYTHONUNBUFFERED=1 \
   exec "$GV" "$R/sim/groot_server.py" --model-path "$CKPT" --modality "$CONTRACT/head_modality.py" --port $PORT) \
  >"$LOGS/server.log" 2>&1 &
SERVER_PID=$!
for i in $(seq 1 180); do
  grep -q "Server ready" "$LOGS/server.log" && break
  kill -0 "$SERVER_PID" 2>/dev/null || { tail -30 "$LOGS/server.log" >>"$LOG"; fail "GR00T server exited (see server.log)"; }
  sleep 5
done
grep -q "Server ready" "$LOGS/server.log" || fail "GR00T server not ready in 15 min (see server.log)"
grep -E "groot_server:" "$LOGS/server.log" | tee -a "$LOG"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv | tee -a "$LOG"; upload

# 4. Smoke, then the tasks.
cell() {  # cell <task> <shard> <out> <timeout> [extra run_benchmark_cell.py args]
  local task=$1 part=$2 out=$3 limit=$4; shift 4
  timeout "$limit" /isaac-sim/python.sh scripts/evaluation/run_benchmark_cell.py --task "$task" --cell train --model gr00t \
    --output "$out" ${part:+--shard "$part"} --checkpoint "$CKPT_REPO@$CKPT_REV" \
    --set "policy_config_yaml_path=$CONTRACT/policy.yaml" --set "remote_port=$PORT" "$@" -- --viz none
}
attempts() {  # attempts <task>: this task's runs so far (earlier pods' layouts included)
  for d in "$OUT/$1" "$OUT/$1".partial-* "$OUT/$1".a*; do [ -f "$d/run_manifest.json" ] && echo "$d"; done
}
MAX_ATTEMPTS=${MAX_ATTEMPTS:-5}
tally() {  # tally <task> <out>: successes from the episode results, and the official scorer's report
  python3 - "$1" "$2" <<'EOF'
import glob, json, sys
task, out = sys.argv[1:]
rows = [json.loads(l) for f in sorted(glob.glob(f"{out}/arena/*/episode_results*.jsonl")) for l in open(f) if l.strip()]
k = sum(bool(r.get("success")) for r in rows)
print(f"{task}: {k}/{len(rows)} successes ({100 * k / max(len(rows), 1):.1f}%)")
EOF
  /isaac-sim/python.sh scripts/evaluation/score_benchmark_cells.py score --task "$1" --results "train=$2" 2>&1 | tail -25
}
keep_videos() {  # the first episode's camera videos of a task, for a look
  mkdir -p "$LOGS/videos/$1"
  find "$2" -name '*.mp4' | sort | head -2 | while read -r f; do cp "$f" "$LOGS/videos/$1/"; done
}

if [ ! -f "$W/.smoke_ok" ]; then
  status "4/4 smoke: l2, one shard of 20"
  rm -rf "$OUT-smoke"
  cell l2 0/20 "$OUT-smoke" 3600 >"$LOGS/smoke_l2.log" 2>&1
  rc=$?
  grep -E "image_preprocessing|Error|error|Traceback" "$LOGS/smoke_l2.log" | head -20 >>"$LOG"
  tally l2 "$OUT-smoke" >"$LOGS/score_smoke_l2.txt" 2>&1; cat "$LOGS/score_smoke_l2.txt" >>"$LOG"
  keep_videos smoke_l2 "$OUT-smoke"
  [ "$rc" = 0 ] || { tail -40 "$LOGS/smoke_l2.log" >>"$LOG"; fail "smoke rc=$rc (see smoke_l2.log)"; }
  touch "$W/.smoke_ok"
fi
upload

for t in $TASKS; do
  [ -f "$W/.done_$t" ] && continue
  status "4/4 task $t: Train cell, shard $SHARD"
  # The whole cell's kept rows, which --shard and --slices index; then attempts until every row of the shard ran
  # or was charged to a crash (sim/resume_rows.py).
  FULL="$OUT/$t.rows"
  [ -f "$FULL/run_manifest.json" ] || cell "$t" "" "$FULL" 600 --prepare_only >"$LOGS/prepare_$t.log" 2>&1 \
    || { tail -20 "$LOGS/prepare_$t.log" >>"$LOG"; fail "prepare $t (see prepare_$t.log)"; }
  : >"$LOGS/eval_$t.log"
  for k in $(seq 1 "$MAX_ATTEMPTS"); do
    todo=$(python3 "$R/sim/resume_rows.py" plan "$SHARD" "$FULL" $(attempts "$t")) || fail "resume plan for $t"
    [ "$todo" = DONE ] && break
    a="$OUT/$t.a$(date +%s)"
    log "task $t attempt $k: slices $todo"
    echo "=== attempt $k: $todo" >>"$LOGS/eval_$t.log"
    cell "$t" "" "$a" 21600 --slices "$todo" >>"$LOGS/eval_$t.log" 2>&1
    rc=$?
    [ "$rc" = 0 ] && touch "$a/.complete" || { log "task $t attempt $k rc=$rc"; tail -5 "$LOGS/eval_$t.log" >>"$LOG"; }
    kill -0 "$SERVER_PID" 2>/dev/null || fail "GR00T server died during $t (see server.log)"
    upload
  done
  python3 "$R/sim/resume_rows.py" tally "$t" "$SHARD" "$FULL" $(attempts "$t") >"$LOGS/score_$t.txt" 2>&1
  log "task $t: $(head -1 "$LOGS/score_$t.txt")"
  keep_videos "$t" "$(attempts "$t" | head -1)"
  [ "$(python3 "$R/sim/resume_rows.py" plan "$SHARD" "$FULL" $(attempts "$t"))" = DONE ] && touch "$W/.done_$t"
  upload
done
cat "$LOGS"/score_*.txt 2>/dev/null | grep -E "successes" | tee "$LOGS/summary.txt" | tee -a "$LOG"
finish 0
