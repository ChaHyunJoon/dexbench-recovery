#!/bin/bash
# Can this machine render DexBench? Run inside the sim image (sim/Dockerfile.runpod) on an RT-core GPU
# (L40S, RTX 4090/6000 Ada, ...; not H100/A100). It runs no model of ours.
#
#   image          ghcr.io/chahyunjoon/dexbench-sim:v1.0.0-dd7630f (private: the pod needs registry credentials)
#   start command  bash -c "[ -d /workspace/repo ] || git clone https://github.com/ChaHyunJoon/dexbench-recovery /workspace/repo;
#                           git -C /workspace/repo pull -q; bash /workspace/repo/sim/render_check.sh; sleep infinity"
#   env            ACCEPT_EULA=Y   (only after you accept NVIDIA's Isaac Sim terms)
#                  HF_TOKEN={{ RUNPOD_SECRET_hf_token }}   (any HF read token; anonymous downloads get rate-limited)
#   disk           volume >= 20 GB at /workspace
#
# Steps, logged to /workspace/logs/render_check.log; the last line says RENDER CHECK PASSED or FAILED:
#   0. GPU, driver and the Vulkan/graphics driver files the container got
#   1. assets (2.5 GB) and frozen eval rows (0.2 GB) into the volume, linked into the image's checkout
#   2. the image's GPU smoke check: Kit with RTX, CUDA, Newton physics (no camera pixels)
#   3. the launcher's smoke check: the server kit's HoldPose on 2 rows of Retail - Task 2's Train cell;
#      it fails unless every camera of every episode rendered
set -uo pipefail
W=${WORK:-/workspace}
D=${DEXBENCH_WORKDIR:-/workspaces/dexbench_arena}
LOGS=$W/logs; mkdir -p "$LOGS"; LOG=$LOGS/render_check.log
log() { echo "[$(date -u '+%F %T')Z] $*" | tee -a "$LOG"; }
fail() { log "RENDER CHECK FAILED: $*"; exit 1; }

log "start: image source ${DEXBENCH_IMAGE_REVISION:-?}"
[ "${ACCEPT_EULA:-}" = "Y" ] || fail "ACCEPT_EULA is not Y (set it in the pod after accepting NVIDIA's Isaac Sim terms)"
[ -d "$D" ] || fail "no DexBench checkout at $D (use the sim image)"

# 0. What the container got from the host.
{
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  echo "NVIDIA_DRIVER_CAPABILITIES=${NVIDIA_DRIVER_CAPABILITIES:-unset}"
  for f in /etc/vulkan/icd.d/nvidia_icd.json /usr/share/vulkan/icd.d/nvidia_icd.json /usr/share/glvnd/egl_vendor.d/10_nvidia.json; do
    [ -s "$f" ] && echo "present: $f" || echo "missing: $f"
  done
  ldconfig -p | grep -oE 'lib(GLX_nvidia|EGL_nvidia|nvidia-glcore|nvidia-rtcore|nvoptix|nvidia-vulkan-producer)\.so[^ ]*' | sort -u \
    | sed 's/^/lib: /'
} 2>&1 | tee -a "$LOG"
nvidia-smi >/dev/null 2>&1 || fail "no GPU"

# 1. Inputs, in the volume so a restart does not download them again.
mkdir -p "$W/dexbench/assets" "$W/dexbench/outputs"
for d in assets outputs; do
  if [ ! -L "$D/$d" ]; then rm -rf "${D:?}/$d"; ln -s "$W/dexbench/$d" "$D/$d"; fi
done
cd "$D" || fail "cd $D"
if [ ! -f "$W/dexbench/.inputs_done" ]; then
  log "1/3 assets and eval rows"
  ./scripts/download_assets.sh >>"$LOG" 2>&1 || fail "download_assets.sh (see log)"
  ./scripts/download_datasets.sh --eval-conditions >>"$LOG" 2>&1 || fail "download_datasets.sh --eval-conditions (see log)"
  touch "$W/dexbench/.inputs_done"
fi
du -sh "$W/dexbench/assets" "$W/dexbench/outputs" 2>/dev/null | tee -a "$LOG"

# 2. The image's own GPU smoke check (the first RTX start compiles shaders for minutes).
log "2/3 GPU smoke (RTX + Newton)"
timeout 1800 /isaac-sim/python.sh /opt/dexbench-smoke-simulation.py --viz none --enable_cameras --device cuda:0 \
  --presets newton >"$LOGS/gpu_smoke.log" 2>&1
rc=$?
grep -E 'SIMULATION_GPU_SMOKE=' "$LOGS/gpu_smoke.log" | tail -1 | cut -c1-400 | tee -a "$LOG"
[ "$rc" = 0 ] || { tail -30 "$LOGS/gpu_smoke.log" | tee -a "$LOG"; fail "GPU smoke rc=$rc (see logs/gpu_smoke.log)"; }
grep -q "Failed to create NGX context" "$LOGS/gpu_smoke.log" \
  && fail "NGX unavailable (no DL denoiser or DLAA: speckled camera frames); use a host with a newer driver"

# 3. Camera pixels: the launcher's smoke check with the hold-still example server.
log "3/3 launcher smoke: HoldPose, Retail - Task 2 Train, 2 rows"
CFG=outputs/configs/render_check.yaml
mkdir -p outputs/configs
python3 - scripts/evaluation/eval_launch/examples/own_policy_local.yaml "$CFG" "$D" <<'EOF' || fail "writing $CFG"
import sys, yaml
src, dst, root = sys.argv[1:]
c = yaml.safe_load(open(src))
c["model"]["checkpoint"] = root          # HoldPose loads nothing; the recipe only checks the path exists
c["backend"]["gpus"] = [0]
c["output"] = "outputs/eval/render-check"
yaml.safe_dump(c, open(dst, "w"), sort_keys=False)
EOF
L=scripts/evaluation/eval_launch/launch.sh
$L "$CFG" --plan-only >>"$LOG" 2>&1 || fail "--plan-only (see log)"
timeout 3600 $L "$CFG" --smoke --smoke-rows 2 >"$LOGS/launch_smoke.log" 2>&1
rc=$?
S=$(ls -t outputs/eval/render-check-smoke/*/smoke.json 2>/dev/null | head -1)
if [ -n "$S" ]; then
  python3 - "$S" <<'EOF' | tee -a "$LOG"
import json, sys
s = json.load(open(sys.argv[1]))
print("smoke.json:", sys.argv[1])
for k, v in s.items():
    if isinstance(v, dict) and "status" in v:
        print(f"  {k}: {v['status']}  {json.dumps({x: y for x, y in v.items() if x != 'status'})[:300]}")
    elif k in ("status", "passed", "verdict"):
        print(f"  {k}: {v}")
EOF
  ls "$(dirname "$S")" | head -20 | tee -a "$LOG"
fi
[ "$rc" = 0 ] || { tail -30 "$LOGS/launch_smoke.log" | tee -a "$LOG"; fail "launcher smoke rc=$rc (see logs/launch_smoke.log)"; }
find outputs/eval/render-check-smoke -name '*.mp4' 2>/dev/null | head -4 | tee -a "$LOG"
log "RENDER CHECK PASSED"
