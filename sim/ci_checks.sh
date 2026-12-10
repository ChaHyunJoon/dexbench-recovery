#!/bin/bash
# GPU-free checks of the sim image, run by .github/workflows/sim-image.yml inside the image with the
# runner's disk at /workspace. Every line of the result goes to /workspace/ci_checks.txt.
#   gate: hf CLI, GR00T client imports, the asset and eval-row downloads, the launcher's --plan-only
#   report only: register_components() and the Kit-free unit tests (some may need a GPU or Kit)
set -uo pipefail
D=${DEXBENCH_WORKDIR:-/workspaces/dexbench_arena}
W=${WORK:-/workspace}
OUT=$W/ci_checks.txt; : >"$OUT"
say() { echo "$*" | tee -a "$OUT"; }
gate=0
check() {  # check <name> <gate|report> <command...>
  local name=$1 kind=$2; shift 2
  if "$@" >"$W/ci_$name.log" 2>&1; then say "PASS  $name"
  else say "FAIL  $name ($kind; tail of ci_$name.log below)"; tail -15 "$W/ci_$name.log" | sed 's/^/      /' | tee -a "$OUT"
       [ "$kind" = gate ] && gate=1; fi
}

say "image source ${DEXBENCH_IMAGE_REVISION:-?}; python $(/isaac-sim/python.sh -c 'import sys; print(sys.version.split()[0])')"
check hf_cli gate hf version
check gr00t_client gate /isaac-sim/python.sh -c "
from gr00t.policy.server_client import PolicyClient
import dexbench_arena_gr00t.policy.wuji2_gr00t_modality
from dexbench_arena_gr00t.policy import gr00t_joint_policy
print('GR00T client and DexBench modality imports passed')"

mkdir -p "$W/dexbench/assets" "$W/dexbench/outputs"
for d in assets outputs; do rm -rf "${D:?}/$d"; ln -s "$W/dexbench/$d" "$D/$d"; done
cd "$D" || exit 1
check download_assets gate ./scripts/download_assets.sh
check download_eval_rows gate ./scripts/download_datasets.sh --eval-conditions
say "inputs: $(du -sh "$W/dexbench/assets" | cut -f1) assets, $(du -sh "$W/dexbench/outputs" | cut -f1) eval rows"

mkdir -p outputs/configs
python3 - scripts/evaluation/eval_launch/examples/own_policy_local.yaml outputs/configs/render_check.yaml "$D" <<'EOF'
import sys, yaml
src, dst, root = sys.argv[1:]
c = yaml.safe_load(open(src)); c["model"]["checkpoint"] = root; c["backend"]["gpus"] = [0]
c["output"] = "outputs/eval/render-check"; yaml.safe_dump(c, open(dst, "w"), sort_keys=False)
EOF
check plan_only gate scripts/evaluation/eval_launch/launch.sh outputs/configs/render_check.yaml --plan-only
grep -iE 'unit|gpu-hour|wall' "$W/ci_plan_only.log" | head -8 | sed 's/^/      /' | tee -a "$OUT"

check register_components report /isaac-sim/python.sh -c \
  "import dexbench_arena; dexbench_arena.register_components(); print('registered')"
check unit_tests report timeout 2400 /isaac-sim/python.sh -m pytest -q -p no:cacheprovider source/dexbench_arena/tests
tail -3 "$W/ci_unit_tests.log" | sed 's/^/      /' | tee -a "$OUT"

[ "$gate" = 0 ] && say "CI CHECKS PASSED" || say "CI CHECKS FAILED"
exit "$gate"
