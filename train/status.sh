#!/bin/bash
# Read-only status of a train/run_gpu.sh run, short enough to read in one screenshot.
# Prints no secret values: only whether each environment variable is set.
#   git -C /workspace/repo pull -q; bash /workspace/repo/train/status.sh
W=${WORK:-/workspace}
L=$W/logs

echo "== run_gpu.log"
tail -5 "$L/run_gpu.log" 2>/dev/null | cut -c1-150

echo "== training"
if [ -f "$L/train.log" ]; then
  T=$(tail -c 300000 "$L/train.log" | tr '\r' '\n')
  n=$(for p in /proc/[0-9]*; do tr '\0' ' ' < "$p/cmdline" 2>/dev/null; echo; done | grep -c '[t]rain_head.py')
  echo "train_head.py processes: $n"
  echo "progress: $(grep -E '[0-9]+/[0-9]+ \[' <<<"$T" | tail -1 | sed 's/^ *//' | cut -c1-150)"
  grep -oE "\{'loss': [^}]*\}" <<<"$T" | tail -3 | cut -c1-150
  grep -E 'Traceback|Error|out of memory|Killed' <<<"$T" | tail -3 | cut -c1-150
  echo "(train.log last line) $(grep -v '^\s*$' <<<"$T" | tail -1 | cut -c1-150)"
else
  echo "no train.log yet"
fi

echo "== GPU (util, mem used/total, temp)"
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader

echo "== checkpoints"
ls -d "$W"/out/checkpoint-* 2>/dev/null || echo none

echo "== env (set / MISSING)"
for v in RUNPOD_API_KEY RUNPOD_POD_ID HF_TOKEN OUT_REPO; do
  tr '\0' '\n' < /proc/1/environ | grep -q "^$v=." && echo "$v set" || echo "$v MISSING"
done

echo "== disk"; df -h "$W" | tail -1
du -sh "$W"/raw "$W"/prep "$W"/out/checkpoint-* "$W"/package 2>/dev/null | tr '\n' ' '; echo
date -u '+now %F %TZ'
