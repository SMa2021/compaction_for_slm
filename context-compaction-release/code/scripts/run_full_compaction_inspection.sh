#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
base=/home/gpuworker2/slm-compaction-baselines
py="$base/.venv/bin/python"
root="$PWD/artifacts/full-compaction-20261125"
export HF_HOME="$base/artifacts/hf-cache" HF_HUB_OFFLINE=1 TMPDIR="$PWD/artifacts/tmp"
export CPATH="$base/artifacts/python-dev/root/usr/include:$base/artifacts/python-dev/root/usr/include/python3.12${CPATH:+:$CPATH}"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$root" "$TMPDIR"
trap 'status=$?; printf "%s\n" "$status" > "$root/inspection-exit-code.txt"' EXIT
exec 9>"$base/artifacts/mised-gpu.lock"
echo WAITING_FOR_GPU_LOCK
flock 9
active="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)"
[[ -z "$active" ]] || { echo 'GPU compute is active outside the lock.' >&2; exit 1; }
"$py" -m unittest discover -s tests -p 'test_full_compaction_training.py' -v > "$root/unit-tests.log" 2>&1
snapshot="$root/source-snapshot"
if [[ ! -d "$snapshot" ]]; then
  building="$root/source-snapshot-building"
  mkdir -p "$building"
  for folder in full_compaction_training compaction_dpo compaction_dpo_independent compaction_dpo_branches judge_training slm_baselines mised_baselines tools configs experiments/retrieval_memory; do
    mkdir -p "$building/$folder"
    cp "$folder/"*.py "$building/$folder/" 2>/dev/null || [[ "$folder" == configs ]]
  done
  [[ ! -f experiments/__init__.py ]] || cp experiments/__init__.py "$building/experiments/"
  cp configs/mised_qwen35_4b.json configs/full_compaction_*_20261125.json "$building/configs/"
  ln -s "$PWD/artifacts" "$building/artifacts"
  mv "$building" "$snapshot"
fi
cd "$snapshot"
"$py" -m full_compaction_training.data retrieve --inspection
for arm in qwen gpt nll; do
  echo "INSPECTION_ARM_START $arm"
  if [[ "$arm" == gpt ]]; then
    "$py" -m tools.with_gpu_openai_key "$py" -m full_compaction_training --config "configs/full_compaction_${arm}_20261125.json" --inspection --api-budget-usd 10
  else
    "$py" -m full_compaction_training --config "configs/full_compaction_${arm}_20261125.json" --inspection
  fi
  echo "INSPECTION_ARM_COMPLETE $arm"
done
"$py" -m full_compaction_training.report
echo THREE_ARM_INSPECTION_COMPLETE
