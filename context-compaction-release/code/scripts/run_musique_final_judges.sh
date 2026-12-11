#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
project="$PWD"
base=/home/gpuworker2/slm-compaction-baselines
output="$project/artifacts/full-compaction-20261125/musique-final-judges-20261209"
export HF_HOME="$base/artifacts/hf-cache" HF_HUB_OFFLINE=1 TMPDIR="$project/artifacts/tmp"
export CPATH="$base/artifacts/python-dev/root/usr/include:$base/artifacts/python-dev/root/usr/include/python3.12${CPATH:+:$CPATH}"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$output"
trap 'result=$?; printf "%s\n" "$result" > "$output/exit-code.txt"' EXIT
exec 9>"$base/artifacts/mised-gpu.lock"
flock 9
active="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)"
[[ -z "$active" ]] || { echo 'GPU compute is active outside the lock.' >&2; exit 1; }
cd "$project/artifacts/full-compaction-20261125/source-snapshot"
"$base/.venv/bin/python" "$project/tools/evaluate_musique_final_judges.py" run
