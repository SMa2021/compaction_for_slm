#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
base=/home/gpuworker2/slm-compaction-baselines
py="$base/.venv/bin/python"
root="$PWD/artifacts/full-compaction-20261125/feedback-revision-20261128"
export HF_HOME="$base/artifacts/hf-cache" HF_HUB_OFFLINE=1 TMPDIR="$PWD/artifacts/tmp"
export CPATH="$base/artifacts/python-dev/root/usr/include:$base/artifacts/python-dev/root/usr/include/python3.12${CPATH:+:$CPATH}"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$root"
trap 'result=$?; printf "%s\n" "$result" > "$root/exit-code.txt"' EXIT
exec 9>"$base/artifacts/mised-gpu.lock"
echo FEEDBACK_REVISION_WAITING_FOR_GPU
flock 9
active="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)"
[[ -z "$active" ]] || { echo 'GPU compute is active outside the lock.' >&2; exit 1; }
"$py" -m unittest discover -s tests -p 'test_feedback_revision.py' -v > "$root/unit-tests.log" 2>&1
"$py" -m tools.launch_feedback_revision run
