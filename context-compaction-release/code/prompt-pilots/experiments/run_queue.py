"""Durable sequential GPU jobs; inspect logs and rerun this file after a failure."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
BASE = Path('/home/gpuworker2/slm-compaction-baselines')
PYTHON = str(BASE / '.venv/bin/python')


def job(name, arguments):
    output = ROOT / 'artifacts' / name
    output.mkdir(parents=True, exist_ok=True)
    print('START', name, time.ctime(), flush=True)
    with (output / 'queue-run.log').open('a', buffering=1) as log:
        subprocess.run([PYTHON] + arguments, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                       check=True, env=os.environ.copy())
    print('DONE', name, time.ctime(), flush=True)


def main():
    os.chdir(ROOT)
    (ROOT / 'artifacts/queue.pid').write_text(str(os.getpid()) + '\n')
    # The ongoing full A run owns the GPU first. No second inference process starts.
    while True:
        path = ROOT / 'artifacts/experiment-a/run.log'
        if path.exists() and '\nCOMPLETE 7251' in path.read_text():
            break
        if not Path('/proc/170535').exists():
            raise RuntimeError('A stopped without a completion marker; inspect before continuing')
        time.sleep(30)
    selected = json.loads((ROOT / 'artifacts/experiment-a/manifest.json').read_text())['selected_ids'][:128]
    selection = ROOT / 'artifacts/diagnostic-selected-ids.json'
    selection.write_text(json.dumps(selected, indent=2) + '\n')
    common = ['--baseline-repo', str(BASE)]
    job('b4-prompt-search', ['experiments/optimize_prompt.py'] + common)
    job('reader-4b-oracle', ['experiments/reader_instructions.py'] + common +
        ['--output', 'artifacts/reader-4b-oracle', '--selection', str(selection),
         '--contexts', 'oracle-support', '--variants', 'A1'])
    snapshot = BASE / 'artifacts/hf-cache/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a'
    while not (ROOT / 'artifacts/large-reader-download/run.log').exists() or 'COMPLETE' not in (ROOT / 'artifacts/large-reader-download/run.log').read_text():
        if not Path('/proc/170850').exists():
            raise RuntimeError('9B download stopped without completion marker')
        time.sleep(30)
    for name, context, variants in [
        ('reader-9b-summary', 'summary', ['A1', 'A2', 'A3']),
        ('reader-9b-full', 'full', ['A1']),
        ('reader-9b-oracle', 'oracle-support', ['A1']),
    ]:
        job(name, ['experiments/reader_instructions.py'] + common +
            ['--output', 'artifacts/' + name, '--selection', str(selection),
             '--model-config', 'configs/qwen35_9b.json', '--contexts', context,
             '--variants'] + variants)
    job('experiment-b', ['experiments/compactor_comparison.py'] + common)
    # Evidence probes and summary analysis are run after checking the completed B artifacts.
    print('QUEUE_COMPLETE', time.ctime(), flush=True)


if __name__ == '__main__':
    main()
