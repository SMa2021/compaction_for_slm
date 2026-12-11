"""Wait for the primary queue, then run frozen evaluation diagnostics and reports."""

import os
import argparse
from pathlib import Path
import time

from run_queue import ROOT, BASE, job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-only', action='store_true')
    args = parser.parse_args()
    os.chdir(ROOT)
    while 'QUEUE_COMPLETE' not in (ROOT / 'artifacts/queue.log').read_text():
        pid = int((ROOT / 'artifacts/queue.pid').read_text())
        if not Path(f'/proc/{pid}').exists():
            raise RuntimeError('Primary queue stopped; inspect failure before follow-ups')
        time.sleep(30)
    if not args.native_only:
        job('reader-9b-new-memories', ['experiments/larger_compacted_reader.py'])
        job('evidence-probes', ['experiments/evidence_probes.py', '--baseline-repo', str(BASE)])
        job('analysis', ['experiments/analyze_experiments.py', '--baseline-repo', str(BASE)])
    bounded_log = ROOT / 'artifacts/plain-bounded-summary/queue-run.log'
    if bounded_log.exists() and 'COMPLETE 128' in bounded_log.read_text().splitlines():
        for size in ['4b', '9b']:
            name = f'reader-{size}-plain-bounded'
            job(name, ['experiments/read_saved_memory.py', '--output', 'artifacts/' + name,
                       '--config', f'configs/qwen35_{size}.json'])
        job('analysis', ['experiments/analyze_experiments.py', '--baseline-repo', str(BASE)])
    job('native-thinking-pilot', ['experiments/native_thinking_pilot.py', '--baseline-repo', str(BASE)])
    job('analysis', ['experiments/analyze_experiments.py', '--baseline-repo', str(BASE)])
    print('FOLLOWUPS_COMPLETE', time.ctime(), flush=True)


if __name__ == '__main__':
    main()
