"""Prioritize the missing bounded baseline, then resume the unchanged native pilot."""

import os
import subprocess
import time

from run_queue import ROOT, BASE, PYTHON, job

os.chdir(ROOT)
job('plain-bounded-summary', ['experiments/plain_bounded_summary.py', '--baseline-repo', str(BASE)])
job('analysis', ['experiments/analyze_experiments.py', '--baseline-repo', str(BASE)])
with (ROOT / 'artifacts/followups.log').open('a', buffering=1) as log:
    subprocess.run([PYTHON, 'experiments/run_followups.py', '--native-only'], cwd=ROOT,
                   stdout=log, stderr=subprocess.STDOUT, check=True)
print('REMAINING_COMPLETE', time.ctime(), flush=True)
