"""Run the frozen inference pilot, then validate and export its measured report."""

import os
from pathlib import Path
import subprocess
import sys
import time


root = Path(__file__).resolve().parents[1]
os.chdir(root)
output = root / 'artifacts/official-ratio-dev100-20261110'
output.mkdir(parents=True, exist_ok=True)
(output / 'controller.pid').write_text(str(os.getpid()) + '\n')
for script in ['experiments/official_ratio.py', 'experiments/analyze_official_ratio.py']:
    print('START', script, time.ctime(), flush=True)
    subprocess.run([sys.executable, script, '--baseline-repo', '/home/gpuworker2/slm-compaction-baselines'], check=True)
    print('DONE', script, time.ctime(), flush=True)
print('PILOT_COMPLETE', time.ctime(), flush=True)
