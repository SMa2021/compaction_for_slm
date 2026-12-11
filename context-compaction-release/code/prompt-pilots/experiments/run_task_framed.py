import os
from pathlib import Path
import subprocess
import sys
os.chdir(Path(__file__).resolve().parents[1])
for script in ['experiments/task_framed.py', 'experiments/analyze_task_framed.py']:
    subprocess.run([sys.executable, script], check=True)
print('PILOT_COMPLETE', flush=True)
