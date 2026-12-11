"""Entry point: prefer the frozen runtime, then find only new revision modules."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path.cwd()))
from feedback_revision.runner import main

if __name__ == '__main__':
    main()
