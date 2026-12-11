"""Download the pinned public larger reader without using account credentials."""
import json
from pathlib import Path
from huggingface_hub import snapshot_download

config = json.loads(Path('configs/qwen35_9b.json').read_text())
path = snapshot_download(
    config['model'], revision=config['revision'], token=False,
    allow_patterns=['*.json', '*.safetensors', '*.jinja', '*.txt'], max_workers=4,
)
print('COMPLETE', path, flush=True)
