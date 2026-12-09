"""Download the exact Qwen3-VL revision used in this environment."""
import hashlib
import json
from pathlib import Path
from huggingface_hub import snapshot_download

root = Path(__file__).resolve().parents[2]
path = snapshot_download(
    'Qwen/Qwen3-VL-4B-Instruct',
    revision='ebb281ec70b05090aa6165b016eac8ec08e71b17',
    local_dir=root / 'playground/Pretrained_models/Qwen3-VL-4B-Instruct',
    allow_patterns=['*.json', '*.txt', '*.safetensors', '*.jinja'],
    max_workers=2,
)
print(path)

manifest = json.loads((root / 'scripts/pro6000/model-files.json').read_text())
for entry in manifest:
    file = Path(path) / entry['file']
    assert file.stat().st_size == entry['bytes'], file
    digest = hashlib.sha256()
    with file.open('rb') as stream:
        while chunk := stream.read(16 * 1024 * 1024):
            digest.update(chunk)
    assert digest.hexdigest() == entry['sha256'], file
    print('MODEL_SHA256_OK', file.name, flush=True)
