"""Validate imports, Blackwell BF16 backward, torchvision, and Piper video."""
import importlib
import ctypes
import os
import importlib.metadata
import json
import platform
from pathlib import Path

import numpy as np
import torch
import torchvision

root = Path(__file__).resolve().parents[2]
modules = [
    'transformers', 'peft', 'accelerate', 'diffusers', 'omegaconf',
    'av', 'cv2', 'pyarrow', 'pandas', 'pytorch3d.transforms',
    'starVLA.model.framework.VLM4A.QwenPI_v3',
    'starVLA.dataloader.lerobot_datasets',
    'starVLA.training.train_starvla',
]
for module in modules:
    importlib.import_module(module)
    print('IMPORT_OK', module, flush=True)
from starVLA.model.framework.base_framework import _auto_import_framework_modules
_auto_import_framework_modules()
print('FRAMEWORK_DISCOVERY_OK', flush=True)
assert torch.cuda.is_available()
assert torch.cuda.get_device_capability() == (12, 0)
assert torch.cuda.is_bf16_supported()
x = torch.randn(64, 64, device='cuda', dtype=torch.bfloat16, requires_grad=True)
y = x @ x.T
y.float().square().mean().backward()
assert torch.isfinite(x.grad).all()
q = torch.randn(2, 4, 32, 64, device='cuda', dtype=torch.bfloat16, requires_grad=True)
a = torch.nn.functional.scaled_dot_product_attention(q, q, q)
a.float().square().mean().backward()
assert torch.isfinite(q.grad).all()
boxes = torch.tensor([[0., 0., 10., 10.], [1., 1., 9., 9.]], device='cuda')
scores = torch.tensor([.9, .8], device='cuda')
assert torchvision.ops.nms(boxes, scores, .5).tolist() == [0]
print('BLACKWELL_BF16_BACKWARD_SDPA_NMS_OK', flush=True)
from starVLA.dataloader.gr00t_lerobot.video import get_frames_by_timestamps
piper = root / 'playground/Datasets/PIPER_DATA/piper_charger_300'
info = json.loads((piper / 'meta/info.json').read_text())
video = next((piper / 'videos/observation.images.main').rglob('*.mp4'))
frames = get_frames_by_timestamps(str(video), np.array([0., 1. / info['fps']]), video_backend='torchvision_av')
assert frames.shape == (2, 480, 640, 3), frames.shape
print('PIPER_VIDEO_DECODE_OK', frames.shape, flush=True)
nccl = ctypes.CDLL(os.path.join(os.environ['CONDA_PREFIX'], 'runtime/nccl/nvidia/nccl/lib/libnccl.so.2'))
nccl_version = ctypes.c_int()
assert nccl.ncclGetVersion(ctypes.byref(nccl_version)) == 0
nv = nccl_version.value
result = {
    'python': platform.python_version(),
    'packages': {p: importlib.metadata.version(p) for p in [
        'torch', 'torchvision', 'transformers', 'peft', 'accelerate',
        'diffusers', 'deepspeed', 'numpy', 'av', 'pyarrow', 'pytorch3d',
    ]},
    'torch_cuda': torch.version.cuda,
    'gpu': torch.cuda.get_device_name(),
    'compute_capability': list(torch.cuda.get_device_capability()),
    'nccl_runtime': [nv // 10000, (nv % 10000) // 100, nv % 100],
    'nccl_torch_headers': list(torch.cuda.nccl.version()),
    'dataset': str(piper.resolve()),
    'dataset_info': {k: info[k] for k in ['codebase_version', 'total_episodes', 'total_frames', 'fps']},
    'checks': ['imports', 'framework_discovery', 'bf16_backward', 'sdpa_backward', 'torchvision_nms', 'real_video_decode'],
}
(root / 'scripts/pro6000/environment-report.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
