#!/usr/bin/env python3
"""Quick smoke test for starVLA on Ascend NPU."""

from __future__ import annotations

import importlib
import sys


def check(name: str, module: str | None = None) -> bool:
    mod = module or name
    try:
        importlib.import_module(mod)
        print(f"[OK]   {name}")
        return True
    except Exception as exc:
        print(f"[FAIL] {name}: {exc}")
        return False


def main() -> int:
    print("=== Python ===")
    print(f"version: {sys.version.split()[0]}")

    print("\n=== Core deps ===")
    ok = True
    for pkg in [
        "torch",
        "torch_npu",
        "transformers",
        "accelerate",
        "deepspeed",
        "omegaconf",
        "tyro",
        "qwen_vl_utils",
        "starVLA",
    ]:
        ok &= check(pkg)

    print("\n=== NPU ===")
    import torch
    import torch_npu  # noqa: F401

    print(f"torch: {torch.__version__}")
    print(f"npu available: {torch.npu.is_available()}")
    if torch.npu.is_available():
        print(f"npu count: {torch.npu.device_count()}")
        x = torch.randn(2, 2, device="npu:0")
        y = x @ x
        print(f"matmul on npu:0 -> shape {tuple(y.shape)}")

    print("\n=== starVLA ===")
    from starVLA.model.tools import has_flash_attn

    print(f"has_flash_attn (npu or gpu): {has_flash_attn()}")

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
