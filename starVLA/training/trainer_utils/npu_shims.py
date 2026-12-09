"""NPU-only torch 2.1 shims that must run *after* transfer_to_npu."""

import torch


def apply_npu_fp16_autocast_shim():
    """Remap autocast(dtype=bfloat16) -> float16.

    torch_npu 2.1.0 AMP only supports float16; a bfloat16 request is silently
    disabled.  Must sit *outside* transfer_to_npu's cuda->npu rewrite
    (functools.wraps copies our flag onto that wrapper, so we re-wrap when
    ``__wrapped__`` is present).
    """
    existing = torch.autocast
    if getattr(existing, "_starvla_npu_fp16_shim", False) and not hasattr(existing, "__wrapped__"):
        return existing

    def _npu_autocast(*args, **kwargs):
        if kwargs.get("dtype") is torch.bfloat16:
            kwargs["dtype"] = torch.float16
        elif len(args) >= 2 and args[1] is torch.bfloat16:
            args = (args[0], torch.float16) + tuple(args[2:])
        return existing(*args, **kwargs)

    _npu_autocast._starvla_npu_fp16_shim = True
    torch.autocast = _npu_autocast
    return _npu_autocast
