"""Bridge torch 2.1.x -> transformers>=4.53 pytree / AMP API gaps.

transformers 4.53+ calls the public ``torch.utils._pytree.register_pytree_node``
(torch >= 2.2) with a ``serialized_type_name`` kwarg.  This Ascend image ships
torch 2.1.0, whose ``_pytree`` only exposes the private ``_register_pytree_node``
with a *different* signature, so ``import transformers`` (and therefore
``import torch_npu``, which pulls in ``torch.onnx -> transformers``) would
otherwise raise ``AttributeError: module 'torch.utils._pytree' has no attribute
'register_pytree_node'``.

Loaded automatically by Python's ``site`` module at startup.  Copied into the
conda env site-packages by ``scripts/setup_ascend_npu.sh``.

Autocast dtype remapping is applied here so *any* process gets it, then applied
again in ``train_starvla.py`` *after* ``transfer_to_npu`` so the outermost
wrapper remaps bfloat16 -> float16 *before* the cuda->npu device rewrite.
"""

import torch.utils._pytree as _pytree

if not hasattr(_pytree, "register_pytree_node"):
    _orig_register = _pytree._register_pytree_node

    def register_pytree_node(
        typ,
        flatten_fn,
        unflatten_fn,
        *,
        serialized_type_name=None,
        to_dumpable_context=None,
        from_dumpable_context=None,
        flatten_with_keys_fn=None,
        **kwargs,
    ):
        # torch 2.1's private API drops the serialized_type_name / flatten_with_keys_fn
        # args, but otherwise matches the flatten/unflatten contract transformers relies on.
        return _orig_register(
            typ,
            flatten_fn,
            unflatten_fn,
            to_dumpable_context=to_dumpable_context,
            from_dumpable_context=from_dumpable_context,
        )

    _pytree.register_pytree_node = register_pytree_node


# torch.compiler.is_compiling (torch 2.4+): transformers 4.57 image processors call
# it unconditionally in `image_processing_utils_fast.py`; torch 2.1 lacks it.
import torch

if not hasattr(torch.compiler, "is_compiling"):
    torch.compiler.is_compiling = lambda: False


def _apply_npu_fp16_autocast_shim():
    """Remap autocast(dtype=bfloat16) -> float16.

    torch_npu 2.1.0 AMP only supports float16; a bfloat16 request is silently
    disabled.  Idempotent: skips if this process already wrapped autocast.
    Must be invoked *after* ``transfer_to_npu`` so this wrapper sits outside
    the cuda->npu argument rewrite.
    """
    existing = torch.autocast
    # Skip only when we are already the *outermost* wrapper. transfer_to_npu
    # uses functools.wraps, which copies this flag onto its wrapper — that
    # case still needs a fresh outer remap (dtype before cuda->npu rewrite).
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


# Early wrap so eval / ad-hoc scripts that never import train_starvla still remap.
# train_starvla.py re-applies after transfer_to_npu (that wrap strips this flag).
_apply_npu_fp16_autocast_shim()
