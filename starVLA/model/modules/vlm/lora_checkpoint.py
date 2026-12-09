"""Complete VLA checkpoints for LoRA training, independent of the trainer.

Compact checkpoints omit only the reproducible frozen VLM. All state outside
the PEFT module (including frozen parameters and buffers) is retained.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from .lora_utils import (
    LoraSettings,
    _resolve_module_path,
    get_lora_settings,
    resolve_peft_adapter_dir,
    resolve_vlm_lora_adapter_dir,
    save_vlm_lora_adapter,
    update_lora_config,
)

MANIFEST_NAME = "starvla_checkpoint.json"
NON_VLM_WEIGHTS = "non_vlm_model.pt"


def read_weights(path):
    if str(path).endswith(".safetensors"):
        from safetensors.torch import load_file

        return load_file(str(path))
    import torch

    return torch.load(path, map_location="cpu", weights_only=True)


def reloads_vlm(reload_modules, module_path):
    if not reload_modules:
        return True
    for path in (p.strip() for p in reload_modules.split(",") if p.strip()):
        if path == module_path or module_path.startswith(path + "."):
            return True
        if path.startswith(module_path + "."):
            raise ValueError("LoRA reload_modules must select the whole VLM module or its parent")
    return False


def compact_checkpoint_dir(path, settings: LoraSettings):
    """Accept a bundle, its named adapter child, or final_model/ container."""
    path = Path(path)
    candidates = [
        path, path.parent, path / settings.adapter_dir_name,
        path / "vlm_lora_adapter", path / "qwen_lora_adapter",
    ]
    return next((p for p in candidates if (p / MANIFEST_NAME).is_file()), None)


def read_compact_manifest(directory):
    directory = Path(directory)
    with (directory / MANIFEST_NAME).open() as stream:
        manifest = json.load(stream)
    if manifest.get("format") != "starvla_lora" or manifest.get("version") != 1:
        raise ValueError(f"Unsupported LoRA checkpoint manifest: {directory}")
    if manifest.get("non_vlm_weights") != NON_VLM_WEIGHTS:
        raise ValueError(f"Invalid non-VLM weights in {directory / MANIFEST_NAME}")
    if not (directory / NON_VLM_WEIGHTS).is_file():
        raise FileNotFoundError(f"Missing action/projector weights: {directory / NON_VLM_WEIGHTS}")
    adapter = resolve_peft_adapter_dir(directory, manifest["adapter_name"])
    if adapter is None or not any(
        (adapter / name).is_file() for name in ("adapter_model.safetensors", "adapter_model.bin")
    ):
        raise FileNotFoundError(f"Incomplete PEFT adapter in {directory}")
    return manifest, adapter


def save_compact_lora_checkpoint(model, directory, settings: LoraSettings, state_dict):
    """Publish a completion marker only after the adapter and action side exist."""
    import torch

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    # An interrupted overwrite must never masquerade as a complete checkpoint.
    (directory / MANIFEST_NAME).unlink(missing_ok=True)
    prefix = settings.module_path + "."
    non_vlm = {k: v for k, v in state_dict.items() if not k.startswith(prefix)}
    temporary_weights = directory / (NON_VLM_WEIGHTS + ".tmp")
    torch.save(non_vlm, temporary_weights)
    os.replace(temporary_weights, directory / NON_VLM_WEIGHTS)
    save_vlm_lora_adapter(
        model, str(directory), settings.adapter_name, settings.module_path, state_dict=state_dict
    )
    manifest = {
        "format": "starvla_lora", "version": 1,
        "module_path": settings.module_path,
        "adapter_name": settings.adapter_name,
        "non_vlm_weights": NON_VLM_WEIGHTS,
        "base_checkpoint": settings.base_checkpoint,
    }
    temporary_manifest = directory / (MANIFEST_NAME + ".tmp")
    temporary_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    os.replace(temporary_manifest, directory / MANIFEST_NAME)


@dataclass
class CheckpointLoad:
    state_dict: dict
    wrap_before_load: bool
    compact: bool = False
    adapter_dir: Path | None = None


def prepare_lora_checkpoint(cfg, checkpoint_path, *, is_trainable, reload_modules=None):
    """Determine the key layout before any weight load; checkpoint wins over init."""
    settings = get_lora_settings(cfg)
    checkpoint = Path(checkpoint_path)
    loads_vlm = reloads_vlm(reload_modules, settings.module_path)
    if checkpoint.is_dir():
        directory = compact_checkpoint_dir(checkpoint, settings)
        if directory is None:
            raise ValueError(
                f"{checkpoint} is not a complete VLA checkpoint: missing {MANIFEST_NAME}. "
                "A legacy PEFT-only export has no action/projector weights. Use "
                "framework.vlm.lora.adapter_path for adapter initialization, or a full VLA checkpoint."
            )
        manifest, adapter = read_compact_manifest(directory)
        if manifest["module_path"] != settings.module_path:
            raise ValueError("Checkpoint VLM module_path does not match the configured framework")
        if loads_vlm:
            update_lora_config(
                cfg, adapter_path=str(adapter), adapter_name=manifest["adapter_name"],
                base_checkpoint=manifest.get("base_checkpoint"), is_trainable=is_trainable,
            )
        state_dict = read_weights(directory / NON_VLM_WEIGHTS)
        if any(k.startswith(settings.module_path + ".") for k in state_dict):
            raise ValueError(f"Non-VLM checkpoint unexpectedly contains VLM weights: {directory}")
        return CheckpointLoad(state_dict, True, True, adapter if loads_vlm else None)

    state_dict = read_weights(checkpoint)
    wrapped = any(k.startswith(settings.module_path + ".base_model.model.") for k in state_dict)
    if loads_vlm:
        if wrapped:
            adapter = resolve_vlm_lora_adapter_dir(checkpoint, settings.adapter_dir_name, settings.adapter_name)
            # A full checkpoint is authoritative. Never fall back to a stale
            # adapter_path, even when the sibling adapter has been removed.
            update_lora_config(cfg, adapter_path=str(adapter) if adapter else None, is_trainable=is_trainable)
        update_lora_config(cfg, base_checkpoint=str(checkpoint.resolve()))
    return CheckpointLoad(state_dict, wrapped)


def restore_compact_base(model, cfg):
    """Restore W0 from a full initialization checkpoint, when base_vlm is insufficient.

    A run initialized/resumed from full VLA weights may have a fine-tuned W0.
    Keep that full checkpoint as an explicit dependency instead of silently
    replacing its base with the original Hugging Face model.
    """
    settings = get_lora_settings(cfg)
    if not settings.base_checkpoint:
        return
    state = read_weights(settings.base_checkpoint)
    prefix = settings.module_path + "."
    base_state = {}
    for key, value in state.items():
        if not key.startswith(prefix):
            continue
        key = key[len(prefix):]
        if key.startswith("base_model.model."):
            key = key[len("base_model.model."):]
            if ".lora_" in key or ".modules_to_save." in key:
                continue
            key = key.replace(".base_layer.", ".").replace(".original_module.", ".")
        base_state[key] = value
    _, _, base = _resolve_module_path(model, settings.module_path)
    base.load_state_dict(base_state, strict=True)


def load_checkpoint_weights(model, state_dict, *, reload_modules=None, omitted_prefix=None):
    """Allow only deliberate omissions; action-side missing keys are always errors."""
    paths = [p.strip() for p in reload_modules.split(",") if p.strip()] if reload_modules else []
    model_keys = set(model.state_dict())
    for path in paths:
        if not any(k.startswith(path + ".") for k in model_keys):
            raise ValueError(f"reload_modules path has no state: {path}")

    def selected(key):
        return (not paths or any(key.startswith(p + ".") for p in paths)) and (
            omitted_prefix is None or not key.startswith(omitted_prefix)
        )

    expected = {k for k in model_keys if selected(k)}
    supplied = {k: v for k, v in state_dict.items() if selected(k)}
    missing = expected - supplied.keys()
    unexpected = supplied.keys() - expected
    if missing or unexpected:
        raise RuntimeError(
            f"Checkpoint key mismatch: missing={sorted(missing)[:10]}, unexpected={sorted(unexpected)[:10]}"
        )
    model.load_state_dict(supplied, strict=not paths and omitted_prefix is None)


def validate_loaded_adapter(model, cfg, adapter_dir):
    """PEFT can warn and continue on missing tensors; VLA restore must fail."""
    from peft import get_peft_model_state_dict
    from peft.utils.save_and_load import load_peft_weights

    settings = get_lora_settings(cfg)
    _, _, vlm = _resolve_module_path(model, settings.module_path)
    expected = set(get_peft_model_state_dict(vlm, adapter_name=settings.adapter_name))
    supplied = set(load_peft_weights(str(adapter_dir), device="cpu"))
    if expected != supplied:
        raise RuntimeError(
            f"Incomplete LoRA adapter: missing={sorted(expected - supplied)[:10]}, "
            f"unexpected={sorted(supplied - expected)[:10]}"
        )
