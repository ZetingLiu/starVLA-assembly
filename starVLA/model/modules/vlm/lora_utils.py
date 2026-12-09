"""Utilities for optional VLM backbone LoRA fine-tuning.

Keep PEFT imports inside enabled LoRA paths so the repository remains importable
when PEFT is not installed and LoRA is disabled.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Optional


DEFAULT_QWEN_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

# Backward-compatible name used by the earlier Qwen-only LoRA implementation.
DEFAULT_TARGET_MODULES = DEFAULT_QWEN_TARGET_MODULES

DEFAULT_VLM_MODULE_PATH = "qwen_vl_interface.model"
DEFAULT_ADAPTER_DIR_NAME = "vlm_lora_adapter"
LEGACY_ADAPTER_DIR_NAME = "qwen_lora_adapter"
_MISSING = object()


@dataclass(frozen=True)
class LoraSettings:
    enabled: bool = False
    adapter_path: Optional[str] = None
    adapter_name: str = "default"
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    bias: str = "none"
    target_modules: list[str] | str | None = None
    is_trainable: bool = True
    save_adapter_only: bool = False
    module_path: str = DEFAULT_VLM_MODULE_PATH
    adapter_dir_name: str = DEFAULT_ADAPTER_DIR_NAME
    task_type: Optional[str] = "CAUSAL_LM"
    modules_to_save: list[str] | None = None
    # Optional full checkpoint supplying frozen VLM weights for compact exports.
    base_checkpoint: Optional[str] = None

    def __post_init__(self) -> None:
        if self.target_modules is None:
            object.__setattr__(self, "target_modules", list(DEFAULT_QWEN_TARGET_MODULES))
        if not self.module_path:
            object.__setattr__(self, "module_path", DEFAULT_VLM_MODULE_PATH)
        if not self.adapter_dir_name:
            object.__setattr__(self, "adapter_dir_name", DEFAULT_ADAPTER_DIR_NAME)


def _get_value(container: Any, key: str, default: Any = None) -> Any:
    if container is None:
        return default
    if hasattr(container, "get"):
        try:
            return container.get(key, default)
        except Exception:
            pass
    if isinstance(container, dict):
        return container.get(key, default)
    try:
        return getattr(container, key)
    except AttributeError:
        return default


def _set_value(container: Any, key: str, value: Any) -> None:
    if isinstance(container, dict):
        container[key] = value
        return
    try:
        container[key] = value
        return
    except Exception:
        pass
    setattr(container, key, value)


def _get_nested(container: Any, path: Iterable[str], default: Any = None) -> Any:
    current = container
    for key in path:
        current = _get_value(current, key, default)
        if current is default:
            return default
    return current


def _ensure_child(container: Any, key: str) -> Any:
    child = _get_value(container, key, _MISSING)
    if child is not _MISSING and child is not None:
        return child

    if isinstance(container, SimpleNamespace):
        new_child: Any = SimpleNamespace()
    else:
        new_child = {}
    _set_value(container, key, new_child)
    return _get_value(container, key, new_child)


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _as_target_modules(value: Any) -> list[str] | str:
    if value is None:
        return list(DEFAULT_QWEN_TARGET_MODULES)
    if isinstance(value, str):
        value = value.strip()
        if value == "all-linear":
            return value
        return [module.strip() for module in value.split(",") if module.strip()]
    return [str(module).strip() for module in value if str(module).strip()]


def _as_optional_list(value: Any) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value or value.lower() in {"none", "null"}:
            return None
        return [item.strip() for item in value.split(",") if item.strip()]
    return [str(item).strip() for item in value if str(item).strip()]


def _lora_config_path(cfg: Any) -> tuple[str, str, str]:
    canonical = _get_nested(cfg, ("framework", "vlm", "lora"), default=_MISSING)
    if canonical is not _MISSING:
        return ("framework", "vlm", "lora")

    legacy = _get_nested(cfg, ("framework", "qwenvl", "lora"), default=_MISSING)
    if legacy is not _MISSING:
        return ("framework", "qwenvl", "lora")

    return ("framework", "vlm", "lora")


def _get_lora_config(cfg: Any) -> Any:
    return _get_nested(cfg, _lora_config_path(cfg), default=None)


def get_lora_settings(cfg: Any) -> LoraSettings:
    """Return normalized LoRA settings from VLM LoRA config.

    ``framework.vlm.lora`` is the canonical path. ``framework.qwenvl.lora`` is
    accepted as a compatibility fallback for existing configs and checkpoints.
    """

    lora_cfg = _get_lora_config(cfg)
    return LoraSettings(
        enabled=_as_bool(_get_value(lora_cfg, "enabled", False)),
        adapter_path=_get_value(lora_cfg, "adapter_path", None),
        adapter_name=str(_get_value(lora_cfg, "adapter_name", "default")),
        r=int(_get_value(lora_cfg, "r", 16)),
        alpha=int(_get_value(lora_cfg, "alpha", 32)),
        dropout=float(_get_value(lora_cfg, "dropout", 0.05)),
        bias=str(_get_value(lora_cfg, "bias", "none")),
        target_modules=_as_target_modules(_get_value(lora_cfg, "target_modules", None)),
        is_trainable=_as_bool(_get_value(lora_cfg, "is_trainable", True)),
        save_adapter_only=_as_bool(_get_value(lora_cfg, "save_adapter_only", False)),
        module_path=str(_get_value(lora_cfg, "module_path", DEFAULT_VLM_MODULE_PATH)),
        adapter_dir_name=str(_get_value(lora_cfg, "adapter_dir_name", DEFAULT_ADAPTER_DIR_NAME)),
        task_type=_get_value(lora_cfg, "task_type", "CAUSAL_LM"),
        modules_to_save=_as_optional_list(_get_value(lora_cfg, "modules_to_save", None)),
        base_checkpoint=_get_value(lora_cfg, "base_checkpoint", None),
    )


def is_lora_enabled(cfg: Any) -> bool:
    return get_lora_settings(cfg).enabled


def inject_lora_adapter_path(cfg: Any, adapter_path: str | Path, *, is_trainable: bool) -> None:
    """Inject an adapter path into the config path that LoRA settings use."""

    framework = _ensure_child(cfg, "framework")
    _, framework_key, lora_key = _lora_config_path(cfg)
    framework_section = _ensure_child(framework, framework_key)
    lora_section = _ensure_child(framework_section, lora_key)
    _set_value(lora_section, "enabled", True)
    _set_value(lora_section, "adapter_path", str(adapter_path))
    _set_value(lora_section, "is_trainable", is_trainable)


def update_lora_config(cfg: Any, **values: Any) -> None:
    framework = _ensure_child(cfg, "framework")
    _, framework_key, lora_key = _lora_config_path(cfg)
    section = _ensure_child(_ensure_child(framework, framework_key), lora_key)
    for key, value in values.items():
        _set_value(section, key, value)


def resolve_peft_adapter_dir(path: str | Path, adapter_name: str = "default") -> Path | None:
    """Resolve PEFT's named-adapter subdirectory, requiring actual metadata."""
    path = Path(path)
    candidates = [path / adapter_name, path] if adapter_name != "default" else [path]
    return next((p for p in candidates if (p / "adapter_config.json").is_file()), None)


def _dedupe_paths(paths: Iterable[Path]) -> list[Path]:
    seen = set()
    result = []
    for path in paths:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        result.append(path)
    return result


def resolve_vlm_lora_adapter_dir(
    pretrained_checkpoint: str | Path,
    adapter_dir_name: str = DEFAULT_ADAPTER_DIR_NAME,
    adapter_name: str = "default",
) -> Path | None:
    """Locate the PEFT adapter folder saved alongside supported checkpoints.

    Generic ``vlm_lora_adapter`` directories are preferred. Legacy
    ``qwen_lora_adapter`` directories remain load-compatible.
    """

    ckpt = Path(pretrained_checkpoint)
    candidates = [ckpt] if ckpt.is_dir() else []

    if ckpt.is_dir():
        candidates.extend(
            [
                ckpt / adapter_dir_name,
                ckpt / DEFAULT_ADAPTER_DIR_NAME,
                ckpt / LEGACY_ADAPTER_DIR_NAME,
            ]
        )

    stem = ckpt.stem
    for suffix in ("_pytorch_model", "_model"):
        if stem.endswith(suffix):
            base = stem[: -len(suffix)]
            candidates.extend(
                [
                    ckpt.with_name(f"{base}_{adapter_dir_name}"),
                    ckpt.with_name(f"{base}_{DEFAULT_ADAPTER_DIR_NAME}"),
                    ckpt.with_name(f"{base}_{LEGACY_ADAPTER_DIR_NAME}"),
                ]
            )

    if stem in {"pytorch_model", "model"}:
        candidates.extend(
            [
                ckpt.with_name(adapter_dir_name),
                ckpt.with_name(DEFAULT_ADAPTER_DIR_NAME),
                ckpt.with_name(LEGACY_ADAPTER_DIR_NAME),
            ]
        )

    candidates.extend(
        [
            ckpt.with_name(f"{stem}_{adapter_dir_name}"),
            ckpt.with_name(f"{stem}_{DEFAULT_ADAPTER_DIR_NAME}"),
            ckpt.with_name(f"{stem}_{LEGACY_ADAPTER_DIR_NAME}"),
        ]
    )

    for candidate in _dedupe_paths(candidates):
        resolved = resolve_peft_adapter_dir(candidate, adapter_name)
        if resolved is not None:
            return resolved
    return None


def resolve_qwen_lora_adapter_dir(pretrained_checkpoint: str | Path) -> Path | None:
    """Backward-compatible alias for the generic VLM adapter resolver."""

    return resolve_vlm_lora_adapter_dir(pretrained_checkpoint)


def _get_child(obj: Any, key: str) -> Any:
    if hasattr(obj, key):
        return getattr(obj, key)
    try:
        return obj[key]
    except Exception as exc:
        raise AttributeError(f"LoRA enabled, but `{type(obj).__name__}` has no child `{key}`") from exc


def _set_child(obj: Any, key: str, value: Any) -> None:
    try:
        setattr(obj, key, value)
        return
    except Exception:
        pass
    try:
        obj[key] = value
        return
    except Exception as exc:
        raise AttributeError(f"LoRA enabled, but cannot set child `{key}` on `{type(obj).__name__}`") from exc


def _resolve_module_path(root: Any, module_path: str) -> tuple[Any, str, Any]:
    parts = [part for part in module_path.split(".") if part]
    if not parts:
        raise ValueError("framework.vlm.lora.module_path must not be empty")

    parent = root
    for part in parts[:-1]:
        parent = _get_child(parent, part)
    attr = parts[-1]
    module = _get_child(parent, attr)
    if module is None:
        raise AttributeError(f"LoRA enabled, but `{module_path}` resolved to None")
    return parent, attr, module


def _task_type_value(task_type: Optional[str], TaskType: Any) -> Any:
    if task_type is None:
        return None
    task_type = str(task_type).strip()
    if not task_type or task_type.lower() in {"none", "null"}:
        return None
    return getattr(TaskType, task_type, task_type)


def _enable_lora_gradient_checkpointing(vlm_model: Any, cfg: Any, settings: LoraSettings, logger: Any) -> None:
    """Wire trainer.gradient_checkpointing to a trainable PEFT VLM."""

    enabled = _as_bool(_get_nested(cfg, ("trainer", "gradient_checkpointing"), default=False))
    if not (enabled and settings.is_trainable):
        return

    enable = getattr(vlm_model, "gradient_checkpointing_enable", None)
    if enable is None:
        raise ValueError(
            "trainer.gradient_checkpointing=true requires the LoRA VLM to implement "
            "gradient_checkpointing_enable()"
        )

    # Non-reentrant checkpointing supports frozen inputs and keyword arguments,
    # which is required for a frozen Qwen3-VL base with trainable LoRA weights.
    enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model_config = getattr(vlm_model, "config", None)
    for config_section in (model_config, getattr(model_config, "text_config", None)):
        if config_section is not None and hasattr(config_section, "use_cache"):
            config_section.use_cache = False
    if logger is not None:
        logger.info("Enabled VLM gradient checkpointing for LoRA training (use_reentrant=False).")


def apply_lora_to_vlm_backbone(vla_model: Any, cfg: Any, logger: Any = None) -> tuple[Any, LoraSettings]:
    """Wrap a configured VLM backbone module with a PEFT LoRA adapter."""

    settings = get_lora_settings(cfg)
    if not settings.enabled:
        return vla_model, settings

    parent, module_attr, base_vlm_model = _resolve_module_path(vla_model, settings.module_path)

    try:
        from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    except ImportError as exc:
        raise ImportError(
            "framework.vlm.lora.enabled=true requires the optional 'peft' package. "
            "Install it with the project requirements or disable LoRA."
        ) from exc

    if settings.adapter_path:
        # Remote PEFT model IDs remain supported; only local directories need
        # normalization for PEFT's non-default adapter-name layout.
        adapter_path = settings.adapter_path
        if Path(adapter_path).is_dir():
            adapter_path = resolve_peft_adapter_dir(adapter_path, settings.adapter_name)
            if adapter_path is None:
                raise FileNotFoundError(f"No adapter_config.json found in {settings.adapter_path}")
        wrapped_vlm_model = PeftModel.from_pretrained(
            base_vlm_model,
            str(adapter_path),
            adapter_name=settings.adapter_name,
            is_trainable=settings.is_trainable,
        )
        message = f"Loaded VLM LoRA adapter from {settings.adapter_path}"
    else:
        lora_kwargs = {
            "r": settings.r,
            "lora_alpha": settings.alpha,
            "lora_dropout": settings.dropout,
            "bias": settings.bias,
            "target_modules": settings.target_modules,
        }
        task_type = _task_type_value(settings.task_type, TaskType)
        if task_type is not None:
            lora_kwargs["task_type"] = task_type
        if settings.modules_to_save is not None:
            lora_kwargs["modules_to_save"] = settings.modules_to_save

        peft_config = LoraConfig(**lora_kwargs)
        wrapped_vlm_model = get_peft_model(
            base_vlm_model,
            peft_config,
            adapter_name=settings.adapter_name,
        )
        if not settings.is_trainable:
            for param in wrapped_vlm_model.parameters():
                param.requires_grad = False
        message = (
            "Initialized VLM LoRA adapter "
            f"path={settings.module_path}, name={settings.adapter_name}, r={settings.r}, alpha={settings.alpha}"
        )

    _enable_lora_gradient_checkpointing(wrapped_vlm_model, cfg, settings, logger)
    _set_child(parent, module_attr, wrapped_vlm_model)
    # An imported adapter can have a different rank/target set than the YAML
    # defaults. Persist its actual structure so a full checkpoint remains
    # loadable without the optional sibling adapter directory.
    peft_config = wrapped_vlm_model.peft_config[settings.adapter_name]
    task_type = peft_config.task_type
    targets = peft_config.target_modules
    update_lora_config(
        cfg, r=peft_config.r, alpha=peft_config.lora_alpha,
        dropout=peft_config.lora_dropout, bias=peft_config.bias,
        target_modules=sorted(targets) if isinstance(targets, set) else targets,
        modules_to_save=peft_config.modules_to_save,
        task_type=getattr(task_type, "value", task_type),
    )
    settings = get_lora_settings(cfg)
    if logger is not None:
        logger.info(message)
    return vla_model, settings


def apply_lora_to_qwen_vl_interface(vla_model: Any, cfg: Any, logger: Any = None) -> tuple[Any, LoraSettings]:
    """Backward-compatible alias for VLM backbone LoRA wrapping."""

    return apply_lora_to_vlm_backbone(vla_model, cfg, logger=logger)


def save_vlm_lora_adapter(
    vla_model: Any,
    output_dir: str,
    adapter_name: Optional[str] = None,
    module_path: str = DEFAULT_VLM_MODULE_PATH,
    state_dict: Optional[dict] = None,
) -> None:
    """Save the PEFT adapter attached to the configured VLM backbone module."""

    _, _, vlm_model = _resolve_module_path(vla_model, module_path)
    kwargs = {}
    if adapter_name:
        kwargs["selected_adapters"] = [adapter_name]
    if state_dict is not None:
        prefix = module_path + "."
        kwargs["state_dict"] = {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}
    vlm_model.save_pretrained(output_dir, **kwargs)


def save_qwen_lora_adapter(vla_model: Any, output_dir: str, adapter_name: Optional[str] = None) -> None:
    """Backward-compatible alias for saving VLM backbone LoRA adapters."""

    save_vlm_lora_adapter(vla_model, output_dir, adapter_name=adapter_name)
