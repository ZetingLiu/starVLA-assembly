# VLM LoRA training and checkpoints

`starVLA/training/train_starvla.py` can train PEFT LoRA adapters on the VLM
while training the action head and projectors normally. PEFT is optional when
LoRA is disabled. `requirements.txt` and `requirements-ascend-npu.txt` pin
PEFT 0.21.0 for LoRA-enabled training and inference.

## Configuration and launch

The Piper recipe is `examples/piper/train_files/starvla_piper_charger_lora.yaml`:

```yaml
framework:
  vlm:
    lora:
      enabled: true
      r: 16
      alpha: 32
      dropout: 0.05
      bias: none
      target_modules: q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj
      module_path: qwen_vl_interface.model
      adapter_path: null
      adapter_name: default
      adapter_dir_name: vlm_lora_adapter
      is_trainable: true
      save_adapter_only: true
      task_type: CAUSAL_LM
trainer:
  freeze_modules: qwen_vl_interface
  learning_rate:
    base: 1.0e-5
    qwen_vl_interface: 1.0e-5
    action_model: 1.0e-4
    project_layers: 1.0e-5
```

`framework.qwenvl.lora` remains a legacy fallback. `adapter_name` and
`adapter_dir_name` may be customized. `adapter_path` initializes an adapter;
it is not a complete VLA checkpoint. For PEFT non-default names, either the
export root or its named adapter child can be passed.

For this fork, launch with the YAML explicitly:

```bash
bash src/train.sh -config examples/piper/train_files/starvla_piper_charger_lora.yaml
```

The upstream `examples/common/vlm_lora_args.sh` and `VLM_LORA_*` launcher
integration were not migrated. Set YAML entries or the existing dotlist CLI
arguments instead. Other trainers (VLM-only/co-training) are not wired to this
checkpoint path. Non-Qwen backbones require a compatible PEFT module, target
names, module path and task type; they have not been validated by the Piper tests.

## Complete VLA checkpoints

`save_adapter_only: false` saves the full VLA state plus a sibling PEFT export:

- `checkpoints/steps_N_pytorch_model.pt` or `steps_N_model.safetensors`
- `checkpoints/steps_N_vlm_lora_adapter/`
- `final_model/pytorch_model.pt` or `final_model/model.safetensors`
- `final_model/vlm_lora_adapter/`

Despite its historical name, **`save_adapter_only: true` now writes a compact
VLA checkpoint**, not a PEFT-only export. It omits the reproducible frozen VLM
base but retains every parameter and buffer outside the wrapped VLM:

```text
checkpoints/steps_N_vlm_lora_adapter/
  adapter_config.json
  adapter_model.safetensors
  non_vlm_model.pt             # action head, projectors, other non-VLM state
  starvla_checkpoint.json      # format version and completion marker
```

For a non-default adapter name, PEFT files live in a child folder of that name;
`non_vlm_model.pt` and the manifest stay at the checkpoint root. The final
compact checkpoint is `final_model/<adapter_dir_name>/`.

Keep the run's `config.yaml` and `dataset_statistics.json` with checkpoints.
The loader finds these beside the checkpoint or in its run ancestors. The
configured `framework.qwenvl.base_vlm` must remain available. If the VLM was
initialized/resumed from a full VLA checkpoint, the compact manifest also records
that full checkpoint as `base_checkpoint`; retain it so the exact frozen W0 can
be reconstructed. For relocation, update that reference and the base model path.
A missing base dependency raises an error.

A compact checkpoint includes large action-side weights: it is not a 30 MB
artifact. For the documented approximate counts, 30.8M fp32 LoRA parameters
alone occupy about 123 MB, and 633M fp32 action/projector parameters occupy about
2.53 GB (decimal units, excluding metadata). Use actual tensor counts/dtypes for
capacity planning.

## Restore and inference

`trainer.is_resume=true` selects the highest complete step, supports custom
adapter directory/name settings, and prefers a full file when both forms exist
at that step. Incomplete compact bundles are skipped. A latest legacy pure
adapter export without matching full VLA weights causes an explicit error,
instead of silently restarting the action head.

Resume checkpoints take precedence over initialization `adapter_path`. Full
LoRA checkpoints are wrapped before loading even without a sibling adapter;
ordinary pretrained VLA weights load before wrapping. `reload_modules` restricts
weight restoration; an action-only reload does not replace the initialized VLM
adapter. Select the whole VLM module or its parent when reloading the VLM.

```python
from starVLA.model.framework.base_framework import baseframework

model = baseframework.from_pretrained(
    "playground/Checkpoints/<run>/checkpoints/steps_5000_vlm_lora_adapter"
)
model.eval()
```

Full `.pt`/`.safetensors` paths and final compact directories are also accepted.
Full checkpoints must match all model keys; compact checkpoints must contain all
non-VLM keys and all adapter tensors. Missing action/projector weights are errors.

Legacy PEFT-only directories remain usable as `framework.vlm.lora.adapter_path`
for a new run. They cannot reconstruct a jointly trained policy: old missing
action/projector weights cannot be recovered from the adapter.

Both full and compact modes restore model weights and the training step/schedule.
Neither mode saves optimizer moments, RNG state or the data iterator; continuation
is not bitwise-identical optimizer-state resume.

## Optimizer and dtype

The trainer freezes requested modules, applies PEFT, and rebuilds the shared
optimizer so adapter parameters are included. Both named and fallback LR groups
filter `requires_grad`; removing the VLM freeze pattern from optimizer grouping
does not re-enable base weights. The shared optimizer uses `fused=False` and
materializes scheduler keyword arguments for `AccessTrackedConfig`.

With default PEFT behavior, an fp16 VLM base has fp32 LoRA parameters. This is
intentional; adapters do not need to match the base dtype. No forced adapter
half conversion is applied. LoRA rank restricts update rank, not the size of
behavior changes, and does not guarantee preservation of general VLM ability.
`alpha=2*r` is a tuning starting point, not a mandatory relation.

For trainable LoRA, `trainer.gradient_checkpointing: true` now enables
Transformers gradient checkpointing on the wrapped VLM with
`use_reentrant=False`; QwenPI_v3 also disables the unused KV cache in its VLM
encoding forward. This is the memory-saving setting used by the Piper LoRA
recipe. It trades additional recomputation for lower activation memory.

The optional ZeRO-1 recipe is available in
`starVLA/config/deepseeds/deepspeed_lora_zero1.yaml`. It enables bf16 and is not
an automatically compatible replacement for the current Ascend fp16 recipe.
ZeRO-1 partitions optimizer states; ZeRO-2 additionally partitions gradients.

## Regression tests and limits

```bash
STARVLA_DISABLE_DEEPSPEED=1 WANDB_MODE=disabled \
  python -m unittest discover -s tests -p 'test_vlm_lora_checkpoint.py'
```

Tests use tiny CPU models and real PEFT serialization, without downloads or a
training loop. They cover full/compact save and load, named adapters, custom
directories, strict missing-key failures, full checkpoint precedence, frozen
base provenance, trainer save/resume/final hooks, and optimizer grouping/dtypes.
The CPU checks do not establish NPU kernel or multi-rank DeepSpeed correctness;
those runtime configurations still need separate integration validation.
