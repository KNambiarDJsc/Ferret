# Adapter (PEFT/LoRA) validation

See also [docs/checkpoint-validation.md](checkpoint-validation.md) for the file-level checks
(`adapter_config.json` + weight file consistency) that run without `peft` installed.

## The failure mode this exists for

A LoRA adapter's `target_modules` is a list of substrings/suffixes matched against module
names in the base model. If none of them match — a naming mismatch between what the config
author expected (`"query"`, `"value"`) and what the actual model calls them
(`"q_proj"`, `"v_proj"`) — `peft` will not raise an error. It will silently attach the adapter
to nothing. Training proceeds, loss moves (from whatever else is trainable, or doesn't move at
all), and the fine-tune has zero effect. `fixtures/adapter_not_attached/reproduce.py` is a
minimal, runnable reproduction of exactly this.

## `check_adapter_targets` (`checks/adapter.py`)

Given a model object, this checks (duck-typed on `.peft_config` so it works with any
PEFT-like object, not only a real `peft.PeftModel`):

```python
from ferret.checks.adapter import check_adapter_targets
from ferret.checks.base import CheckContext
from ferret.config import FerretConfig

ctx = CheckContext(config=FerretConfig.default(), model=peft_model)
findings = check_adapter_targets(ctx)
```

For each adapter in `model.peft_config`, it collects every module name in the model
(`model.named_modules()`) and checks whether any of them end with or exactly match one of the
declared `target_modules`. Zero matches → `ADAPTER_NOT_ATTACHED` (failed) with the requested
targets in `observations` so you can compare them against the real module names directly.

## Base-model identity and rank/dtype metadata

At the file level, `inspect_adapter` (`artifacts/adapters.py`) checks:

- `base_model_name_or_path` is present in `adapter_config.json` (warns if missing — adapter
  provenance becomes unverifiable without it).
- The weight file actually contains `lora_A`/`lora_B` tensors (warns if not — "is this really
  a LoRA adapter?").
- `lora_A` tensor rank dimensions match the configured `r` (warns on mismatch).

## Merge and reload verification

`ferret compare --base DIR --adapter DIR --merged DIR` runs structural checks on all three
directories today. Full behavioral verification — does `base + adapter` produce the same
output as `merged`, and does reloading either into a fresh base model preserve behavior —
requires `transformers`/`peft` and, in this release, an explicit model factory via the Python
API (`ferret.artifacts.roundtrip`); see [docs/limitations.md](limitations.md) for exactly
what's automatic today versus what needs a few lines of glue code.
