# Fixtures

Each directory here is a standalone, runnable reproduction of one failure pattern (or, for
`valid_training/`, the passing control case). Run any of them directly:

```bash
python fixtures/zero_supervision/reproduce.py
```

or via the CLI:

```bash
ferret reproduce fixtures/zero_supervision
```

`reproduce.py` prints each finding and exits non-zero while the bug is still detected, zero
once it's fixed (`valid_training/reproduce.py` is the inverse: it exits zero when everything
is healthy). See `ferret.catalog.registry.CATALOG` for the finding code and one-line
description each fixture maps to, and `tests/regression/` for tests exercising these directly
(including `test_mutation_guards.py`, which proves the relevant check is actually load-bearing
by disabling it and confirming the bug then goes undetected).

| Fixture | Finding code | What it demonstrates |
|---|---|---|
| `valid_training/` | — (control) | A correct training loop — used to contrast against the rest |
| `zero_supervision/` | `ZERO_EFFECTIVE_SUPERVISION` | Every label is the ignored id |
| `suspicious_mask/` | `SUSPICIOUS_SUPERVISION_RATIO` | Almost all labels ignored |
| `tokenizer_mismatch/` | `TOKENIZER_MODEL_MISMATCH` | Tokenizer vocab larger than the model's embedding table |
| `adapter_not_attached/` | `ADAPTER_NOT_ATTACHED` | LoRA `target_modules` match nothing |
| `no_gradient/` | `NO_GRADIENT` | A `.detach()` severs part of the model from the loss |
| `no_parameter_update/` | `NO_PARAMETER_UPDATE` | A trainable parameter is never given to the optimizer |
| `frozen_parameter_changed/` | `FROZEN_PARAMETER_CHANGED` | A buggy EMA/averaging line moves a frozen parameter |
| `nonfinite_gradient/` | `NONFINITE_GRADIENT` | A near-zero denominator explodes the gradient to NaN |
| `nan_loss/` | `NAN_LOSS` | `cross_entropy` on an all-ignored batch returns NaN |
| `checkpoint_roundtrip/` | `CHECKPOINT_RELOAD_DIVERGENCE` | A saved checkpoint reloads cleanly but behaves differently (a dropped buffer) |
| `missing_shard/` | `MISSING_SHARD` | A multi-shard index references a shard file that doesn't exist |
| `malformed_manifest/` | `MALFORMED_ARTIFACT` | Model weights present with no `config.json` |
