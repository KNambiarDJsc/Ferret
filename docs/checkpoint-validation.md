# Checkpoint validation

## Behavior over file existence

A checkpoint is not valid merely because the expected files exist and safetensors can open
them. Ferret distinguishes two levels of verification:

1. **Structural** (`ferret inspect-checkpoint`, `artifacts/checkpoint.py`,
   `artifacts/safetensors.py`, `artifacts/shards.py`): reads safetensors headers (keys,
   shapes, dtypes, metadata) without loading tensor data, validates multi-shard index files
   for missing/duplicate shards, and checks for a `config.json` alongside weights. This is
   fast and doesn't require the original model architecture.
2. **Behavioral** (`ferret.artifacts.roundtrip.checkpoint_reload_roundtrip`): actually
   reconstructs a fresh model, saves it, reloads the checkpoint into a second fresh model, and
   compares forward-pass outputs numerically. This is what actually proves round-trip
   equivalence — `fixtures/checkpoint_roundtrip/reproduce.py` demonstrates a checkpoint that
   loads without any error (structural check would pass) but silently drops a buffer the
   forward pass depends on, changing behavior (behavioral check catches it).

Structural checks run automatically and don't need your model class. Behavioral checks need a
`model_factory: () -> nn.Module` since Ferret can't know your architecture from files alone.

## What `ferret inspect-checkpoint` checks

- **Safetensors headers** (`artifacts/safetensors.py`, via `safetensors.safe_open`): tensor
  names, shapes, dtypes, and file-level metadata, without loading tensor bytes.
- **Multi-shard indices** (`artifacts/shards.py`): for `model.safetensors.index.json`-style
  checkpoints, verifies every shard the index references actually exists on disk
  (`MISSING_SHARD`) and that no tensor key appears in more than one shard file
  (`DUPLICATE_SHARD`).
- **Config presence**: warns (`MALFORMED_ARTIFACT`, severity `warning`) if weight files exist
  but no `config.json` does — the architecture can't be recovered from the directory alone.

## Path safety

`artifacts/scanner.py`'s `resolve_within`/`list_files` refuse to follow a symlink that
escapes the checkpoint directory, and reject `..`/absolute-path traversal when resolving
paths referenced from a manifest or index file — a malicious or corrupted
`model.safetensors.index.json` can't make Ferret read files outside the checkpoint directory.
See `tests/security/test_path_safety.py`.

## Adapter (LoRA) checks

`artifacts/adapters.py`'s `inspect_adapter` reads `adapter_config.json` and the adapter weight
file's safetensors header — no `peft` import required:

- Missing `adapter_config.json` or weight file → `MALFORMED_ARTIFACT` (failed).
- No `lora_A`/`lora_B` tensors in the weight file → warns ("is this actually a LoRA adapter?").
- A `lora_A` tensor's rank dimension not matching `adapter_config.json`'s `r` → warns.

At the model level (not the file level), `checks/adapter.py`'s `check_adapter_targets` needs a
loaded PEFT model object (duck-typed on `.peft_config`, so it works with any object exposing
that attribute, not just real `peft.PeftModel` instances) and checks whether declared
`target_modules` actually match any module name in the model — `fixtures/adapter_not_attached`
demonstrates the classic silent no-op fine-tune this catches.

## `ferret manifest`

Writes `ferret-manifest.json` (schema: `schemas/artifact-manifest.schema.json`): file list,
tensor/parameter counts, dtype histogram, and a sha256 digest computed over filenames+sizes
(a fast change-detection signature, not a cryptographic hash of tensor contents — two
checkpoints with identical filenames/sizes but different weights would collide on this digest,
by design, since hashing full tensor bytes would be far more expensive for large checkpoints).
