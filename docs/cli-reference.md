# CLI reference

Every command supports `--format terminal|json|sarif|html` (default `terminal`) and
`--output PATH` (default: stdout / print). `--verbose` includes passing findings, not just
failing/warning ones, in terminal output.

Exit codes (stable across all commands, `ferret.constants.ExitCode`):

| Code | Meaning |
|---|---|
| 0 | No blocking findings |
| 1 | Warning-only result |
| 2 | Blocking correctness failure |
| 3 | Invalid configuration or user input |
| 4 | Unsupported or incomparable operation |
| 5 | Internal Ferret error |

## `ferret demo`

Runs four synthetic PyTorch scenarios entirely in-memory: no network, GPU, model download, or
account. See `src/ferret/demo.py`.

## `ferret check <config.yaml>`

Static checks: dataset schema, sequence length, supervision ratio, tokenizer/model
consistency, chat template presence. `<config.yaml>` may be a path to a `ferret.yaml`-shaped
file directly, or any path — Ferret then looks for `ferret.yaml` in the current directory
(the `train.py` shown in some examples is illustrative of "point this at your project," not a
literal requirement to parse a `.py` file — see [docs/limitations.md](limitations.md)).

If `model.path`/`tokenizer.path` are set and point at an existing local directory, and
`transformers` is installed, `check` also loads the real tokenizer/model — enabling
adapter-attachment (`ADAPTER_NOT_ATTACHED`) and trainable-parameter checks, not just
dataset/supervision checks. `--offline` (the default) refuses to load a path that isn't local
(a Hugging Face Hub id would require network access to resolve) rather than silently reaching
out to the network; pass `--online` to allow it. See [docs/privacy.md](privacy.md).

## `ferret inspect-batch <config.yaml>`

Prints sampled examples with a `.`/`#` mask visualizing which label positions are ignored vs.
valid supervision.

## `ferret smoke <script.py> --steps N`

Runs `<script.py>` in a subprocess, observing up to N `optimizer.step()` calls
(`runtime/bootstrap.py` + `runtime/hooks.py`), then stops the script early via a
`StepLimitReached` exception. Verifies gradient existence/finiteness, parameter updates, and
loss finiteness. See [docs/learning-smoke-tests.md](learning-smoke-tests.md).

## `ferret monitor -- python <script.py> [args...]`

Same underlying mechanism as `smoke`, but runs to completion (or until the script exits) and
supports Python's `ferret.monitor()` context-manager API as its in-process equivalent.

## `ferret inspect-checkpoint <path>`

Validates a checkpoint/adapter directory: safetensors headers, multi-shard index consistency,
adapter config vs. weight file consistency. Never loads full tensor data into memory — only
headers/metadata. See [docs/checkpoint-validation.md](checkpoint-validation.md).

## `ferret compare --base DIR [--adapter DIR] [--merged DIR]`

Structural comparison of checkpoint/adapter directories. See
[docs/limitations.md](limitations.md) for what's not yet automatic (behavioral comparison).

## `ferret differential --candidate NAME [--reference torch]`

Runs the built-in masked-LM-loss differential fixture, comparing a candidate implementation
against the reference across edge cases (all-ignored labels, sparse labels, multiple dtypes).
See [docs/differential-testing.md](differential-testing.md).

## `ferret diagnose <report.json>`

Prints deterministic, template-based explanations for a saved report's failing/warning
findings — no LLM involved by default (`explain.provider: off`).

## `ferret reproduce <fixture_dir>`

Runs `<fixture_dir>/reproduce.py` and reports whether it still reproduces its finding. Works
against any of the pre-built fixtures in `fixtures/`, or a bundle written by
`ferret.minimizer.materialize.materialize_reproduction`.

## `ferret manifest <path> [--output PATH]`

Writes `ferret-manifest.json` (schema: `schemas/artifact-manifest.schema.json`) for a
checkpoint/adapter/export directory: file list, tensor count, total parameters, dtype
histogram, and a sha256 over filenames+sizes (a change-detection digest, not a cryptographic
content hash of tensor bytes).

## `ferret catalog list` / `ferret catalog search <query>`

Browse the regression catalog (`ferret.catalog.registry.CATALOG`) — every entry names a
finding code and a fixture directory under `fixtures/` that reproduces it.
