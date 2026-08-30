# Changelog

All notable changes to this project are documented here. Format loosely follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.1.0] - Unreleased

Initial release. Ferret verifies selected engineering invariants in AI model training and
fine-tuning — it does not prove model quality, generalization, safety, or intelligence. See
docs/trust-model.md and docs/limitations.md for the honest boundary.

### Added

- **CLI**: `demo`, `check`, `inspect-batch`, `smoke`, `monitor`, `inspect-checkpoint`,
  `compare`, `differential`, `diagnose`, `reproduce`, `manifest`, `catalog list`/`search`.
  Stable exit codes (0/1/2/3/4/5) and `--format terminal|json|sarif|html` across commands.
- **Contract checks** (`ferret.checks`): dataset schema, sequence length, zero/suspicious
  supervision ratio, input/label shape, tokenizer special tokens, chat template presence,
  tokenizer/model vocab mismatch, trainable-parameter patterns, adapter target-module
  matching, optimizer parameter coverage.
- **Learning probes** (`ferret.probes`): `run_smoke` — real optimizer steps with
  gradient existence/finiteness, parameter-update, frozen-parameter, and loss-finiteness
  checks, distinguishing `NO_GRADIENT` from `NO_PARAMETER_UPDATE` from
  `ZERO_EFFECTIVE_SUPERVISION` rather than one generic "broken" signal.
- **Runtime monitoring** (`ferret.runtime`): `ferret.monitor()` context manager and
  `ferret monitor -- python script.py` observe real `torch.optim.Optimizer.step()` calls via
  PyTorch's public global step-hook API, with zero training-loop code changes required.
  Best-effort `NO_PARAMETER_UPDATE`-via-omission detection via live-object introspection.
- **Artifact verification** (`ferret.artifacts`): safetensors header inspection, multi-shard
  index validation (missing/duplicate shards), adapter config/weight consistency, path-safe
  scanning (no traversal, no symlink escapes), behavioral checkpoint round-trip comparison,
  `ferret-manifest.json` generation.
- **Differential testing** (`ferret.differential`): candidate-vs-reference comparison with
  four-way status (`EXACT`/`NUMERICALLY_EQUIVALENT`/`SEMANTICALLY_DIVERGENT`/
  `NOT_COMPARABLE`), named tolerance profiles, and a built-in masked-LM-loss fixture covering
  all-ignored labels, sparse labels, and reduced-precision dtypes.
- **Failure minimization** (`ferret.minimizer`): delta-debugging reduction (`ddmin`) and
  reproduction-bundle materialization (`reproduce.py` + fixture data + expected result).
- **Reporting** (`ferret.reporting`): terminal (Rich), JSON, SARIF 2.1.0, and self-contained
  HTML renderers, all built from one `ferret.models.Report`.
- **Regression catalog**: 13 hand-authored fixtures under `fixtures/` (12 catalogued failure
  patterns plus a passing control case), each independently runnable and covered by
  `tests/regression/`.
- **CI**: GitHub Actions for tests/lint/build (`tests.yml`), a version-matrix job
  (`compatibility.yml`), and an example SARIF-upload workflow for downstream training repos
  (`sarif.yml`).

### Known limitations (see docs/limitations.md for details)

- `explain.provider: local`/`remote` are not implemented; only the deterministic `off`
  provider (the default) works today.
- `ferret compare`'s behavioral (forward-pass) comparison requires a hand-written model
  factory via the Python API; the CLI runs structural checks only.
- `ferret monitor -- <command>` only recognizes `python script.py [args]` invocations.
- No distributed/multi-rank awareness.
