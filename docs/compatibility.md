# Compatibility

## Declared and actually-tested versions

This table lists what `pyproject.toml` declares *and* what this repository's own environment
had installed and passing at the time of the v0.1.0 release. Ferret does not claim support for
a version range wider than what CI has actually exercised.

| Package | Declared range (`pyproject.toml`) | Verified in this environment |
|---|---|---|
| Python | `>=3.11,<3.13` | 3.11.4 |
| torch | `>=2.3,<3.0` | 2.3.1+cpu |
| safetensors | `>=0.4,<1.0` | 0.4.3 |
| numpy | `>=1.24,<3.0` | 1.26.1 |
| typer | `>=0.12,<1.0` | 0.27.1 |
| pydantic | `>=2.7,<3.0` | 2.13.4 |
| rich | `>=13,<16` | 15.0.0 (verified: `ferret demo` renders correctly) |
| PyYAML | `>=6,<7` | 6.0.3 |
| pytest (dev) | `>=8,<9` | 8.4.2 |
| hypothesis (dev) | `>=6,<7` | 6.167.0 |
| ruff (dev) | `>=0.6,<1.0` | 0.16.5 |
| transformers (extra) | `>=4.45,<6.0` | 5.16.1 |
| peft (extra) | `>=0.13,<2.0` | 0.20.0 |
| datasets (extra) | `>=2.20,<5.0` | 4.8.5 |
| trl (extra) | `>=0.9,<1.0` | 0.29.1 |

**Note on torch:** the original project brief asked for `>=2.4`. This environment had 2.3.1
installed, every runtime-monitoring mechanism (`torch.optim.register_optimizer_step_pre_hook`
/ `register_optimizer_step_post_hook`) is public API stable since PyTorch 1.13, and the full
test suite passes against 2.3.1 — so `pyproject.toml` declares `>=2.3` to match what's actually
verified rather than asserting an unverified floor. If your CI runs against 2.4+, please file
an issue (or a passing CI run) confirming compatibility so this can be tightened back up with
evidence.

Optional extras (`transformers`, `peft`, `datasets`, `trl`) are guarded: the code paths that
depend on them (`integrations/transformers.py`, etc.) raise a clear `UnsupportedOperationError`
when the package is missing rather than import-erroring at module load. Core functionality
(dataset/tokenizer/supervision checks with the built-in JSONL loader, learning probes, runtime
monitoring, artifact/safetensors verification, differential testing) requires none of them and
is fully tested without them.

The extras themselves have been verified end-to-end against real installs (transformers
5.16.1, peft 0.20.0, datasets 4.8.5, trl 0.29.1, in a clean isolated venv):
`examples/transformers_peft.py` (real LoRA-adapted `sshleifer/tiny-gpt2`, adapter-attachment
and trainable-parameter checks, a real learning smoke test) and `examples/trl_sft.py` (a real
`SFTTrainer` run observed transparently by `ferret.monitor()`) both run to completion and
produce correct findings. Four real bugs were found and fixed this way — see
docs/development-log.md's "Round 2" section.

## CPU-only

Everything in this release was developed and tested on CPU. CUDA is not required by any core
check; `EnvironmentSnapshot.capture()` records `cuda_available` for informational purposes but
no check currently branches on it.

## Platform

Developed and tested on Windows 11 (see [docs/limitations.md](limitations.md) for the
Windows-console-encoding note this surfaced). `.github/workflows/tests.yml` runs on
`ubuntu-latest`; Windows and macOS runners are not yet in CI — contributions adding them are
welcome, especially given the Windows-specific bug already found and fixed in this codebase.

## What "supported" means here

A version combination is "supported" once it's actually run through this project's test suite
in CI (see `.github/workflows/compatibility.yml`) — not merely because a range in
`pyproject.toml` doesn't reject it. Treat the declared ranges as "probably fine, not proven"
outside of what this table lists as verified.
