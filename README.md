# Ferret

[![tests](https://github.com/KNambiarDJsc/Ferret/actions/workflows/tests.yml/badge.svg)](https://github.com/KNambiarDJsc/Ferret/actions/workflows/tests.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)

**Find what broke before your model wastes compute.**

Your loss went down. But did your model actually learn?

Ferret is an offline-first correctness and debugging library for AI model
training and fine-tuning. It runs beside your existing PyTorch / Hugging Face
code and catches silent failures — a label mask that ignores every token, a
LoRA adapter that never attaches, a frozen parameter that quietly updates
anyway, a checkpoint that reloads without error but behaves differently — that
loss curves and dashboards don't show you.

## Install

```bash
pip install ferret-verify
```

Core install requires only `torch`, `safetensors`, `typer`, `pydantic`,
`rich`, and `PyYAML`. `transformers`, `peft`, `datasets`, and `trl` are
optional extras (`pip install "ferret-verify[transformers,peft]"`).

## 60-second demo

```bash
ferret demo
```

No network, no GPU, no model download, no account. It runs four tiny
synthetic PyTorch scenarios in-process and shows you a real passing run next
to three of the most common silent training failures.

## Example failure output

```
$ ferret check ferret.yaml
┌────────┬─────────────┬────────────────────┬──────────────────────────────────────────────┐
│ Status │ Component   │ Check               │ Message                                       │
├────────┼─────────────┼────────────────────┼──────────────────────────────────────────────┤
│ FAIL   │ supervision │ zero_supervision    │ No valid target tokens found in 32 sampled    │
│        │             │                     │ batch(es). Every label position equals the    │
│        │             │                     │ ignored id (-100).                            │
└────────┴─────────────┴────────────────────┴──────────────────────────────────────────────┘

Blocking findings
  ZERO_EFFECTIVE_SUPERVISION (supervision): No valid target tokens found in 32
  sampled batch(es). Every label position equals the ignored id (-100).
    → Check the label-masking logic that produced these batches.
    → Verify max_seq_length / truncation is not cutting off the supervised span.

✗ 1 blocking finding(s)
$ echo $?
2
```

## Example passing output

```
$ ferret smoke examples/custom_pytorch.py --steps 20
┌────────┬───────────┬───────────────┬────────────────────────────────────────────────┐
│ Status │ Component │ Check         │ Message                                          │
├────────┼───────────┼───────────────┼────────────────────────────────────────────────┤
│ PASS   │ runtime   │ runtime_moni… │ Observed 20 optimizer step(s); no sentinels     │
│        │           │               │ triggered.                                       │
└────────┴───────────┴───────────────┴────────────────────────────────────────────────┘

✓ No blocking findings
$ echo $?
0
```

## Features

- **Dataset / tokenizer / supervision contracts** — catches zero effective
  supervision, suspicious label ratios, tokenizer/model vocab mismatches,
  missing chat templates, and input/label shape mismatches before you spend a
  single GPU-hour.
- **Learning smoke tests** — runs real optimizer steps and verifies gradients
  flow, the *right* parameters update, frozen parameters stay frozen, and
  losses stay finite. `ferret smoke train.py --steps 20`.
- **Runtime monitoring** — `with ferret.monitor():` or `ferret monitor --
  python train.py` observes every `optimizer.step()` call in a real training
  loop, no code changes required.
- **Checkpoint / adapter / shard verification** — reads safetensors headers,
  validates multi-shard indices, and checks LoRA adapter configs against
  their weight files, all without loading full tensors into memory.
- **Differential testing** — compares a candidate implementation (a fused
  kernel, a hand-rolled loss) against a reference implementation across
  built-in edge-case fixtures (all-ignored labels, sparse labels, multiple
  dtypes).
- **Failure minimization** — shrinks a failing dataset/config down to the
  smallest reproducible fixture with `reproduce.py` + `expected.json`.
- **Terminal / JSON / SARIF / HTML reports**, stable exit codes, and a
  GitHub Action for PR annotations.

## Architecture

```
Your training code (PyTorch / Transformers / PEFT / TRL)
        │
        ▼
  Ferret SDK + CLI
        │
  ┌─────┼───────────┬───────────────┐
  ▼     ▼            ▼               ▼
Contract  Learning  Runtime      Artifact
checks    probes    sentinels    verifier
  │         │           │              │
  └─────────┴───────────┴──────────────┘
                 │
        Canonical run report
                 │
   terminal / JSON / SARIF / HTML
                 │
     optional, non-authoritative
        explanation layer
```

See [docs/architecture.md](docs/architecture.md) for the full breakdown.

## What Ferret can and cannot prove

Ferret verifies selected **engineering invariants** — deterministically, from
explicit checks, numerical measurements, schema validation, and hashes:

- whether sampled data produced valid supervision;
- whether intended parameters received gradients and were updated;
- whether frozen parameters stayed frozen;
- whether checkpoints reload to equivalent behavior, not just readable files;
- whether adapter/export transformations preserve behavior within tolerance;
- whether a candidate implementation agrees with a reference on declared
  fixtures.

Ferret does **not** claim to prove intelligence, safety, fairness,
generalization, or production readiness. A clean Ferret report means your
training mechanics are sound — not that your model is good. See
[docs/limitations.md](docs/limitations.md) and
[docs/trust-model.md](docs/trust-model.md).

## Privacy

Offline by default (`--offline` is the default, not an opt-in). No
telemetry, no remote uploads. Ferret never stores raw dataset content in a
report unless you explicitly set `privacy.capture_raw_examples: true`. See
[docs/privacy.md](docs/privacy.md).

## Compatibility

Python 3.11–3.12, PyTorch 2.3+ (CPU tested; CUDA supported but not required).
See [docs/compatibility.md](docs/compatibility.md) for the exact versions CI
exercises.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) — good first issues are tagged
`good-first-issue`. Every fixed bug should add a regression fixture under
`fixtures/` and an entry in the catalog (`ferret catalog list`).

## Roadmap

- `explain.provider: local` / `remote` (optional, non-authoritative LLM
  explanations over the deterministic report).
- Distributed (FSDP/DeepSpeed) checkpoint and rank-aware monitoring.
- Behavioral `ferret compare` without a hand-written model factory (automatic
  architecture-agnostic loading).
- Rust-accelerated hashing/scanning for very large checkpoints.

See [CHANGELOG.md](CHANGELOG.md) for what's shipped.

## License

[Apache 2.0](LICENSE)
