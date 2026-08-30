# Privacy

## Offline by default

Ferret's core has no network calls anywhere in `checks/`, `probes/`, `runtime/`, `artifacts/`,
`differential/`, `minimizer/`, `reporting/`, or `catalog/`. Nothing is uploaded, phoned home,
or requires an account. `config.py`'s `PrivacyConfig.allow_network` defaults to `False`.

Two places *could* reach the network if not guarded, and both are:

- `ferret check --offline` (the default): if `model.path`/`tokenizer.path` aren't existing
  local directories, `transformers.AutoTokenizer.from_pretrained`/`AutoModel.from_pretrained`
  would otherwise silently resolve them as Hugging Face Hub ids over the network. With
  `--offline`, this is refused with an explicit `UNSUPPORTED_OPERATION` finding instead;
  `--online` opts in. See `cli._load_tokenizer_and_model`.
- `explain.provider: remote` — not implemented in this release; raises
  `UnsupportedOperationError` regardless of this setting (see
  [docs/limitations.md](limitations.md)).

## What's stored, and where

- `ferret.yaml`'s `checks.capture_raw_examples` / `privacy.capture_raw_examples` (both default
  `False`) control whether a finding's evidence can embed raw dataset content. With the
  default, `Finding.evidence_refs` carries pointers (`ferret.models.Evidence`, a `kind` +
  local `ref` path) rather than inline text — the report can reference *where* problematic
  data lives without repeating it.
- `ferret monitor`/`ferret smoke` write `events.jsonl` and `report.json` to a local output
  directory (default `.ferret/runs/...`, gitignored) — gradient norms, update norms, loss
  values you explicitly log via `run.log_loss()`, and sentinel codes. No raw tensors, no
  dataset content.
- `ferret manifest` writes a sha256 digest computed over checkpoint filenames and file sizes —
  not tensor contents, not a way to reconstruct the checkpoint (see
  [docs/checkpoint-validation.md](checkpoint-validation.md)).

## Path redaction

`privacy.redact_paths` (default `True` in the example config) is a documented intent for
report renderers to redact absolute filesystem paths from output going to a shared destination
(e.g. a public CI log). Path redaction in the renderers themselves is on the roadmap — today,
paths passed into findings (e.g. a dataset path in a `ConfigurationError`) are not yet
automatically redacted, so avoid `--output`-ing reports containing sensitive local paths to
a public location until this lands. Track this in [docs/limitations.md](limitations.md)-style
issues; contributions welcome.

## No arbitrary code execution from untrusted input

- `ferret.yaml` is parsed with `yaml.safe_load` (never `yaml.load`/`yaml.unsafe_load`) — a
  malicious config file cannot construct arbitrary Python objects. See
  `tests/security/test_path_safety.py::test_config_loader_rejects_yaml_object_instantiation`.
- Dataset `.jsonl` files are parsed with `json.loads` — plain data, never evaluated.
- Checkpoint/manifest paths are resolved through `artifacts.scanner.resolve_within`, which
  rejects `..`/absolute-path traversal and symlinks that escape the target directory, so a
  corrupted or malicious shard index can't make Ferret read files elsewhere on disk. See
  `tests/security/test_path_safety.py`.

## The optional LLM layer never sees more than the deterministic report

Even once `explain.provider: local`/`remote` are implemented, the contract
(`explain/provider.py`) is that a provider receives only the structured, already-redacted
report — finding codes, observed/expected/actual values — never raw dataset content unless
`privacy.capture_raw_examples` was explicitly enabled upstream. See
[docs/trust-model.md](trust-model.md).
