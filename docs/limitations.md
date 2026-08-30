# Limitations

Honest accounting of what v0.1 does not (yet) do. If you hit one of these, `UnsupportedOperationError`
/ the `UNSUPPORTED_OPERATION` finding code / exit code 4 should tell you so explicitly rather
than silently guessing — please file an issue if Ferret ever guesses instead.

## Runtime monitoring can't see the model, only the optimizer

`ferret monitor` / `ferret smoke <script>` hook `torch.optim.Optimizer.step()` globally
(`runtime/hooks.py`). They never receive your `model` object. This means:

- **`NO_PARAMETER_UPDATE`-via-omission** (a trainable parameter that was never passed to any
  optimizer) is detected via a best-effort scan of `nn.Module`/`nn.Parameter` objects
  *reachable from local variables on the call stack* (`sys._getframe`, walking `f_locals` and
  one level of attribute access to catch the common `self.model = ...` pattern) at the moment
  the first observed `optimizer.step()` fires. This is deliberately scoped to the call stack
  rather than a global sweep of every live object in the process — a global sweep would flag
  *any* trainable parameter anywhere in the interpreter, including ones legitimately excluded
  on purpose (a frozen teacher model kept alive for a knowledge-distillation comparison, an
  unrelated model from a previous notebook cell). The tradeoff: a parameter that's only
  reachable through a container Ferret doesn't walk (a list, a dict, a custom container class)
  or assigned to a local *after* the first step won't be found. The Python API
  (`ferret.probes.learning.run_smoke`, which is handed the model directly) does not have this
  limitation.
- Ferret cannot label *which* module a problem belongs to when observing passively — only
  parameter shapes, not names, are available (Python doesn't attach a variable/attribute name
  to a `Parameter` object).

## `ferret monitor -- <command>` only understands `python script.py [args]`

True black-box monitoring of an arbitrary subprocess isn't possible without either
instrumenting that process's Python interpreter or a debugger-level integration. Today,
`ferret monitor` recognizes the `python <script.py> [args...]` shape and re-executes the
script in-process (via `runpy`) inside a monitored subprocess. Any other launcher (a shell
script, `torchrun`, `accelerate launch`, a Docker entrypoint) returns
`UNSUPPORTED_OPERATION` with a suggestion to use `with ferret.monitor():` directly in your
training script instead.

## `ferret compare` is structural by default

Without `transformers` and `peft` installed, `ferret compare --base --adapter --merged` only
runs structural checks (safetensors headers, adapter config consistency) — it does not load
models and compare forward-pass behavior. Even with those packages installed, automatic
architecture-agnostic model loading is not implemented in v0.1; use the Python API
(`ferret.artifacts.roundtrip.checkpoint_reload_roundtrip`) with an explicit model factory for
real behavioral comparison. This is the single biggest gap versus the full vision in
`docs/architecture.md` and is the top roadmap item.

## `explain.provider: local` / `remote` are not implemented

Both raise `UnsupportedOperationError` today (`explain/local.py`, `explain/remote.py`). The
provider-neutral interface (`explain.provider.ExplanationProvider`) and the deterministic
`off` provider (the default) are fully implemented. See [docs/trust-model.md](trust-model.md)
for the authority boundary these providers must respect once implemented.

## No distributed (multi-rank) awareness

`ferret monitor` observes whichever single process it runs in. For a multi-rank
DDP/FSDP/DeepSpeed job, run it per-rank and compare reports manually — there's no built-in
rank tagging or cross-rank aggregation yet (`ferret.integrations.accelerate` is a documented
stub for this). Checkpoint shard validation (`artifacts/shards.py`) does work today against
`model.safetensors.index.json`-style multi-shard checkpoints regardless of how many ranks
wrote them, since that's a static, single-process file check.

## `LOSS_NOT_IMPROVING` is a weak, non-blocking signal

Short smoke-test runs (tens of steps) are noisy. This finding is always a `warning`, never
blocking, and its docstring in `probes/learning.py` says so explicitly — treat it as "worth a
look," not "something is definitely wrong."

## Windows terminal encoding

Some legacy Windows consoles (cp1252, not UTF-8/65001) raise on non-ASCII output through
certain Rich rendering paths. Ferret's own strings are kept ASCII-only for this reason, and
`stdout`/`stderr` are reconfigured with `errors="replace"` as a defense-in-depth fallback for
third-party data (dataset paths, model names) embedded in messages — see the comment in
`src/ferret/cli.py`. If you still hit a `UnicodeEncodeError` from Ferret output, please file
an issue with your terminal/codepage details.

## Not implemented at all (out of scope for v0.1)

- FSDP/DeepSpeed/Megatron-specific checkpoint format checks (only the generic
  safetensors/index format is supported).
- Triton/CUDA kernel-level differential testing (the differential engine compares Python
  callables on CPU tensors; it does not compile or dispatch custom kernels).
- A hosted dashboard or any server component — by design, see the project's non-goals in the
  README.
