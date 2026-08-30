# Architecture

Ferret is a local verification layer that sits beside your existing training code. It never
replaces your trainer, never uploads anything, and never requires a network connection.

```
Your training code (PyTorch / Transformers / PEFT / TRL / custom loop)
                    |
                    v
        Ferret Python SDK and CLI  (src/ferret/cli.py)
                    |
       +------------+-------------+
       |            |             |
       v            v             v
 Contract       Learning       Runtime
 Engine         Probes         Sentinels
 (checks/)      (probes/)      (runtime/)
       |            |             |
       +------------+-------------+
                    |
                    v
              ferret.models.Report
                    |
       +------------+-------------+
       |            |             |
       v            v             v
 Artifact       Differential   Minimizer
 Verifier       Comparator      and Repro
 (artifacts/)   (differential/) (minimizer/)
       |            |             |
       +------------+-------------+
                    |
                    v
              Report Generator
        terminal / JSON / SARIF / HTML
              (reporting/)
                    |
                    v
        Optional non-authoritative LLM
              (explain/, off by default)
```

## Package layout

| Package | Responsibility |
|---|---|
| `ferret.checks` | Static contract checks over sampled data/tokenizer/model — no training loop needed. |
| `ferret.probes` | The learning smoke test: real optimizer steps, gradient/parameter/loss invariants. |
| `ferret.runtime` | Observes a real training loop's `optimizer.step()` calls without modifying it. |
| `ferret.artifacts` | Safetensors headers, shard indices, adapter configs, checkpoint round-trips. |
| `ferret.differential` | Candidate-vs-reference numerical comparison on built-in fixtures. |
| `ferret.minimizer` | Delta-debugging reduction of a failing case to a minimal reproduction bundle. |
| `ferret.reporting` | Renders a `Report` to terminal (Rich), JSON, SARIF, or HTML. |
| `ferret.explain` | Optional, non-authoritative explanation layer (deterministic templates by default). |
| `ferret.catalog` | The registry of known failure patterns, each backed by a fixture. |
| `ferret.integrations` | Optional glue to transformers/peft/datasets/trl/accelerate — never required. |

## The two ways Ferret sees your training

Ferret's checks operate at two different levels of access, and this shapes what each command
can and cannot catch:

1. **Direct object access** (`ferret.probes.learning.run_smoke`, used by the Python API and by
   `fixtures/*/reproduce.py`): you hand Ferret the actual `model`, `optimizer`, and batches.
   Because Ferret can see the model directly, it can compare "all parameters with
   `requires_grad=True`" against "all parameters the optimizer actually updated" and catch
   *any* mismatch precisely.

2. **Passive observation** (`ferret.monitor()`, `ferret monitor -- python train.py`,
   `ferret smoke <script>`): Ferret only sees `torch.optim.Optimizer.step()` calls via
   `torch.optim.register_optimizer_step_pre_hook` / `register_optimizer_step_post_hook`
   (see `runtime/hooks.py`). It never sees your model object directly. This is what makes it
   possible to observe *any* script with zero code changes, but it means some checks (notably
   "a trainable parameter was never registered with any optimizer") are necessarily
   **best-effort**, implemented by walking `nn.Module`/`nn.Parameter` objects reachable from
   local variables on the call stack (`sys._getframe`) at the moment the first observed
   `optimizer.step()` fires — deliberately *not* a global `gc.get_objects()` sweep of the
   whole process, which would false-positive on any unrelated live trainable parameter
   elsewhere in the interpreter (e.g. a frozen teacher model kept alive for comparison). See
   the docstring on `OptimizerStepInterceptor._scan_uncovered_trainable_parameters` and
   [docs/limitations.md](limitations.md).

Prefer direct object access (the Python API) when you can; reach for passive observation when
you want zero-touch monitoring of a script you don't want to modify.

## Why `torch.optim.register_optimizer_step_*_hook`, not monkeypatching

An earlier version of `runtime/hooks.py` monkeypatched `torch.optim.Optimizer.step` directly.
That's a real bug: `Optimizer.step` is overridden by every concrete optimizer (`SGD.step`,
`AdamW.step`, ...), so patching the base class method alone silently never fires. PyTorch
ships a public hook API precisely for this (stable since 1.13); Ferret uses it instead. See
the module docstring in `src/ferret/runtime/hooks.py`.

## Data flow for `ferret check`

1. `ferret.config.load_config` reads and validates `ferret.yaml`.
2. `ferret.integrations.datasets.load_jsonl` (or an integration adapter) samples examples into
   framework-agnostic `ferret.checks.base.Batch` objects — plain Python lists, so checks work
   without torch or transformers installed.
3. `ferret.checks.registry.run_all_checks` runs every registered check against a
   `CheckContext`, producing `CheckResult`s full of `Finding`s.
4. `ferret.reporting.*` renders the resulting `Report`; `Report.exit_code()` maps findings to
   the stable exit codes in `ferret.constants.ExitCode`.

See [docs/trust-model.md](trust-model.md) for what a passing report does and doesn't mean.
