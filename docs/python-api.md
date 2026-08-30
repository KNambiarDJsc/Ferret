# Python API

The CLI is a thin wrapper over this API — reach for it directly when you want tighter
integration (e.g. inside an existing training script or test suite) than a subprocess allows.

## Runtime monitoring

```python
from ferret import monitor

with monitor(output_dir=".ferret/runs/run-001") as run:
    for step in range(num_steps):
        optimizer.zero_grad()
        loss = compute_loss(batch)
        loss.backward()
        optimizer.step()
        run.log_loss(loss.item())  # optional: enriches events.jsonl, doesn't change checks
```

No changes are required beyond the `with` block — Ferret observes every
`torch.optim.Optimizer.step()` call transparently via
`torch.optim.register_optimizer_step_pre_hook`/`register_optimizer_step_post_hook`. See
`ferret.runtime.monitor.monitor` and [docs/architecture.md](architecture.md) for what this can
and can't see.

`monitor(output_dir=..., sample_rate=1.0, max_steps=None)`:
- `sample_rate`: fraction of steps to instrument in detail (deterministic, evenly-spaced
  sampling — not random, so reports are reproducible). Default `1.0` (every step).
- `max_steps`: after this many observed steps, raises `StepLimitReached` (a `SystemExit`
  subclass) to stop an otherwise-unbounded loop. Used by `ferret smoke <script>`.

## Learning smoke test (direct object access)

```python
from ferret.probes.learning import run_smoke

result = run_smoke(model, optimizer, batches, step_fn)
for finding in result.findings:
    print(finding.status, finding.code, finding.message)
```

`step_fn(model, batch) -> torch.Tensor` should run the forward pass and return the loss
(without calling `.backward()` — `run_smoke` does that). This has full visibility into
`model.named_parameters()`, so it catches `NO_PARAMETER_UPDATE`-via-omission precisely (unlike
the runtime-monitoring path — see [docs/limitations.md](limitations.md)).

## Static contract checks

```python
from ferret.checks.base import Batch, CheckContext
from ferret.checks.registry import run_all_checks
from ferret.config import FerretConfig

batches = [Batch(input_ids=[...], labels=[...]) for row in your_dataset]
ctx = CheckContext(config=FerretConfig.default(), batches=batches, tokenizer=tok, model=model)
results = run_all_checks(ctx)
```

## Artifacts

```python
from ferret.artifacts.checkpoint import inspect_checkpoint
from ferret.artifacts.manifests import build_manifest, write_manifest

findings = inspect_checkpoint("./checkpoint-1000")
manifest = build_manifest("./checkpoint-1000")
write_manifest(manifest, "./checkpoint-1000/ferret-manifest.json")
```

For behavioral checkpoint round-trip verification (not just "does it load"):

```python
from ferret.artifacts.roundtrip import checkpoint_reload_roundtrip

# `model` must be the actual instance that produced the checkpoint -- a second freshly
# constructed model would have different random weights and make the comparison meaningless.
torch.save(model.state_dict(), "./checkpoint-1000/model.pt")
comparison = checkpoint_reload_roundtrip(
    original_model=model,
    model_factory=lambda: MyModel(),
    checkpoint_path="./checkpoint-1000/model.pt",
    example_input=example_batch,
)
```

## Differential testing

```python
from ferret.differential.runner import run_differential

comparisons = run_differential(candidate="fused_loss", reference="torch")
```

## Reports

Everything ultimately produces (or can be assembled into) a `ferret.models.Report`:

```python
from ferret.models import Report, RunManifest
from ferret.reporting.terminal import render_report

report = Report(run=RunManifest(command="my-check"), check_results=results)
render_report(report, verbose=True)
exit_code = report.exit_code(block_on=["critical", "error"])
```

See `schemas/report.schema.json` for the full JSON shape.
