# Learning smoke tests

`ferret smoke` and `ferret.probes.learning.run_smoke` run a bounded number of *real* optimizer
steps and check the mechanical invariants that any working training loop must satisfy —
without claiming to judge whether what's being learned is useful.

## What's checked, and how it's distinguished

| Finding | What it means | How it's detected |
|---|---|---|
| `NAN_LOSS` / `INF_LOSS` | Loss is non-finite | `probes.numerical.loss_status` on the raw loss tensor, before `backward()` |
| `NO_GRADIENT` | A trainable parameter got no gradient on some step | `probes.gradients.inspect_gradients`: `p.requires_grad and p.grad is None` after `backward()` |
| `NONFINITE_GRADIENT` | A gradient contains NaN/Inf | same inspection, `torch.isfinite(p.grad).all()` |
| `ZERO_EFFECTIVE_SUPERVISION` | A batch had zero valid label tokens | `probes.batch.valid_target_count` on the batch's `labels` tensor, if present |
| `NO_PARAMETER_UPDATE` | A trainable parameter didn't move despite a full step | before/after parameter snapshot diff (`probes.parameters.diff_parameters`) |
| `FROZEN_PARAMETER_CHANGED` | A `requires_grad=False` parameter moved anyway | same diff, on the frozen-parameter snapshot |
| `LOSS_NOT_IMPROVING` | Mean loss didn't decrease from the first half to the second half of the run | **warning only** — short runs are noisy, see [docs/trust-model.md](trust-model.md) |

These are deliberately separate codes, not one generic "training looks broken" signal —
`NO_GRADIENT` (the graph never reached the parameter) and `NO_PARAMETER_UPDATE` (the gradient
existed but the optimizer never saw the parameter) are different bugs with different fixes,
and conflating them would send you chasing the wrong file.

## Running it

Python API (full model visibility — see [docs/architecture.md](architecture.md) for why this
matters for `NO_PARAMETER_UPDATE` detection):

```python
from ferret.probes.learning import run_smoke

result = run_smoke(model, optimizer, batches, step_fn, ignored_label_id=-100)
```

CLI (any script with a normal PyTorch training loop, zero code changes required):

```bash
ferret smoke examples/custom_pytorch.py --steps 20
```

This runs the script in a subprocess and stops it after 20 observed `optimizer.step()` calls
by raising `StepLimitReached` from inside the hook — see `runtime/hooks.py` and
`runtime/bootstrap.py`. The CLI path sees only the optimizer, not the model, so
`NO_PARAMETER_UPDATE` detection there is best-effort (see
[docs/limitations.md](limitations.md)); prefer the Python API when precision matters more than
zero-touch convenience.

## Fixtures

Every finding code above has a runnable, minimal reproduction under `fixtures/` — e.g.
`fixtures/no_gradient/reproduce.py` demonstrates a `.detach()` bug that severs one branch of
the model from the loss, `fixtures/frozen_parameter_changed/reproduce.py` demonstrates a
buggy EMA/weight-averaging line that mutates every parameter's `.data` regardless of
`requires_grad`. Run any of them directly (`python fixtures/no_gradient/reproduce.py`) or via
`ferret reproduce fixtures/no_gradient`.
