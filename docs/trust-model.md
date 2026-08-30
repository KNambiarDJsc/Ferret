# Trust model

## The central question

> Your loss went down. But did your model actually learn?

Ferret cannot answer "did your model learn something *good*." It answers a narrower,
mechanical question: **did the engineering machinery that learning depends on actually work**?

## What a PASS means

A passing Ferret check means a specific, named invariant held, verified by one of:

- an explicit numerical measurement (a gradient norm, a parameter delta, a loss value);
- a schema/shape check (input/label length match, tokenizer vocab vs. embedding size);
- a hash or byte-level comparison (checkpoint round-trip, shard duplicate-key detection);
- a controlled experiment (running N real optimizer steps and inspecting gradients/updates
  before and after).

Every PASS/FAIL decision is deterministic and reproducible from the same inputs. Nothing in
the core (`checks/`, `probes/`, `runtime/`, `artifacts/`, `differential/`) asks a model to
judge whether something is correct.

## What a PASS does not mean

- **Not proof of model quality.** A LoRA adapter that's correctly attached, receives
  gradients, and updates its parameters can still be trained on the wrong data, with the
  wrong objective, or for the wrong task. Ferret verifies the pipe is connected, not that
  what flows through it is useful.
- **Not proof of generalization, safety, or fairness.** Out of scope entirely — Ferret has no
  opinion here and makes no claims about it.
- **Not proof that *nothing* is wrong.** Ferret checks specific, named failure modes (see
  `ferret.constants.FindingCode`). A clean report means none of *those* specific things went
  wrong, not that every possible thing went right. New failure modes are added as they're
  discovered — see [docs/limitations.md](limitations.md) and the regression catalog
  (`ferret catalog list`).
- **Not exhaustive on unsampled data.** `ferret check` inspects `dataset.max_samples` examples
  (default 64). A bug affecting only unsampled rows won't be caught by that command — run
  `ferret monitor`/`ferret smoke` for coverage across the whole training run.

## Best-effort checks are labeled as such

Two specific checks are honestly weaker than the rest, and this is documented rather than
hidden:

1. **`LOSS_NOT_IMPROVING`** (in `probes.learning.run_smoke`) is reported as a `warning`, never
   a blocking failure. Loss trajectories over a handful of steps are noisy; this is a signal
   worth looking at, not proof of a bug.
2. **`NO_PARAMETER_UPDATE`-via-omission detected by `ferret monitor`/`ferret smoke <script>`**
   (as opposed to the Python API's `run_smoke`, which sees the model directly) is implemented
   via call-stack introspection (not a global object sweep — see
   [docs/limitations.md](limitations.md) for why that distinction matters) at the first
   observed optimizer step, and can only find parameters reachable from local variables at
   that moment. See `OptimizerStepInterceptor._scan_uncovered_trainable_parameters`.

## The optional LLM never overrides deterministic evidence

`explain.provider` (off by default) can add prose explanations on top of a report. Its output
always carries `authoritative: false`, and Ferret's exit codes and PASS/FAIL statuses are
computed entirely before the explanation layer runs — an explanation provider cannot change a
finding's severity or status, only describe it. See [docs/limitations.md](limitations.md) for
the current state of `explain.provider: local` / `remote` (not implemented in this release).
