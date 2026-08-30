# Failure minimization

A failure report is more useful with a minimal, standalone way to reproduce it. Ferret's
minimizer (`ferret.minimizer`) shrinks a failing case down to the smallest input that still
triggers the same finding, and writes it out as a self-contained bundle.

## The algorithm

`ferret.minimizer.reducer.ddmin` is a classic delta-debugging reducer: given a list and a
`still_fails(subset) -> bool` predicate, it repeatedly splits the list into shrinking chunks,
tries removing each chunk, and keeps the removal if the predicate still holds on the
complement. It's a general-purpose reducer — it doesn't know anything about Ferret's finding
codes, only about a boolean predicate over a list.

`ferret.minimizer.reducer.minimize_sequence_length` does the analogous binary-search shrink
for a single example's token sequence length (keeping the shortest prefix that still
reproduces the failure), for cases like `SUSPICIOUS_SUPERVISION_RATIO` where the interesting
signal is the last N tokens of a long sequence.

## Predicates (`minimizer/predicates.py`)

A predicate wraps a real Ferret check so `ddmin` can call it as a plain boolean function:

```python
from ferret.minimizer.predicates import zero_supervision_predicate
from ferret.minimizer.reducer import ddmin

predicate = zero_supervision_predicate()
minimal_batches = ddmin(all_failing_batches, predicate)
```

## Materializing a reproduction (`minimizer/materialize.py`)

```python
from ferret.minimizer.materialize import materialize_reproduction

materialize_reproduction(
    "./repro/my-bug",
    name="my-bug",
    finding_code="ZERO_EFFECTIVE_SUPERVISION",
    batches=minimal_batches,
)
```

Writes a self-contained bundle:

```
repro/my-bug/
  reproduce.py       # runnable: python reproduce.py — exits non-zero if the bug still reproduces
  fixture.json        # the minimized example data
  minimal_config.yaml
  expected.json        # {"finding_code": ..., "status": "failed", "example_count": N}
  README.md
```

Run it directly (`python reproduce.py`) or via `ferret reproduce repro/my-bug`.

## The pre-built fixtures follow the same shape

Every entry in the regression catalog (`ferret catalog list`) points at a fixture directory
under `fixtures/` with the same `reproduce.py` contract, hand-authored rather than
minimizer-generated (since they're meant to demonstrate specific, realistic bugs rather than
shrink an actual failing run) — see [docs/learning-smoke-tests.md](learning-smoke-tests.md)
and [docs/checkpoint-validation.md](checkpoint-validation.md) for what each one demonstrates.
`tests/regression/test_mutation_guards.py` goes one step further: it proves each check is
actually load-bearing by neutering it and confirming the fixture's bug then goes undetected.
