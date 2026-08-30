# Contributing to Ferret

Thanks for considering it. Ferret's whole value proposition is trust — checks that are
deterministic, explainable, and don't cry wolf — so the bar for changes is "does this make a
real engineering failure easier to catch and harder to miss," not "does this add a feature."

## Setup

```bash
git clone https://github.com/KNambiarDJsc/Ferret
cd Ferret
pip install -e ".[dev]"
pytest -q
```

No GPU, network access, or Hugging Face account needed for the full test suite. Optional
extras (`transformers`, `peft`, `datasets`, `trl`) are only needed for the integration code
paths that use them (`ferret.integrations.*`) — the core is fully testable without them.

## Every fixed bug gets a regression fixture

If you're fixing a bug (in Ferret itself, or adding detection for a new silent-failure
pattern), add:

1. A directory under `fixtures/<name>/` with a `reproduce.py` that's runnable standalone
   (`python fixtures/<name>/reproduce.py`) and exits non-zero while the bug/pattern is
   detected, zero once it's fixed. See any existing fixture for the shape.
2. An entry in `ferret.catalog.registry.CATALOG` pointing at it, if it represents a
   general-purpose failure pattern (as opposed to a Ferret-internal bug fix).
3. A test in `tests/regression/` exercising it directly (not just via subprocess).

## Adding a new check

1. Pick (or add) a stable `FindingCode` in `ferret/constants.py` — codes are part of the
   public contract (JSON/SARIF consumers key off them), so don't rename an existing one.
2. Implement the check function in the relevant `checks/*.py` module: `(ctx: CheckContext) ->
   list[Finding]`. Return `status="unsupported"` (not a fabricated pass or fail) when the
   check can't run given what's in `ctx` — see any existing check for the pattern.
3. Register it in `checks/registry.py`'s `CONTRACT_CHECKS` if it's a static check, or wire it
   into `probes/learning.py` if it needs real optimizer steps.
4. Add a deterministic explanation template in `explain/templates.py`.
5. Write the fixture + regression test (above).

## Code style

`ruff check .` and `ruff format --check .` must pass — both run in CI
(`.github/workflows/tests.yml`). No comments explaining *what* code does (names should do
that); comments only for non-obvious *why*.

## Schemas

`schemas/*.json` are generated from `ferret.models` and checked for staleness by
`tests/unit/test_schemas.py`. If you change a model, regenerate:

```bash
python -c "
import json
from ferret.models import Report, Finding, RunManifest, ArtifactManifest
for name, model in [('report', Report), ('finding', Finding),
                     ('run-manifest', RunManifest), ('artifact-manifest', ArtifactManifest)]:
    json.dump(model.model_json_schema(), open(f'schemas/{name}.schema.json', 'w'), indent=2)
"
```

## Good first issues

Tagged `good-first-issue` on GitHub. A few categories that are easy to scope:

- A new fixture for a failure pattern not yet in the catalog.
- A new deterministic explanation template for an existing finding code.
- A `docs/` gap or inaccuracy.

## What we won't merge

- A check that guesses instead of measuring (see docs/trust-model.md — deterministic evidence
  only in the core).
- A new required core dependency. Put it behind an optional extra
  (`pyproject.toml`'s `[project.optional-dependencies]`) and guard the import with a clear
  `UnsupportedOperationError` when it's missing (see `integrations/transformers.py` for the
  pattern).
- Silent behavior changes to an existing finding code's meaning — add a new code instead.
