## What this changes

## Why

## Regression fixture

If this fixes a bug: which `fixtures/` directory reproduces it, and is there a new
`tests/regression/` test? (See CONTRIBUTING.md — every fixed bug should get one.)

## Checklist

- [ ] `pytest -q` passes
- [ ] `ruff check .` and `ruff format --check .` pass
- [ ] `schemas/*.json` regenerated if `ferret.models` changed (`tests/unit/test_schemas.py`)
- [ ] Docs updated if user-facing behavior changed
- [ ] No new required dependency added to the core install (optional extras are fine)
