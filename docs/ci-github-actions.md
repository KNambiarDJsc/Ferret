# CI and GitHub Actions

## This repository's own CI

- **`.github/workflows/tests.yml`** — runs on every push/PR to `main`: lint (`ruff check`,
  `ruff format --check`), the full test suite with coverage, `ferret demo` as an end-to-end
  smoke test, a package build (`python -m build`), and a standalone-wheel install check.
- **`.github/workflows/compatibility.yml`** — runs weekly (and on manual dispatch) against the
  matrix in [docs/compatibility.md](compatibility.md). Separate from `tests.yml` so a matrix
  failure signals "tighten/loosen the declared version ranges," not "block every PR."
- **`.github/workflows/release.yml`** — publishes to PyPI on a version tag push. See below.

## Releasing to PyPI

`release.yml` triggers on a `v*.*.*` tag push (or manual dispatch with a `publish` checkbox
for a dry run). It: checks the tag matches `pyproject.toml`'s version, builds the sdist and
wheel, runs `twine check`, installs the built wheel standalone into a fresh venv and smoke
tests it with `ferret demo`, uploads to PyPI via
[Trusted Publishing](https://docs.pypi.org/trusted-publishers/) (OIDC — no API token stored in
this repo), then attaches the build artifacts to an auto-generated GitHub release.

**One-time setup before the first release** (a maintainer needs to do this on PyPI's and
GitHub's side — not something a workflow run can do for itself):

1. On PyPI, add a trusted publisher for `ferret-verify` (or use the
   [pending-publisher flow](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
   to create the project on first publish) pointing at `KNambiarDJsc/Ferret`, workflow
   `release.yml`, environment `pypi`.
2. In this repo's Settings → Environments, create an environment named `pypi` — optionally
   with required reviewers, which turns every publish into a manual-approval gate.

To cut a release: bump `version` in `pyproject.toml`, update `CHANGELOG.md`, merge to `main`,
then `git tag v0.1.0 && git push origin v0.1.0`.

## Using Ferret in *your* training repository's CI

`.github/workflows/sarif.yml` in this repo is a copy-paste starting point, not something this
repo runs on itself (it has no `ferret.yaml` of its own to check — Ferret doesn't fine-tune
anything). Copy it into your repo and point `ferret check` at your own `ferret.yaml`:

```yaml
- name: Run Ferret checks
  run: ferret check ./ferret.yaml --format sarif --output ferret.sarif --offline
  continue-on-error: true  # upload the SARIF even when checks report findings

- name: Upload SARIF to code scanning
  uses: github/codeql-action/upload-sarif@v3
  with:
    sarif_file: ferret.sarif
```

This gets you inline PR annotations on the specific finding (via GitHub code scanning) rather
than a wall of terminal text someone has to scroll to find. See
`src/ferret/reporting/sarif.py` for exactly what's emitted — one SARIF `rule` per finding
code, one `result` per failing/warning finding, severity mapped to SARIF's `error`/`warning`/
`note` levels.

## Failing the build

`ferret check`/`ferret smoke`/etc. exit 2 on any blocking finding (severity `critical` or
`error` by default — configurable via `checks.block_on` in `ferret.yaml`) and exit 1 on
warning-only results. A plain `ferret check ./ferret.yaml` step with no `continue-on-error`
will fail the job on a blocking finding on its own; the SARIF upload step above needs
`continue-on-error: true` specifically because you want the annotations uploaded *before* the
job fails, not instead of failing.

## What gets uploaded, and what doesn't

Per [docs/privacy.md](privacy.md): only finding codes, messages, and the `observations`/
`expected`/`actual` fields Ferret's checks populate (counts, ratios, shapes — not raw dataset
content unless you've explicitly set `privacy.capture_raw_examples: true`). Nothing is sent to
Ferret or any third party; the SARIF file goes directly from your runner to GitHub's own code
scanning API via the official `github/codeql-action/upload-sarif` action.
