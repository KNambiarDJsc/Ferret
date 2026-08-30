# Security policy

## Supported versions

Security fixes are made against the latest released `0.x` version. There is no long-term
support branch yet — Ferret is pre-1.0.

## Reporting a vulnerability

Please report security vulnerabilities privately via GitHub's
[private vulnerability reporting](https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing/privately-reporting-a-security-vulnerability)
feature on this repository, rather than opening a public issue. Include:

- A description of the vulnerability and its impact.
- Steps to reproduce (a minimal script or fixture is ideal).
- The Ferret version, Python version, and OS.

We'll acknowledge reports within a few days and keep you updated as a fix is developed.

## What's in scope

- Path traversal or symlink escapes in `artifacts/`, `checks/`, or `minimizer/` file handling.
- Arbitrary code execution from a malicious `ferret.yaml`, dataset `.jsonl`, checkpoint
  manifest, or fixture bundle.
- Any code path that silently sends data over the network despite `privacy.allow_network:
  false` (the default).

See `tests/security/` for the tests that already cover the first two categories —
a PR that adds a failing test demonstrating a gap is exactly as welcome as a private report.

## What's explicitly out of scope

- Vulnerabilities in optional third-party dependencies (`transformers`, `peft`, `datasets`,
  `trl`) themselves — report those upstream.
- Training a model on malicious/adversarial data producing a "bad" model — Ferret verifies
  engineering invariants, not data quality or model safety (see docs/trust-model.md).
