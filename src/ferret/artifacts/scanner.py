"""Safe filesystem scanning for artifact directories: no path traversal, no symlink escapes."""

from __future__ import annotations

from pathlib import Path

from ferret.errors import ArtifactError


def resolve_within(base: str | Path, *parts: str) -> Path:
    """Joins `parts` onto `base` and guarantees the result stays inside `base`.

    Raises ArtifactError on any attempt to escape (via '..', absolute paths, or
    a symlink that resolves outside `base`) rather than silently clamping —
    silent clamping would let a malicious manifest point Ferret at the wrong file.
    """
    base_resolved = Path(base).resolve()
    candidate = base_resolved.joinpath(*parts).resolve()
    try:
        candidate.relative_to(base_resolved)
    except ValueError as e:
        raise ArtifactError(f"Path '{candidate}' escapes base directory '{base_resolved}'.") from e
    return candidate


def list_files(base: str | Path, pattern: str = "*") -> list[Path]:
    base_resolved = Path(base).resolve()
    if not base_resolved.exists():
        raise ArtifactError(f"Artifact directory does not exist: {base_resolved}")
    out: list[Path] = []
    for p in sorted(base_resolved.rglob(pattern)):
        if p.is_symlink():
            target = p.resolve()
            try:
                target.relative_to(base_resolved)
            except ValueError:
                continue  # skip symlinks escaping the artifact directory
        if p.is_file():
            out.append(p)
    return out
