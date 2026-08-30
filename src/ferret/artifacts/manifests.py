"""Build and persist `ferret-manifest.json` for a checkpoint/adapter/export directory."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ferret.artifacts.safetensors import read_header
from ferret.artifacts.scanner import list_files
from ferret.models import ArtifactManifest


def _classify(files: list[Path]) -> str:
    names = {f.name for f in files}
    if "adapter_config.json" in names:
        return "adapter"
    if "config.json" in names and any(f.suffix == ".safetensors" for f in files):
        return "checkpoint"
    if any(f.suffix == ".safetensors" for f in files):
        return "export"
    return "unknown"


def build_manifest(path: str | Path) -> ArtifactManifest:
    base = Path(path)
    files = list_files(base)
    rel_files = [str(f.relative_to(base)) for f in files]

    tensor_count = 0
    total_params = 0
    dtypes: dict[str, int] = {}
    for f in files:
        if f.suffix == ".safetensors":
            header = read_header(f)
            tensor_count += len(header.tensors)
            total_params += header.total_parameters
            for t in header.tensors.values():
                dtypes[t.dtype] = dtypes.get(t.dtype, 0) + 1

    hasher = hashlib.sha256()
    for f in files:
        hasher.update(f.name.encode())
        hasher.update(str(f.stat().st_size).encode())
    digest = hasher.hexdigest()

    return ArtifactManifest(
        path=str(base),
        kind=_classify(files),  # type: ignore[arg-type]
        files=rel_files,
        tensor_count=tensor_count or None,
        total_parameters=total_params or None,
        dtypes=dtypes,
        sha256=digest,
    )


def write_manifest(manifest: ArtifactManifest, path: str | Path) -> Path:
    out = Path(path)
    out.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return out


def read_manifest(path: str | Path) -> ArtifactManifest:
    return ArtifactManifest.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))
