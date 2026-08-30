"""`ferret inspect-checkpoint`: structural validation of a checkpoint directory."""

from __future__ import annotations

from pathlib import Path

from ferret.artifacts.manifests import build_manifest
from ferret.artifacts.safetensors import read_header
from ferret.artifacts.shards import validate_index
from ferret.errors import ArtifactError
from ferret.models import Finding


def inspect_checkpoint(path: str | Path) -> list[Finding]:
    base = Path(path)
    findings: list[Finding] = []

    if not base.exists():
        return [
            Finding.make(
                "MALFORMED_ARTIFACT",
                status="failed",
                component="artifacts",
                message=f"Checkpoint directory does not exist: {base}",
            )
        ]

    try:
        manifest = build_manifest(base)
    except ArtifactError as e:
        return [
            Finding.make(
                "MALFORMED_ARTIFACT", status="failed", component="artifacts", message=str(e)
            )
        ]

    index_path = base / "model.safetensors.index.json"
    single_file = base / "model.safetensors"

    if index_path.exists():
        report = validate_index(index_path)
        if report.missing_shards:
            findings.append(
                Finding.make(
                    "MISSING_SHARD",
                    status="failed",
                    component="artifacts",
                    message=f"{len(report.missing_shards)} shard(s) declared in the index are missing on disk.",
                    observations={"missing_shards": sorted(report.missing_shards)},
                )
            )
        if report.duplicate_keys:
            findings.append(
                Finding.make(
                    "DUPLICATE_SHARD",
                    status="failed",
                    component="artifacts",
                    message=f"{len(report.duplicate_keys)} tensor key(s) appear in more than one shard.",
                    observations={"duplicate_keys": report.duplicate_keys[:10]},
                )
            )
        if not report.missing_shards and not report.duplicate_keys:
            findings.append(
                Finding.make(
                    "MISSING_SHARD",
                    status="passed",
                    component="artifacts",
                    severity="info",
                    message=f"All {len(report.declared_shards)} declared shard(s) present, no duplicate keys.",
                )
            )
    elif single_file.exists():
        try:
            header = read_header(single_file)
            findings.append(
                Finding.make(
                    "MALFORMED_ARTIFACT",
                    status="passed",
                    component="artifacts",
                    severity="info",
                    message=f"model.safetensors readable: {len(header.tensors)} tensor(s), "
                    f"{header.total_parameters:,} parameters.",
                )
            )
        except ArtifactError as e:
            findings.append(
                Finding.make(
                    "MALFORMED_ARTIFACT", status="failed", component="artifacts", message=str(e)
                )
            )
    else:
        findings.append(
            Finding.make(
                "MALFORMED_ARTIFACT",
                status="failed",
                component="artifacts",
                message="No model.safetensors or model.safetensors.index.json found in checkpoint directory.",
                observations={"files_found": manifest.files[:20]},
            )
        )

    config_path = base / "config.json"
    has_weights = single_file.exists() or index_path.exists()
    if has_weights and manifest.kind != "adapter" and not config_path.exists():
        findings.append(
            Finding.make(
                "MALFORMED_ARTIFACT",
                status="warned",
                component="artifacts",
                message=(
                    "Directory has model weights but no config.json; the architecture cannot "
                    "be recovered from this directory alone."
                ),
            )
        )

    return findings
