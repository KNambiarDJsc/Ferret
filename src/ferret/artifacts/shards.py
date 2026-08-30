"""Multi-shard checkpoint validation (`model.safetensors.index.json` style)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from ferret.artifacts.safetensors import read_header
from ferret.errors import ArtifactError


@dataclass
class ShardReport:
    index_path: str
    declared_shards: set[str] = field(default_factory=set)
    present_shards: set[str] = field(default_factory=set)
    missing_shards: set[str] = field(default_factory=set)
    duplicate_keys: list[str] = field(default_factory=list)
    total_size: int | None = None


def validate_index(index_path: str | Path) -> ShardReport:
    p = Path(index_path)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise ArtifactError(f"Could not parse shard index '{p}': {e}") from e

    weight_map: dict[str, str] = data.get("weight_map", {})
    declared_shards = set(weight_map.values())
    base_dir = p.parent
    present_shards = {s for s in declared_shards if (base_dir / s).exists()}
    missing_shards = declared_shards - present_shards

    seen: dict[str, str] = {}
    duplicates: list[str] = []
    for shard in sorted(present_shards):
        header = read_header(base_dir / shard)
        for key in header.tensors:
            if key in seen and seen[key] != shard:
                duplicates.append(key)
            seen[key] = shard

    return ShardReport(
        index_path=str(p),
        declared_shards=declared_shards,
        present_shards=present_shards,
        missing_shards=missing_shards,
        duplicate_keys=duplicates,
        total_size=data.get("metadata", {}).get("total_size"),
    )
