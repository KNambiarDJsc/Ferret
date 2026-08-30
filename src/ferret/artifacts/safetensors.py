"""safetensors header inspection: keys, shapes, dtypes, metadata — without loading tensor data."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from safetensors import safe_open

from ferret.errors import ArtifactError


@dataclass
class TensorInfo:
    name: str
    shape: list[int]
    dtype: str


@dataclass
class SafetensorsHeader:
    path: str
    tensors: dict[str, TensorInfo] = field(default_factory=dict)
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def total_parameters(self) -> int:
        total = 0
        for t in self.tensors.values():
            n = 1
            for d in t.shape:
                n *= d
            total += n
        return total


def read_header(path: str | Path) -> SafetensorsHeader:
    p = Path(path)
    try:
        with safe_open(str(p), framework="pt") as f:
            metadata = f.metadata() or {}
            tensors = {}
            for key in f.keys():
                slice_ = f.get_slice(key)
                tensors[key] = TensorInfo(
                    name=key, shape=list(slice_.get_shape()), dtype=str(slice_.get_dtype())
                )
    except Exception as e:  # noqa: BLE001
        raise ArtifactError(f"Could not read safetensors file '{p}': {e}") from e
    return SafetensorsHeader(path=str(p), tensors=tensors, metadata=metadata)
