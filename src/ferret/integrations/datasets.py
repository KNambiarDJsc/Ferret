"""Dataset loading. Supports plain JSONL natively; delegates to `datasets` when installed
and asked for explicitly. Core CLI usage never requires the `datasets` package."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ferret.errors import ConfigurationError


def load_jsonl(path: str | Path, max_samples: int | None = None) -> Iterator[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        raise ConfigurationError(
            f"Dataset file not found: {p}",
            field_path="dataset.path",
            invalid_value=str(p),
            expected="a path to an existing .jsonl file",
        )
    count = 0
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if max_samples is not None and count >= max_samples:
                return
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise ConfigurationError(
                    f"Invalid JSON on line {count + 1} of {p}: {e}",
                    field_path="dataset.path",
                    invalid_value=str(p),
                ) from e
            count += 1


def load_hf_dataset(
    path: str, split: str = "train", max_samples: int | None = None
) -> list[dict[str, Any]]:
    try:
        import datasets as hf_datasets
    except ImportError as e:
        from ferret.errors import UnsupportedOperationError

        raise UnsupportedOperationError(
            "The `datasets` package is not installed. Install with `pip install ferret-verify[datasets]` "
            "or point dataset.path at a local .jsonl file instead."
        ) from e

    ds = hf_datasets.load_dataset(path, split=split)
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))
    return list(ds)
