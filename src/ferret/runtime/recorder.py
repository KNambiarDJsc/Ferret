"""JSONL event recording for `ferret.monitor()` runs."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Recorder:
    output_dir: Path
    events: list[dict[str, Any]] = field(default_factory=list)
    _fh: Any = None

    def __post_init__(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._fh = (self.output_dir / "events.jsonl").open("a", encoding="utf-8")

    def emit(self, event_type: str, **payload: Any) -> None:
        event = {"type": event_type, "ts": time.time(), **payload}
        self.events.append(event)
        self._fh.write(json.dumps(event, default=str) + "\n")
        self._fh.flush()

    def close(self) -> None:
        if self._fh:
            self._fh.close()
