"""Reproduction: MISSING_SHARD.

`model.safetensors.index.json` declares two shards, but only one is present on
disk (e.g. an interrupted upload). The checkpoint directory "looks" complete
enough to have an index file, but is not loadable.
"""

import json
import shutil
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file

from ferret.artifacts.checkpoint import inspect_checkpoint

tmp = Path(tempfile.mkdtemp(prefix="ferret_missing_shard_"))
try:
    save_file({"layer.0.weight": torch.randn(4, 4)}, str(tmp / "model-00001-of-00002.safetensors"))
    # model-00002-of-00002.safetensors is intentionally never written.

    index = {
        "metadata": {"total_size": 128},
        "weight_map": {
            "layer.0.weight": "model-00001-of-00002.safetensors",
            "layer.1.weight": "model-00002-of-00002.safetensors",
        },
    }
    (tmp / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")

    findings = inspect_checkpoint(tmp)
    failed = [f for f in findings if f.status == "failed" and f.code == "MISSING_SHARD"]
    for f in findings:
        print(f"[{f.status.upper()}] [{f.code}] {f.message}")

    sys.exit(1 if failed else 0)
finally:
    shutil.rmtree(tmp, ignore_errors=True)
