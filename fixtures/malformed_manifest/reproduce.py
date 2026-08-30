"""Reproduction: MALFORMED_ARTIFACT.

A checkpoint directory has real model weights but no `config.json`, so the
architecture needed to load the weights back into a model can't be recovered
from the directory alone.
"""

import shutil
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file

from ferret.artifacts.checkpoint import inspect_checkpoint

tmp = Path(tempfile.mkdtemp(prefix="ferret_malformed_manifest_"))
try:
    save_file({"layer.0.weight": torch.randn(4, 4)}, str(tmp / "model.safetensors"))
    # config.json intentionally never written.

    findings = inspect_checkpoint(tmp)
    triggered = [
        f for f in findings if f.status in ("failed", "warned") and f.code == "MALFORMED_ARTIFACT"
    ]
    for f in findings:
        print(f"[{f.status.upper()}] [{f.code}] {f.message}")

    sys.exit(1 if triggered else 0)
finally:
    shutil.rmtree(tmp, ignore_errors=True)
