"""PEFT/LoRA adapter directory checks, purely from `adapter_config.json` + safetensors headers
(no model instantiation required, so this works without `peft`/`transformers` installed)."""

from __future__ import annotations

import json
from pathlib import Path

from ferret.artifacts.safetensors import read_header
from ferret.errors import ArtifactError
from ferret.models import Finding


def inspect_adapter(path: str | Path) -> list[Finding]:
    base = Path(path)
    cfg_path = base / "adapter_config.json"
    findings: list[Finding] = []

    if not cfg_path.exists():
        return [
            Finding.make(
                "MALFORMED_ARTIFACT",
                status="failed",
                component="adapter",
                message=f"No adapter_config.json found in {base}.",
            )
        ]

    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        return [
            Finding.make(
                "MALFORMED_ARTIFACT",
                status="failed",
                component="adapter",
                message=f"adapter_config.json is not valid JSON: {e}",
            )
        ]

    weight_file = None
    for candidate in ("adapter_model.safetensors", "adapter_model.bin"):
        if (base / candidate).exists():
            weight_file = base / candidate
            break

    if weight_file is None:
        return [
            Finding.make(
                "MALFORMED_ARTIFACT",
                status="failed",
                component="adapter",
                message="adapter_config.json present but no adapter_model.safetensors/.bin found.",
            )
        ]

    base_model = cfg.get("base_model_name_or_path")
    if not base_model:
        findings.append(
            Finding.make(
                "MALFORMED_ARTIFACT",
                status="warned",
                component="adapter",
                message="adapter_config.json has no base_model_name_or_path; provenance is unverifiable.",
            )
        )

    if weight_file.suffix == ".safetensors":
        try:
            header = read_header(weight_file)
        except ArtifactError as e:
            return [
                Finding.make(
                    "MALFORMED_ARTIFACT", status="failed", component="adapter", message=str(e)
                )
            ]

        r = cfg.get("r")
        lora_keys = [k for k in header.tensors if "lora_A" in k or "lora_B" in k]
        if not lora_keys:
            findings.append(
                Finding.make(
                    "MALFORMED_ARTIFACT",
                    status="warned",
                    component="adapter",
                    message="No lora_A/lora_B tensors found in adapter weights; is this actually a LoRA adapter?",
                )
            )
        elif r is not None:
            mismatched = [
                k
                for k in lora_keys
                if "lora_A" in k and header.tensors[k].shape and header.tensors[k].shape[0] != r
            ]
            if mismatched:
                findings.append(
                    Finding.make(
                        "MALFORMED_ARTIFACT",
                        status="warned",
                        component="adapter",
                        message=f"{len(mismatched)} lora_A tensor(s) have a rank dimension that "
                        f"doesn't match adapter_config.json's r={r}.",
                        observations={"examples": mismatched[:5]},
                    )
                )

    if not findings:
        findings.append(
            Finding.make(
                "MALFORMED_ARTIFACT",
                status="passed",
                component="adapter",
                severity="info",
                message="Adapter config and weight file are structurally consistent.",
            )
        )
    return findings
