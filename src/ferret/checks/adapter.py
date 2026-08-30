"""PEFT/LoRA adapter contract checks.

Guarded so the core works without `peft` installed: when peft (or a peft-like
model) is unavailable, checks return status='unsupported' rather than failing.
"""

from __future__ import annotations

from ferret.checks.base import CheckContext
from ferret.models import Finding


def _is_peft_model(model) -> bool:
    return hasattr(model, "peft_config")


def check_adapter_targets(ctx: CheckContext) -> list[Finding]:
    model = ctx.model
    if model is None or not _is_peft_model(model):
        return [
            Finding.make(
                "ADAPTER_NOT_ATTACHED",
                status="unsupported",
                component="adapter",
                severity="info",
                message="Model is not a PEFT model (no `peft_config`); skipping adapter checks.",
            )
        ]

    findings: list[Finding] = []
    for adapter_name, cfg in model.peft_config.items():
        target_modules = getattr(cfg, "target_modules", None)
        if not target_modules:
            continue
        module_names = {n for n, _ in model.named_modules()}
        matched = set()
        for target in target_modules:
            matched |= {n for n in module_names if n.endswith(target) or n.split(".")[-1] == target}
        if not matched:
            findings.append(
                Finding.make(
                    "ADAPTER_NOT_ATTACHED",
                    status="failed",
                    component="adapter",
                    message=(
                        f"Adapter '{adapter_name}' declares target_modules={sorted(target_modules)} "
                        "but none matched any module name in the model. The adapter has no effect."
                    ),
                    observations={
                        "adapter": adapter_name,
                        "requested_targets": sorted(target_modules),
                    },
                    recommendations=[
                        "Print [n for n, _ in model.named_modules()] and compare against target_modules.",
                    ],
                )
            )
        else:
            findings.append(
                Finding.make(
                    "ADAPTER_NOT_ATTACHED",
                    status="passed",
                    component="adapter",
                    severity="info",
                    message=(
                        f"Adapter '{adapter_name}' target_modules matched {len(matched)} module(s)."
                    ),
                    observations={"adapter": adapter_name, "matched_count": len(matched)},
                )
            )
    if not findings:
        findings.append(
            Finding.make(
                "ADAPTER_NOT_ATTACHED",
                status="unsupported",
                component="adapter",
                severity="info",
                message="PEFT model found but no target_modules were declared to verify.",
            )
        )
    return findings
