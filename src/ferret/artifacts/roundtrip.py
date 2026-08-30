"""Behavioral checkpoint verification: a checkpoint is valid because reloading it reproduces
behavior, not merely because the expected files exist on disk.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import torch

from ferret.constants import ComparisonStatus
from ferret.differential.comparator import compare_tensors
from ferret.differential.tolerances import ToleranceProfile
from ferret.models import ComparisonResult, Finding

ModelFactory = Callable[[], torch.nn.Module]


def checkpoint_reload_roundtrip(
    original_model: torch.nn.Module,
    model_factory: ModelFactory,
    checkpoint_path: str | Path,
    example_input: torch.Tensor,
    *,
    tolerance: ToleranceProfile | None = None,
) -> ComparisonResult:
    """Compares `original_model`'s behavior against a *freshly constructed* model with the
    checkpoint at `checkpoint_path` loaded into it. This is what "checkpoint round-trip" means
    in Ferret: behavioral equivalence, not just successful file I/O.

    `original_model` must be the actual model instance whose state produced `checkpoint_path`
    (e.g. via `torch.save(original_model.state_dict(), checkpoint_path)`) — a second
    `model_factory()` call would construct a *different*, randomly-initialized model and the
    comparison would be meaningless. `model_factory` is used only to build the second,
    reload-target instance.
    """
    tolerance = tolerance or ToleranceProfile.default()
    checkpoint_path = Path(checkpoint_path)

    original = original_model
    original.eval()
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    reloaded = model_factory()
    missing, unexpected = reloaded.load_state_dict(state_dict, strict=False)
    reloaded.eval()

    findings: list[Finding] = []
    if missing:
        findings.append(
            Finding.make(
                "CHECKPOINT_RELOAD_DIVERGENCE",
                status="failed",
                component="artifacts",
                message=f"{len(missing)} parameter(s) missing from checkpoint were not loaded.",
                observations={"missing_keys": list(missing)[:10]},
            )
        )
    if unexpected:
        findings.append(
            Finding.make(
                "CHECKPOINT_RELOAD_DIVERGENCE",
                status="warned",
                component="artifacts",
                message=f"{len(unexpected)} unexpected key(s) in checkpoint were ignored on load.",
                observations={"unexpected_keys": list(unexpected)[:10]},
            )
        )

    with torch.no_grad():
        out_original = original(example_input)
        out_reloaded = reloaded(example_input)

    cmp = compare_tensors(out_original, out_reloaded, name="checkpoint_reload", tolerance=tolerance)
    cmp.findings.extend(findings)
    if (
        cmp.status != ComparisonStatus.NUMERICALLY_EQUIVALENT
        and cmp.status != ComparisonStatus.EXACT
    ):
        cmp.findings.append(
            Finding.make(
                "CHECKPOINT_RELOAD_DIVERGENCE",
                status="failed",
                component="artifacts",
                message=(
                    f"Reloaded model output diverges from the pre-save model "
                    f"(max_abs_error={cmp.max_abs_error})."
                ),
            )
        )
    return cmp
