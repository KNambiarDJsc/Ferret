"""Typed domain models for Ferret: manifests, findings, and reports.

These are the single source of truth for Ferret's data shapes. `schemas/*.json`
are generated from these models (see `scripts` in CONTRIBUTING.md /
`tests/unit/test_schemas.py` which asserts the checked-in schemas stay in sync).
"""

from __future__ import annotations

import platform
import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field

from ferret.constants import DEFAULT_SEVERITY, SCHEMA_VERSION

Severity = Literal["critical", "error", "warning", "info"]
Status = Literal["passed", "failed", "warned", "skipped", "unsupported", "errored"]
ComparisonStatusT = Literal[
    "EXACT", "NUMERICALLY_EQUIVALENT", "SEMANTICALLY_DIVERGENT", "NOT_COMPARABLE"
]


class Evidence(BaseModel):
    """A pointer to supporting evidence for a finding.

    `ref` is a local path (relative to the run's output directory) or an inline
    key into `Report.evidence`. Ferret never embeds raw dataset content in a
    finding unless `privacy.capture_raw_examples` is explicitly enabled.
    """

    kind: str = Field(description="e.g. 'sample', 'tensor_stat', 'file', 'trace'")
    ref: str
    summary: str | None = None
    redacted: bool = False


class Finding(BaseModel):
    code: str
    severity: Severity
    status: Status
    component: str
    message: str
    observations: dict[str, Any] = Field(default_factory=dict)
    expected: dict[str, Any] = Field(default_factory=dict)
    actual: dict[str, Any] = Field(default_factory=dict)
    evidence_refs: list[Evidence] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    reproduction_ref: str | None = None

    @classmethod
    def make(
        cls,
        code: str,
        *,
        status: Status,
        component: str,
        message: str,
        severity: Severity | None = None,
        **kwargs: Any,
    ) -> Finding:
        return cls(
            code=code,
            severity=severity or DEFAULT_SEVERITY.get(code, "warning"),
            status=status,
            component=component,
            message=message,
            **kwargs,
        )


class CheckResult(BaseModel):
    """Outcome of a single named check, which may produce zero or more findings."""

    name: str
    component: str
    status: Status
    duration_ms: float = 0.0
    findings: list[Finding] = Field(default_factory=list)


class ComparisonResult(BaseModel):
    """Result of comparing two behaviors (reference vs. candidate)."""

    name: str
    status: ComparisonStatusT
    max_abs_error: float | None = None
    max_rel_error: float | None = None
    cosine_similarity: float | None = None
    argmax_agreement: float | None = None
    token_id_agreement: float | None = None
    loss_difference: float | None = None
    tolerance_profile: str = "default"
    details: dict[str, Any] = Field(default_factory=dict)
    findings: list[Finding] = Field(default_factory=list)


class Reproduction(BaseModel):
    name: str
    path: str
    finding_code: str
    description: str = ""
    minimized_steps: int | None = None


class EnvironmentSnapshot(BaseModel):
    python_version: str = Field(default_factory=platform.python_version)
    platform: str = Field(default_factory=platform.platform)
    torch_version: str | None = None
    cuda_available: bool | None = None
    transformers_version: str | None = None
    peft_version: str | None = None
    datasets_version: str | None = None
    packages: dict[str, str] = Field(default_factory=dict)

    @classmethod
    def capture(cls) -> EnvironmentSnapshot:
        packages: dict[str, str] = {}
        torch_version = None
        cuda_available = None
        try:
            import torch

            torch_version = torch.__version__
            cuda_available = torch.cuda.is_available()
            packages["torch"] = torch.__version__
        except ImportError:
            pass

        transformers_version = _optional_version("transformers")
        peft_version = _optional_version("peft")
        datasets_version = _optional_version("datasets")
        for name, v in (
            ("transformers", transformers_version),
            ("peft", peft_version),
            ("datasets", datasets_version),
        ):
            if v:
                packages[name] = v

        return cls(
            torch_version=torch_version,
            cuda_available=cuda_available,
            transformers_version=transformers_version,
            peft_version=peft_version,
            datasets_version=datasets_version,
            packages=packages,
        )


def _optional_version(module_name: str) -> str | None:
    try:
        import importlib

        mod = importlib.import_module(module_name)
        return getattr(mod, "__version__", "unknown")
    except ImportError:
        return None
    except Exception:  # noqa: BLE001
        # A present-but-broken/misconfigured optional package (e.g. one of its own
        # dependencies fails a version check at import time) must not be able to crash
        # every Report/RunManifest construction just from probing its version -- this is
        # purely informational (EnvironmentSnapshot), never load-bearing for a check's result.
        return None


class ModelManifest(BaseModel):
    path: str | None = None
    architecture: str | None = None
    num_parameters: int | None = None
    num_trainable_parameters: int | None = None
    trainable_parameter_names: list[str] = Field(default_factory=list)
    frozen_parameter_names: list[str] = Field(default_factory=list)
    dtype: str | None = None


class TokenizerManifest(BaseModel):
    path: str | None = None
    vocab_size: int | None = None
    special_tokens: dict[str, str | None] = Field(default_factory=dict)
    chat_template_present: bool = False


class DatasetManifest(BaseModel):
    path: str | None = None
    format: str | None = None
    num_examples_sampled: int = 0
    fields: list[str] = Field(default_factory=list)


class ArtifactManifest(BaseModel):
    """Machine-readable summary of a checkpoint/adapter/export directory.

    Written as `ferret-manifest.json` by `ferret manifest`.
    """

    schema_version: str = SCHEMA_VERSION
    path: str
    kind: Literal["checkpoint", "adapter", "merged", "export", "unknown"] = "unknown"
    files: list[str] = Field(default_factory=list)
    tensor_count: int | None = None
    total_parameters: int | None = None
    shard_count: int | None = None
    missing_shards: list[str] = Field(default_factory=list)
    duplicate_keys: list[str] = Field(default_factory=list)
    dtypes: dict[str, int] = Field(default_factory=dict)
    sha256: str | None = None
    generated_at: float = Field(default_factory=time.time)


class RunManifest(BaseModel):
    schema_version: str = SCHEMA_VERSION
    run_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    command: str
    started_at: float = Field(default_factory=time.time)
    finished_at: float | None = None
    environment: EnvironmentSnapshot = Field(default_factory=EnvironmentSnapshot.capture)
    model: ModelManifest | None = None
    tokenizer: TokenizerManifest | None = None
    dataset: DatasetManifest | None = None
    config_path: str | None = None


class Report(BaseModel):
    schema_version: str = SCHEMA_VERSION
    tool_name: str = "ferret"
    tool_version: str = "0.1.0"
    run: RunManifest
    check_results: list[CheckResult] = Field(default_factory=list)
    comparisons: list[ComparisonResult] = Field(default_factory=list)
    reproductions: list[Reproduction] = Field(default_factory=list)
    evidence: dict[str, Any] = Field(default_factory=dict)

    @property
    def findings(self) -> list[Finding]:
        out: list[Finding] = []
        for cr in self.check_results:
            out.extend(cr.findings)
        for cmp in self.comparisons:
            out.extend(cmp.findings)
        return out

    def findings_by_severity(self, severity: Severity) -> list[Finding]:
        return [
            f for f in self.findings if f.severity == severity and f.status in ("failed", "warned")
        ]

    def has_blocking(self, block_on: list[str]) -> bool:
        return any(f.severity in block_on and f.status == "failed" for f in self.findings)

    def has_warnings(self) -> bool:
        return any(f.status == "warned" for f in self.findings)

    def exit_code(self, block_on: list[str] | None = None) -> int:
        from ferret.constants import ExitCode

        block_on = block_on or ["critical", "error"]
        if self.has_blocking(block_on):
            return ExitCode.BLOCKING_FAILURE
        if self.has_warnings():
            return ExitCode.WARNING_ONLY
        return ExitCode.OK
