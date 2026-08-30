"""ferret.yaml configuration loading and validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, ValidationError, field_validator

from ferret.errors import ConfigurationError


class ModelConfig(BaseModel):
    path: str | None = None
    task: str = "causal-lm"


class TokenizerConfig(BaseModel):
    path: str | None = None
    chat_template: str = "auto"


class DatasetConfig(BaseModel):
    path: str | None = None
    format: Literal["messages", "text", "input_ids"] = "messages"
    text_field: str = "messages"
    max_samples: int = 64


class TrainingConfig(BaseModel):
    max_seq_length: int = 2048
    ignored_label_id: int = -100
    expected_trainable_patterns: list[str] = Field(default_factory=list)
    expected_frozen_patterns: list[str] = Field(default_factory=list)


class ChecksConfig(BaseModel):
    sample_count: int = 32
    smoke_steps: int = 20
    block_on: list[Literal["critical", "error", "warning", "info"]] = Field(
        default_factory=lambda: ["critical", "error"]
    )
    capture_raw_examples: bool = False


class PrivacyConfig(BaseModel):
    allow_network: bool = False
    redact_paths: bool = True
    capture_raw_examples: bool = False


class ExplainConfig(BaseModel):
    provider: Literal["off", "local", "remote"] = "off"

    @field_validator("provider", mode="before")
    @classmethod
    def _coerce_yaml_boolean(cls, value: Any) -> Any:
        # `provider: off` (unquoted) is extremely natural to write, but YAML 1.1 parses the
        # bareword `off`/`no` as the boolean False, not the string "off" -- coerce it back
        # rather than surfacing a confusing "expected 'off'|'local'|'remote', got False" error.
        if value is False:
            return "off"
        return value


class FerretConfig(BaseModel):
    project: str = "ferret-project"
    entrypoint: str | None = None
    model: ModelConfig = Field(default_factory=ModelConfig)
    tokenizer: TokenizerConfig = Field(default_factory=TokenizerConfig)
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    checks: ChecksConfig = Field(default_factory=ChecksConfig)
    privacy: PrivacyConfig = Field(default_factory=PrivacyConfig)
    explain: ExplainConfig = Field(default_factory=ExplainConfig)

    @classmethod
    def default(cls) -> FerretConfig:
        return cls()


def _example_for_field(loc: tuple[Any, ...]) -> str:
    path = ".".join(str(p) for p in loc)
    return f"see ferret.yaml.example for a valid '{path}' value"


def load_config(path: str | Path) -> FerretConfig:
    p = Path(path)
    if not p.exists():
        raise ConfigurationError(
            f"Configuration file not found: {p}",
            field_path="<file>",
            invalid_value=str(p),
            expected="a path to an existing ferret.yaml file",
            example="ferret check ./ferret.yaml",
        )
    try:
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        raise ConfigurationError(
            f"Could not parse YAML: {e}",
            field_path="<file>",
            invalid_value=str(p),
            expected="valid YAML",
        ) from e

    if not isinstance(raw, dict):
        raise ConfigurationError(
            "Top-level configuration must be a mapping.",
            field_path="<root>",
            invalid_value=type(raw).__name__,
            expected="a YAML mapping (dict)",
        )

    try:
        return FerretConfig.model_validate(raw)
    except ValidationError as e:
        first = e.errors()[0]
        field_path = ".".join(str(p) for p in first["loc"]) or "<root>"
        raise ConfigurationError(
            f"Invalid configuration: {first['msg']}",
            field_path=field_path,
            invalid_value=first.get("input"),
            expected=first["msg"],
            example=_example_for_field(first["loc"]),
        ) from e
