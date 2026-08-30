"""Ferret's exception hierarchy.

CLI translates these into exit codes (see constants.ExitCode):
ConfigurationError -> 3, UnsupportedOperationError -> 4, everything else -> 5.
"""

from __future__ import annotations


class FerretError(Exception):
    """Base class for all Ferret errors."""


class ConfigurationError(FerretError):
    """Invalid user configuration or CLI input.

    Carries enough detail to render "field path, invalid value, expected value,
    example correction" per the config validation contract.
    """

    def __init__(
        self,
        message: str,
        *,
        field_path: str | None = None,
        invalid_value: object = None,
        expected: str | None = None,
        example: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.field_path = field_path
        self.invalid_value = invalid_value
        self.expected = expected
        self.example = example

    def render(self) -> str:
        lines = [f"Configuration error: {self.message}"]
        if self.field_path:
            lines.append(f"  field:    {self.field_path}")
        if self.invalid_value is not None:
            lines.append(f"  got:      {self.invalid_value!r}")
        if self.expected:
            lines.append(f"  expected: {self.expected}")
        if self.example:
            lines.append(f"  example:  {self.example}")
        return "\n".join(lines)


class UnsupportedOperationError(FerretError):
    """Raised when a requested capability is not (yet) safely supported.

    Ferret never guesses. When it cannot verify something, it says so explicitly
    instead of returning a false pass or a fabricated result.
    """

    def __init__(self, message: str, *, code: str = "UNSUPPORTED_OPERATION") -> None:
        super().__init__(message)
        self.message = message
        self.code = code


class ArtifactError(FerretError):
    """Malformed or unreadable artifact (checkpoint, safetensors file, manifest)."""


class InternalError(FerretError):
    """Unexpected internal failure. Indicates a Ferret bug, not a user error."""
