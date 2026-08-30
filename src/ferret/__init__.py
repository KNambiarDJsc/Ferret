"""Ferret: find what broke before your model wastes compute."""

from ferret.errors import ConfigurationError, FerretError, UnsupportedOperationError
from ferret.models import CheckResult, Finding, Report
from ferret.runtime.monitor import monitor

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "monitor",
    "Finding",
    "CheckResult",
    "Report",
    "FerretError",
    "ConfigurationError",
    "UnsupportedOperationError",
]
