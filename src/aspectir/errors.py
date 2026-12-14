"""Error types with stable CLI exit codes.

Exit codes:
  0 — SUCCESS
  2 — usage / configuration error
  3 — BLOCKED (missing external resource; next command reported)
  4 — FAILED (stage ran and produced a real failure)
"""

from __future__ import annotations


class AspectIRError(Exception):
    """Base class for all AspectIR errors."""

    exit_code = 4
    status = "FAILED"

    def __init__(self, message: str, next_command: str | None = None):
        super().__init__(message)
        self.next_command = next_command


class ConfigError(AspectIRError):
    exit_code = 2
    status = "FAILED"


class BlockedError(AspectIRError):
    exit_code = 3
    status = "BLOCKED"


class FailedError(AspectIRError):
    exit_code = 4
    status = "FAILED"


class SecurityError(FailedError):
    """Raised when an artifact or operation violates the security contract."""


class OfflineViolationError(SecurityError):
    """Raised when an outbound network operation is attempted in offline mode."""
