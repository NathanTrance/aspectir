"""Provider-neutral LLM types.

Modes: disabled | mock | replay | live.
  - disabled: no provider at all (GPU machine default).
  - mock: deterministic fixtures only; always tagged, barred from real runs.
  - replay: consume existing verified cache; NEVER touch the network.
  - live: real provider, explicit budgets, concurrency <= 2.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal, Protocol

LLMMode = Literal["disabled", "mock", "replay", "live"]


class TaskKind(str, Enum):
    query_paraphrase = "query_paraphrase"
    counterfactual_negative = "counterfactual_negative"
    query_parse = "query_parse"
    opinion_extract = "opinion_extract"

    @property
    def prompt_version(self) -> str:
        from aspectir.llm.prompts import PROMPT_VERSION

        return PROMPT_VERSION


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    unknown: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "unknown": self.unknown,
        }


@dataclass
class LLMResponse:
    content: str
    usage: Usage | None = None
    provider_meta: dict[str, Any] = field(default_factory=dict)


class ProviderAdapter(Protocol):
    """A provider completes messages. Implementations: live HTTP, mock, (replay
    handled at the queue level)."""

    name: str

    def complete(self, messages: list[dict[str, str]], *, params: dict[str, Any],
                 response_format_json: bool) -> LLMResponse:
        ...


class AuthStop(Exception):
    """401/403/unknown-endpoint — stop hammering, needs human attention."""

    def __init__(self, status: int, detail: str):
        super().__init__(f"auth/config failure ({status}): {detail}")
        self.status = status


class TransientError(Exception):
    """408/429/5xx/timeout — retryable."""

    def __init__(self, detail: str, retry_after: float | None = None):
        super().__init__(detail)
        self.retry_after = retry_after
