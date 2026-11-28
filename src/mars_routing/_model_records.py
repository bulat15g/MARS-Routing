"""Shared model generation records. See docs/architecture.md#result-records."""

from dataclasses import dataclass, field
from typing import Any, Optional

from mars_routing.helpers.records import PositionalRecord


@dataclass(frozen=True, slots=True, eq=False)
class TokenLogprob(PositionalRecord):
    """Store a token and its log probability. See docs/architecture.md#result-records."""

    token: str
    logprob: float

    def to_wire(self) -> tuple[str, float]:
        """Return the public logprob pair. See docs/architecture.md#result-records."""
        return self.token, self.logprob


def _logprob_value(entry: TokenLogprob | tuple[str, float]) -> float:
    if isinstance(entry, TokenLogprob):
        return entry.logprob
    _, logprob = entry
    return logprob


@dataclass(frozen=True, slots=True, eq=False)
class _BuiltPrompt(PositionalRecord):
    text: str
    multi_modal_data: dict

    @classmethod
    def from_result(cls, result: "_BuiltPrompt | tuple[str, dict]") -> "_BuiltPrompt":
        if isinstance(result, cls):
            return result
        text, multi_modal_data = result
        return cls(text, multi_modal_data)


@dataclass(frozen=True, slots=True)
class _VLLMLoad:
    engine: Any
    sampling_params: Any


@dataclass(frozen=True, slots=True)
class _HFLoad:
    tokenizer: Any
    model: Any
    processor: Any


@dataclass
class GenerationOutput:
    """Store generated text, timing and optional token details. See docs/architecture.md#result-records."""
    text: str
    logprobs: Optional[list[list[TokenLogprob | tuple[str, float]]]] = None
    token_ids: Optional[list[int]] = None
    latency_seconds: float = 0.0
    num_tokens: int = 0
    metadata: dict = field(default_factory=dict)
