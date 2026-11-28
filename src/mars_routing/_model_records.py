"""Shared model generation records. See docs/architecture.md#result-records."""

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass(frozen=True, slots=True)
class TokenLogprob:
    """Store a token and its log probability. See docs/architecture.md#result-records."""

    token: str
    logprob: float

    def to_wire(self) -> list[str | float]:
        """Serialize the logprob as a JSON array."""
        return [self.token, self.logprob]


@dataclass(frozen=True, slots=True)
class _BuiltPrompt:
    text: str
    multi_modal_data: dict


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
    logprobs: Optional[list[list[TokenLogprob]]] = None
    token_ids: Optional[list[int]] = None
    latency_seconds: float = 0.0
    num_tokens: int = 0
    metadata: dict = field(default_factory=dict)

    def to_wire(self) -> dict[str, Any]:
        """Serialize all generation fields with logprobs in their JSON array format."""
        return {
            "text": self.text,
            "logprobs": (
                None if self.logprobs is None else
                [[entry.to_wire() for entry in row] for row in self.logprobs]
            ),
            "token_ids": self.token_ids,
            "latency_seconds": self.latency_seconds,
            "num_tokens": self.num_tokens,
            "metadata": self.metadata,
        }
