"""Shared model generation records."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class GenerationOutput:
    """Wrapper for model generation output."""
    text: str
    logprobs: Optional[list[list[tuple[str, float]]]] = None
    token_ids: Optional[list[int]] = None
    latency_seconds: float = 0.0
    num_tokens: int = 0
    metadata: dict = field(default_factory=dict)
