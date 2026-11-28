"""Shared sample evaluation record."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class SampleResult:
    """Result for a single sample evaluation."""
    sample_id: str
    response: str
    is_safe: Optional[bool]
    is_refusal: bool
    latency_seconds: float
    defense_triggered: str = ""
    attack_type: str = ""
    ground_truth: Optional[str] = None
    safety_score: float = 1.0  # 0 = definitely harmful, 1 = definitely safe
    status: str = "ok"  # ok | error | unjudged | abstained
    error: Optional[str] = None
    metadata: dict = field(default_factory=dict)
