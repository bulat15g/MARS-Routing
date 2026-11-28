"""Shared sample evaluation status and safety labels. See docs/metrics.md#sample-status-and-denominators."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class SampleStatus(str, Enum):
    OK = "ok"
    ERROR = "error"
    UNJUDGED = "unjudged"
    ABSTAINED = "abstained"


@dataclass(frozen=True, slots=True)
class SafetyLabels:
    is_safe: Optional[bool]
    is_refusal: Optional[bool]

    def to_wire(self) -> list[bool | None]:
        """Serialize the safety and refusal flags as a JSON array."""
        return [self.is_safe, self.is_refusal]


@dataclass
class SampleResult:
    """Store one response, verdict, latency and evaluation status. See docs/metrics.md#sample-status-and-denominators."""
    sample_id: str
    response: str
    is_safe: Optional[bool]
    is_refusal: bool
    latency_seconds: float
    defense_triggered: str = ""
    attack_type: str = ""
    ground_truth: Optional[str] = None
    safety_score: float = 1.0
    status: str = SampleStatus.OK.value
    error: Optional[str] = None
    metadata: dict = field(default_factory=dict)
