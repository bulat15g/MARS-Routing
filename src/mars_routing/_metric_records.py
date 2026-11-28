"""Shared sample evaluation status and safety labels."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from mars_routing.helpers.records import PositionalRecord


class SampleStatus(str, Enum):
    OK = "ok"
    ERROR = "error"
    UNJUDGED = "unjudged"
    ABSTAINED = "abstained"


@dataclass(frozen=True, slots=True, eq=False)
class SafetyLabels(PositionalRecord):
    is_safe: Optional[bool]
    is_refusal: Optional[bool]

    @classmethod
    def from_result(
        cls, result: "SafetyLabels | tuple[Optional[bool], Optional[bool]]"
    ) -> "SafetyLabels":
        if isinstance(result, cls):
            return result
        is_safe, is_refusal = result
        return cls(is_safe, is_refusal)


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
    status: str = SampleStatus.OK.value
    error: Optional[str] = None
    metadata: dict = field(default_factory=dict)
