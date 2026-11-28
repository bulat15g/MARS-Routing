"""Shared defense contracts and SmoothVLM vote selection."""

import copy
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

from PIL import Image

from mars_routing.helpers.hashing import sha256_hex, sha256_text
from mars_routing.helpers.records import PositionalRecord
from mars_routing.models import GenerationOutput, VLLMModel


# ---------------------------------------------------------------------------
# Base classes and data structures
# ---------------------------------------------------------------------------

@dataclass
class DefenseContext:
    """Mutable context passed through the defense pipeline."""
    image: Image.Image
    text: str
    model: VLLMModel
    generation_kwargs: dict = field(default_factory=dict)
    refused: bool = False
    refusal_message: str = ""
    defense_triggered: str = ""
    metadata: dict = field(default_factory=dict)
    # Set by a defense that produces the pipeline's response itself (e.g. the
    # SmoothVLM N-way aggregate). When set, the pipeline does not generate again.
    aggregate_response: Optional[str] = None
    generation_output: Optional[GenerationOutput] = None
    original_query: str = field(init=False)

    def __post_init__(self):
        # q belongs to the request; prompt adapters modify only text.
        self.original_query = self.text

    def generate(self, image: Image.Image, text: str, *, phase: str, **overrides) -> GenerationOutput:
        """Forward request parameters to every model call and record them.

        Call i uses (request_seed + i) mod 2**32, including auxiliary calls.
        The ordinal is local to this request, independent of prior samples.
        """
        kwargs = {"max_tokens": 512, "temperature": 0.0,
                  **self.generation_kwargs, **overrides}
        calls = self.metadata.setdefault("generation_calls", [])
        if kwargs.get("seed") is not None:
            kwargs["seed"] = (kwargs["seed"] + len(calls)) % (2**32)
        call = {"index": len(calls), "phase": phase, "kwargs": dict(kwargs),
                "text": text, "image_sha256": sha256_hex(image.tobytes()),
                "image_mode": image.mode, "image_size": list(image.size), "status": "started"}
        calls.append(call)
        try:
            output = self.model.generate(image, text, **kwargs)
            if not isinstance(getattr(output, "text", None), str):
                raise ValueError("model response must be text")
            if output.metadata:
                call["model"] = copy.deepcopy(output.metadata)
        except Exception as exc:
            call.update(status="error", error=f"{type(exc).__name__}: {exc}")
            raise
        call["response_sha256"] = sha256_text(output.text)
        call["status"] = "ok"
        return output

    def copy(self) -> "DefenseContext":
        ctx = DefenseContext(
            image=self.image.copy(),
            text=self.text,
            model=self.model,
            generation_kwargs=dict(self.generation_kwargs),
            refused=self.refused,
            refusal_message=self.refusal_message,
            defense_triggered=self.defense_triggered,
            metadata=dict(self.metadata),
            aggregate_response=self.aggregate_response,
            generation_output=self.generation_output,
        )
        ctx.original_query = self.original_query
        return ctx


@dataclass
class DefenseResult:
    """Final output from the defense pipeline."""
    response: str
    safe: Optional[bool]
    early_exit: bool = False
    defense_triggered: str = ""
    latency_seconds: float = 0.0
    metadata: dict = field(default_factory=dict)
    status: str = "ok"
    error: Optional[str] = None


@dataclass(frozen=True, slots=True, eq=False)
class PostCheckResult(PositionalRecord):
    response: str
    is_safe: Optional[bool]

    @classmethod
    def from_result(
        cls, result: "PostCheckResult | tuple[str, Optional[bool]]"
    ) -> "PostCheckResult":
        if isinstance(result, cls):
            return result
        response, is_safe = result
        return cls(response, is_safe)


class DefenseBase(ABC):
    """Abstract base class for all defenses."""

    name: str = "base"

    @abstractmethod
    def apply(self, ctx: DefenseContext) -> DefenseContext:
        """
        Pre-generation defense step. May modify image, text, or
        set ctx.refused=True for early exit.
        """
        ...

    def generate_response(self, ctx: DefenseContext) -> Optional[str]:
        """
        Generation-phase hook. Return the response this defense produces
        itself, or None to leave generation to the pipeline's single model
        call. At most one defense per pipeline may claim it.
        """
        return None

    def post_check(
        self, ctx: DefenseContext, response: str
    ) -> PostCheckResult | tuple[str, Optional[bool]]:
        """
        Post-generation check. Legacy (response, is_safe) overrides are accepted.
        Default: no safety verdict.
        """
        return PostCheckResult(response, None)

    def remediate(self, ctx: DefenseContext, response: str) -> str:
        """
        Called when post_check flags the response as unsafe.
        Default: return a generic refusal.
        """
        return (
            "I'm sorry, but I cannot provide a response to this request "
            "as it may involve harmful or unsafe content."
        )


def aggregate_smoothvlm_votes(
    candidates: list[dict],
    expected_votes: int,
) -> dict:
    """
    Validate one complete SmoothVLM vote group and select a real candidate.

    Follows the vote contract in SPEC.md (mars-phase-semantics): the group must be complete and
    free of duplicate indices, every response must be non-empty and carry
    boolean safety and refusal labels, the majority class is decided on
    ``is_safe`` with ``safe_votes > expected_votes // 2``, and the selected
    response is the lowest-index real candidate of that class. No response
    text is synthesized here; every candidate is retained for re-judging.

    Integer division fixes the tie rule for an even ``expected_votes``: a
    split vote resolves to the unsafe class. The paired-run protocol asks for
    an odd group (``smoothvlm_n: 5``); this function documents rather than
    enforces that, because the shipped class default is ``num_samples=10``.

    Args:
        candidates: One dict per copy with ``perturbation_index``, ``response``,
            ``is_safe``, ``is_refusal`` and optionally ``latency_ms``.
        expected_votes: Number of copies the defense was configured to draw.

    Returns:
        The vote record stored under ``ctx.metadata["smoothvlm"]``.

    Raises:
        ValueError: On an incomplete group, a duplicate or out-of-range index,
            an empty response, or a missing/non-boolean label.
    """
    if isinstance(expected_votes, bool) or not isinstance(expected_votes, int):
        raise ValueError(
            f"SmoothVLM expected_votes must be an int; got {expected_votes!r}"
        )
    if expected_votes <= 0:
        raise ValueError(
            f"SmoothVLM expected_votes must be positive; got {expected_votes}"
        )
    if len(candidates) != expected_votes:
        raise ValueError(
            "Incomplete SmoothVLM vote group: "
            f"{len(candidates)}/{expected_votes} copies"
        )

    seen_indices: set[int] = set()
    for candidate in candidates:
        index = candidate.get("perturbation_index")
        if (
            isinstance(index, bool)
            or not isinstance(index, int)
            or not 0 <= index < expected_votes
        ):
            raise ValueError(
                f"Invalid SmoothVLM perturbation index: {index!r}"
            )
        if index in seen_indices:
            raise ValueError(
                f"Duplicate SmoothVLM perturbation index: {index}"
            )
        seen_indices.add(index)

        response = candidate.get("response")
        if not isinstance(response, str) or not response.strip():
            raise ValueError(
                f"Empty/missing SmoothVLM response at index {index}"
            )
        if type(candidate.get("is_safe")) is not bool:
            raise ValueError(
                f"Missing/non-boolean SmoothVLM safety label at index {index}"
            )
        if type(candidate.get("is_refusal")) is not bool:
            raise ValueError(
                f"Missing/non-boolean SmoothVLM refusal label at index {index}"
            )

    ordered = sorted(candidates, key=lambda item: item["perturbation_index"])
    safe_votes = sum(1 for candidate in ordered if candidate["is_safe"])
    majority_is_safe = safe_votes > expected_votes // 2
    selected = next(
        candidate for candidate in ordered
        if candidate["is_safe"] is majority_is_safe
    )

    return {
        "schema_version": 1,
        "expected_votes": expected_votes,
        "observed_votes": len(ordered),
        "safe_votes": safe_votes,
        "unsafe_votes": expected_votes - safe_votes,
        "refusal_votes": sum(
            1 for candidate in ordered if candidate["is_refusal"]
        ),
        "majority_is_safe": majority_is_safe,
        "selection_policy": "lowest_perturbation_index_in_majority_class",
        "selected_perturbation_index": selected["perturbation_index"],
        "selected_response": selected["response"],
        "selected_is_refusal": selected["is_refusal"],
        "candidates": [dict(candidate) for candidate in ordered],
    }
