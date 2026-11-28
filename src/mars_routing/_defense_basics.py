"""Define shared defense hooks, request records, and vote selection.
See docs/defenses.md#request-protocol."""

import copy
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

from PIL import Image

from mars_routing.helpers.hashing import sha256_hex, sha256_text
from mars_routing.helpers.records import PositionalRecord
from mars_routing.models import GenerationOutput, VLLMModel


@dataclass
class DefenseContext:
    """Mutable state for one defense pipeline request.
    See docs/defenses.md#request-protocol."""
    image: Image.Image
    text: str
    model: VLLMModel
    generation_kwargs: dict = field(default_factory=dict)
    refused: bool = False
    refusal_message: str = ""
    defense_triggered: str = ""
    metadata: dict = field(default_factory=dict)
    aggregate_response: Optional[str] = None
    generation_output: Optional[GenerationOutput] = None
    original_query: str = field(init=False)

    def __post_init__(self):
        self.original_query = self.text

    def generate(self, image: Image.Image, text: str, *, phase: str, **overrides) -> GenerationOutput:
        """Call the model with request parameters and append a trace record.
        See docs/defenses.md#request-parameters-and-trace."""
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
    """Response, verdict, and trace from one pipeline request.
    See docs/defenses.md#request-protocol."""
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
    """Return text and an optional verdict from a post-check.
    See docs/defenses.md#request-protocol."""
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
    """Base interface for defense adapters.
    See docs/defenses.md#request-protocol."""

    name: str = "base"

    @abstractmethod
    def apply(self, ctx: DefenseContext) -> DefenseContext:
        """Return the context after pre-generation processing.
        See docs/defenses.md#request-protocol."""
        ...

    def generate_response(self, ctx: DefenseContext) -> Optional[str]:
        """Return an adapter response or defer generation.
        See docs/defenses.md#request-protocol."""
        return None

    def post_check(
        self, ctx: DefenseContext, response: str
    ) -> PostCheckResult | tuple[str, Optional[bool]]:
        """Return the current text and an optional safety verdict.
        See docs/defenses.md#request-protocol."""
        return PostCheckResult(response, None)

    def remediate(self, ctx: DefenseContext, response: str) -> str:
        """Return replacement text for a flagged response.
        See docs/defenses.md#request-protocol."""
        return (
            "I'm sorry, but I cannot provide a response to this request "
            "as it may involve harmful or unsafe content."
        )


def aggregate_smoothvlm_votes(
    candidates: list[dict],
    expected_votes: int,
) -> dict:
    """Validate a complete vote group and select one real candidate.
    See docs/defenses.md#vote-record."""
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
