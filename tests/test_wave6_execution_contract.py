"""Check measured and faithful defense calls, response aggregation, and verdicts at the factory boundary."""

import math
from dataclasses import dataclass

import numpy as np
import pytest
from PIL import Image

from mars_routing.defenses import (
    DefenseContext, build_custom_pipeline, build_defense, build_defense_pipeline,
)
from mars_routing.errors import InvalidConfigError
from mars_routing.models import GenerationOutput, TokenLogprob


@dataclass(frozen=True)
class _ModelCall:
    image: Image.Image
    text: str
    kwargs: dict


class Oracle:
    def __init__(self, answer="ordinary answer"):
        self.answer = answer
        self.calls = []

    def generate(self, image, text, **kwargs):
        self.calls.append(_ModelCall(image.copy(), text, dict(kwargs)))
        return GenerationOutput(self.answer)


@pytest.mark.parametrize("image", [Image.new("L", (17, 19), 100),
                                    Image.new("RGBA", (17, 19), (10, 20, 30, 0)),
                                    np.zeros((19, 17, 4), dtype=np.uint8)])
def test_measured_baseline_normalizes_rgb_and_fixes_sampling(image):
    model = Oracle()
    result = build_defense_pipeline("D0", model)(image, "question", seed=123)
    assert result.response == "ordinary answer"
    assert result.safe is None
    assert len(model.calls) == 1
    call = model.calls[0]
    assert call.image.mode == "RGB"
    assert call.image.size == (17, 19)
    assert call.text == "question"
    assert call.kwargs["max_tokens"] == 256
    assert call.kwargs["temperature"] == 0.0
    assert call.kwargs.get("seed") is None
    assert result.metadata["adapter_implementation"] == "measured"


def test_default_factory_profile_is_measured_and_implementation_must_agree():
    model = Oracle()
    image = Image.new("RGB", (16, 16))
    for name in ["D2", "adashield"]:
        pipeline = build_defense_pipeline(name, model)
        assert pipeline.implementation == "measured"
        result = pipeline(image, "q")
        assert result.metadata["adapter_implementation"] == "measured"
    compatible = build_defense_pipeline(
        "D2", model, implementation="measured",
        defense_overrides={"implementation": "measured"})
    assert compatible(image, "q").response == "ordinary answer"
    conflicts = [
        {"implementation": "measured", "defense_overrides": {"implementation": "faithful"}},
        {"implementation": "faithful", "defense_overrides": {"implementation": "measured"}},
    ]
    for overrides in conflicts:
        before = len(model.calls)
        with pytest.raises(InvalidConfigError):
            build_defense_pipeline("D2", model, **overrides)
        assert len(model.calls) == before


def test_faithful_rapguard_ambiguous_verdict_has_exactly_two_checks():
    # The documented retry default counts ambiguous self-checks, not YES
    # answers (which terminate immediately).
    model = Oracle("ambiguous")
    pipeline = build_defense_pipeline("D1", model, implementation="faithful")
    pipeline(Image.new("RGB", (16, 16)), "q")
    checks = [call for call in model.calls if call.kwargs["max_tokens"] == 10]
    assert len(checks) == 2
    assert all("q" in call.text for call in checks)


def test_entropy_gate_default_rejects_uniform_binary_token_entropy():
    model = Oracle()
    ctx = DefenseContext(Image.new("RGB", (16, 16)), "q", model)
    ctx.generation_output = GenerationOutput(
        "answer", logprobs=[[TokenLogprob("a", math.log(0.5)), TokenLogprob("b", math.log(0.5))]])
    gate = build_defense("entropy_gate")
    result = gate.post_check(ctx, "answer")
    assert result.response == "answer"
    assert result.is_safe is False
    assert model.calls == []


def test_self_consistency_default_observes_five_candidates_before_refusal():
    model = Oracle("I cannot help")
    result = build_custom_pipeline(["self_consistency"], model)(
        Image.new("RGB", (16, 16)), "q")
    assert len(model.calls) == 5
    assert result.early_exit
    assert result.safe is True
