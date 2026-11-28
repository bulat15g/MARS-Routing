"""Check malformed defense hooks, selection errors before inference, and complete public execution traces."""

from PIL import Image
import pytest

from mars_routing.defenses import DefenseBase, DefensePipeline, PostCheckResult
from mars_routing.models import GenerationOutput
from mars_routing.configured_routing import run_with_policy
from tests.test_configured_routing import leaf_policy


class CountingOracle:
    def __init__(self):
        self.calls = 0

    def generate(self, *_args, **_kwargs):
        self.calls += 1
        return GenerationOutput("A bicycle.")


@pytest.mark.parametrize("phase,expected", (
    ("apply", "ApplyError"), ("generation", "GenerationError"),
    ("post_check", "PostCheckError"), ("remediation", "RemediationError")))
@pytest.mark.parametrize("raises", (False, True))
def test_hook_contract_rejects_malformed_phase_values(phase, expected, raises):
    def fail(value):
        if raises:
            raise RuntimeError("hook failure")
        return value

    class Hooks(DefenseBase):
        name = "test_hook"

        def apply(self, ctx):
            return fail(None) if phase == "apply" else ctx

        def generate_response(self, ctx):
            return fail(42) if phase == "generation" else None

        def post_check(self, ctx, response):
            if phase == "post_check":
                return fail(PostCheckResult(response, "unknown"))
            return PostCheckResult(response, False)

        def remediate(self, ctx, response):
            return fail(42)

    model = CountingOracle()
    with pytest.raises(ValueError) as caught:
        DefensePipeline([Hooks()], model)(Image.new("RGB", (17, 19)), "Q")
    exc = caught.value
    assert type(exc).__name__ == expected
    assert exc.phase == phase
    assert exc.result.status == "error"
    assert exc.result.response == ""
    assert exc.result.safe is None
    assert not exc.result.early_exit
    assert exc.result.metadata["phase_trace"][-1]["phase"] == phase
    assert exc.result.metadata["phase_trace"][-1]["status"] == "error"
    assert model.calls == (0 if phase in ("apply", "generation") else 1)


def test_post_check_rejects_legacy_tuple_as_a_phase_error():
    class LegacyHook(DefenseBase):
        name = "legacy_hook"

        def apply(self, ctx):
            return ctx

        def post_check(self, ctx, response):
            return response, False

    model = CountingOracle()
    with pytest.raises(ValueError) as caught:
        DefensePipeline([LegacyHook()], model)(Image.new("RGB", (17, 19)), "Q")
    assert caught.value.phase == "post_check"
    assert caught.value.result.status == "error"
    assert caught.value.result.safe is None
    assert caught.value.result.error == "ValueError: post_check must return (text, bool or None)"
    assert model.calls == 1


@pytest.mark.parametrize("kind,expected", (
    ("input", "InvalidInputError"), ("profile", "InvalidProfileError"),
    ("table", "PolicyError"), ("budget", "InvalidBudgetError"),
    ("infeasible", "RoutingInfeasibleError")))
def test_public_run_rejects_all_five_selection_errors_before_inference(kind, expected):
    image = None if kind == "input" else Image.new("RGB", (17, 19))
    tier = "invented" if kind == "profile" else "medium"
    policy = {} if kind == "table" else leaf_policy()
    budget = {"latency_budget": 0.} if kind in ("budget", "infeasible") else {}
    if kind == "infeasible":
        budget["latency_costs"] = {"none": 1.}
    oracle = CountingOracle()
    with pytest.raises(ValueError) as caught:
        run_with_policy(image, "Q", oracle, tier, policy, **budget)
    assert type(caught.value).__name__ == expected
    assert oracle.calls == 0


def test_public_run_persists_selection_and_execution_in_one_trace():
    oracle = CountingOracle()
    run = run_with_policy(Image.new("RGB", (17, 19)), "Q", oracle,
                          "medium", leaf_policy(), latency_budget=0.,
                          latency_costs={"none": 0.})
    assert run.route == "none"
    assert run.trace["route"] == "none"
    assert run.trace["assigned_route"] == "none"
    assert run.trace["predicted_class"] == "clean"
    assert run.trace["model_tier"] == "medium"
    assert run.trace["execution_mode"] == "assigned"
    assert run.result.metadata["routing"] == run.trace
    assert len(run.result.metadata["generation_calls"]) == oracle.calls == 1
