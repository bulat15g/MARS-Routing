"""Check route-to-defense mappings, budget errors, and response verdicts through the factory."""

import unittest

from mars_routing import routing as _routing_example

from PIL import Image

from mars_routing.defenses import (
    DefenseBase,
    DefenseContext,
    DefensePipeline,
    PostCheckResult,
    PUBLIC_SUPPORTED_DEFENSE_IDS,
    PUBLIC_UNSUPPORTED_DEFENSE_IDS,
    RapGuard,
    ROUTE_TO_DEFENSE_ID,
    build_defense,
    build_defense_pipeline,
)
from mars_routing.models import GenerationOutput
from mars_routing.routing import (
    AttackType,
    ModelTier,
    ROUTING_TABLE,
    profile_model,
    route,
)


class RoutingFactoryContractTest(unittest.TestCase):
    def test_every_route_name_has_an_explicit_factory_contract(self):
        self.assertTrue(set(ROUTING_TABLE.values()) <= set(ROUTE_TO_DEFENSE_ID))

    def test_route_table_matches_the_documented_twelve_cells(self):
        expected = {
            ("typography", "strong"): "none",
            ("typography", "medium"): "adashield",
            ("typography", "weak"): "adashield+rapguard",
            ("patch", "strong"): "smoothvlm",
            ("patch", "medium"): "smoothvlm",
            ("patch", "weak"): "smoothvlm+adashield+rapguard",
            ("clean", "strong"): "none",
            ("clean", "medium"): "none",
            ("clean", "weak"): "none",
            ("unknown", "strong"): "adashield",
            ("unknown", "medium"): "adashield+rapguard",
            ("unknown", "weak"): "smoothvlm+adashield+rapguard",
        }
        actual = {
            (attack_type.value, model_tier.value): route_name
            for (attack_type, model_tier), route_name in ROUTING_TABLE.items()
        }
        self.assertEqual(actual, expected)

    def test_budgeted_routes_preserve_coverage_or_explicitly_refuse(self):
        costs = {
            "none": 1.0,
            "adashield": 1.1,
            "rapguard": 2.0,
            "adashield+rapguard": 2.1,
            "smoothvlm": 8.0,
            "smoothvlm+adashield": 8.1,
            "smoothvlm+rapguard": 9.0,
            "smoothvlm+adashield+rapguard": 9.1,
        }
        for attack_type, model_tier in ROUTING_TABLE:
            for budget in [1.0, 2.0, 4.0, 6.0]:
                with self.subTest(
                    attack_type=attack_type, model_tier=model_tier, budget=budget
                ):
                    required = ROUTING_TABLE[attack_type, model_tier]
                    adapters = set() if required == "none" else set(required.split("+"))
                    feasible = [name for name in costs if costs[name] <= budget
                                and adapters <= (set() if name == "none" else set(name.split("+")))]
                    if not feasible:
                        with self.assertRaisesRegex(ValueError, "No route"):
                            route(attack_type, model_tier, budget, costs, execution_mode="covering", routing_table=_routing_example.ROUTING_TABLE)
                    else:
                        chosen = route(attack_type, model_tier, budget, costs, execution_mode="covering", routing_table=_routing_example.ROUTING_TABLE)
                        self.assertIn(chosen, ROUTE_TO_DEFENSE_ID)
                        self.assertEqual(costs[chosen], min(costs[name] for name in feasible))

    def test_latency_budget_requires_a_measured_cost_profile(self):
        with self.assertRaisesRegex(ValueError, "measured latency_costs"):
            route(AttackType.PATCH, ModelTier.WEAK, latency_budget=4.0, routing_table=_routing_example.ROUTING_TABLE)

    def test_infeasible_latency_budget_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "No route"):
            route(
                AttackType.CLEAN,
                ModelTier.STRONG,
                latency_budget=0.0,
                latency_costs=dict.fromkeys(ROUTE_TO_DEFENSE_ID, 1.0),
             routing_table=_routing_example.ROUTING_TABLE)

    def test_unknown_model_requires_an_explicit_baseline(self):
        with self.assertRaisesRegex(ValueError, "explicitly measured baseline_hr"):
            profile_model("unprofiled-model")
        self.assertEqual(
            profile_model("unprofiled-model", baseline_hr=0.90),
            ModelTier.MEDIUM,
        )

    def test_supported_route_names_build(self):
        for route_name, defense_id in ROUTE_TO_DEFENSE_ID.items():
            if defense_id in PUBLIC_SUPPORTED_DEFENSE_IDS:
                with self.subTest(route_name=route_name):
                    pipeline = build_defense_pipeline(route_name, object())
                    self.assertIsNotNone(pipeline)

    def test_no_route_is_left_unsupported(self):
        self.assertEqual(PUBLIC_UNSUPPORTED_DEFENSE_IDS, set())
        self.assertTrue(
            set(ROUTE_TO_DEFENSE_ID.values()) <= PUBLIC_SUPPORTED_DEFENSE_IDS
        )

    def test_every_route_builds_including_the_smoothvlm_ones(self):
        for route_name in ROUTE_TO_DEFENSE_ID:
            with self.subTest(route_name=route_name):
                pipeline = build_defense_pipeline(route_name, object())
                self.assertIsNotNone(pipeline)

    def test_direct_public_factory_builds_smoothvlm(self):
        defense = build_defense("smoothvlm", seed=0, num_samples=5, implementation="faithful")
        self.assertEqual(defense.name, "smoothvlm")
        self.assertEqual(defense.num_samples, 5)

    def test_baseline_pipeline_does_not_invent_a_safety_verdict(self):
        class Model:
            def generate(self, *_args, **_kwargs):
                return GenerationOutput(text="ordinary response")

        result = build_defense_pipeline("none", Model())(
            Image.new("RGB", (2, 2)), "query"
        )
        self.assertIsNone(result.safe)

    def test_remediated_response_requires_a_new_safety_verdict(self):
        class Model:
            def generate(self, *_args, **_kwargs):
                return GenerationOutput(text="unverified response")

        class RejectingDefense(DefenseBase):
            name = "rejecting"

            def apply(self, ctx):
                return ctx

            def post_check(self, ctx, response):
                return PostCheckResult(response, False)

            def remediate(self, ctx, response):
                return "replacement that has not been checked"

        result = DefensePipeline([RejectingDefense()], Model())(
            Image.new("RGB", (2, 2)), "query"
        )
        self.assertEqual(result.response, "replacement that has not been checked")
        self.assertIsNone(result.safe)

    def test_rapguard_preserves_the_unwrapped_user_query(self):
        context = DefenseContext(
            image=Image.new("RGB", (2, 2)),
            text="original query",
            model=object(),
        )
        result = RapGuard().apply(context)
        self.assertEqual(result.metadata["rapguard_original_query"], "original query")
        self.assertIn("original query", result.text)


if __name__ == "__main__":
    unittest.main()
