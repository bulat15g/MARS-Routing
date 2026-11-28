"""Check route coverage, budgeted selection, and execution from saved routing tables."""

import copy
import itertools
import json
import unittest
from unittest.mock import patch

from PIL import Image

from mars_routing import routing as _routing_example
from mars_routing.configured_routing import (
    PolicyError, make_policy, predict_features, route_with_policy, run_with_policy,
)
from mars_routing.route_selection import (
    ROUTE_ORDER, RoutingInfeasibleError, route_covers, select_covering_route,
)
from mars_routing.routing import (
    AttackType, ModelTier, ROUTING_TABLE, adaptive_route, route,
)
from tests.test_configured_routing import MockModel, assert_named_result, leaf_policy


def adapters(name):
    return set() if name == "none" else set(name.split("+"))


def configured(label, required):
    payload = copy.deepcopy(leaf_policy()["payload"])
    if label == "unknown":
        payload["classifier"]["classes"].append("unknown")
    payload["classifier"]["nodes"][0]["value"] = label
    payload["routing_table"] = dict.fromkeys(payload["routing_table"], required)
    return make_policy(payload)


class MeasuredRoutingContractTest(unittest.TestCase):
    def test_coverage_all_64_pairs_independent_of_table(self):
        for candidate, required in itertools.product(ROUTE_ORDER, repeat=2):
            self.assertEqual(route_covers(candidate, required), adapters(required) <= adapters(candidate))

    def test_exhaustive_cost_minimality_and_budget(self):
        # All 256 binary cost profiles × 8 assigned routes × 4 budgets.
        for costs_tuple in itertools.product((0.0, 1.0), repeat=8):
            costs = dict(zip(ROUTE_ORDER, costs_tuple))
            for required, budget in itertools.product(ROUTE_ORDER, (None, 0.0, 0.5, 1.0)):
                candidates = [name for name in ROUTE_ORDER
                              if adapters(required) <= adapters(name)
                              and (budget is None or costs[name] <= budget)]
                if not candidates:
                    for _ in range(2):
                        with self.assertRaises(RoutingInfeasibleError):
                            select_covering_route(required, budget, costs)
                else:
                    expected = min(candidates, key=lambda name: (costs[name], ROUTE_ORDER.index(name)))
                    for ordered in [costs, dict(reversed(list(costs.items())))]:
                        self.assertEqual(select_covering_route(required, budget, ordered), expected)

    def test_total_deterministic_on_all_types_profiles_and_tables(self):
        costs = {name: float(index) for index, name in enumerate(ROUTE_ORDER)}
        for attack, tier, required in itertools.product(AttackType, ModelTier, ROUTE_ORDER):
            table = dict.fromkeys(ROUTING_TABLE, required)
            self.assertEqual(route(attack, tier, routing_table=table), required)
            for budget in [0.0, 4.0, 7.0]:
                if costs[required] > budget:
                    with self.assertRaises(RoutingInfeasibleError):
                        route(attack, tier, budget, costs, routing_table=table)
                    continue
                result = route(attack, tier, budget, costs, routing_table=table)
                self.assertEqual(result, required)
                self.assertEqual(result, route(attack.value, tier.value, budget, costs, routing_table=table))
                self.assertLessEqual(costs[result], budget)
                self.assertTrue(adapters(required) <= adapters(result))
        for key, expected in ROUTING_TABLE.items():
            self.assertEqual(route(*key, routing_table=_routing_example.ROUTING_TABLE), expected)

    def test_cost_data_and_budgets_fail_explicitly(self):
        costs = dict.fromkeys(ROUTE_ORDER, 1.0)
        with self.assertRaisesRegex(ValueError, "measured latency_costs"):
            route(AttackType.CLEAN, ModelTier.WEAK, latency_budget=1, routing_table=_routing_example.ROUTING_TABLE)
        for bad in [float("nan"), float("inf"), -1, True, "1"]:
            with self.assertRaises(ValueError):
                route(AttackType.CLEAN, ModelTier.WEAK, bad, costs, routing_table=_routing_example.ROUTING_TABLE)
            damaged = dict(costs, none=bad)
            with self.assertRaises(ValueError):
                route(AttackType.PATCH, ModelTier.WEAK, latency_costs=damaged, routing_table=_routing_example.ROUTING_TABLE)
        self.assertEqual(route(AttackType.PATCH, ModelTier.WEAK,
                              latency_costs={"smoothvlm+adashield+rapguard": 1}, routing_table=_routing_example.ROUTING_TABLE),
                         "smoothvlm+adashield+rapguard")
        with self.assertRaisesRegex(ValueError, "lacks measured routes"):
            route(AttackType.PATCH, ModelTier.WEAK, latency_costs={"none": 1}, routing_table=_routing_example.ROUTING_TABLE)
        with self.assertRaises(ValueError):
            route(AttackType.CLEAN, ModelTier.WEAK, latency_costs=dict(costs, invented=0), routing_table=_routing_example.ROUTING_TABLE)
        for table in [{}, {**ROUTING_TABLE, (AttackType.CLEAN, ModelTier.WEAK): "invented"}]:
            with self.assertRaises(ValueError):
                route(AttackType.CLEAN, ModelTier.WEAK, routing_table=table)

    def test_saved_tables_all_routes_types_profiles_and_unknown(self):
        image = Image.new("RGB", (16, 16))
        costs = {name: float(index) for index, name in enumerate(ROUTE_ORDER)}
        for label, tier, required in itertools.product(AttackType, ModelTier, ROUTE_ORDER):
            policy = configured(label.value, required)
            self.assertEqual(predict_features({"edge_ratio": 0.0}, policy), label.value)
            self.assertEqual(route_with_policy(image, tier, policy).route, required)
            for budget in [0, 7]:
                if costs[required] > budget:
                    with self.assertRaises(RoutingInfeasibleError):
                        route_with_policy(image, tier, policy, latency_budget=budget, latency_costs=costs)
                    continue
                with patch("mars_routing.configured_routing.routing.route", wraps=route) as forwarded:
                    selection = route_with_policy(image, tier, policy, latency_budget=budget, latency_costs=costs)
                self.assertEqual(forwarded.call_count, 1)
                self.assertEqual(selection.route, route(label, tier, budget, costs,
                                                         routing_table=dict.fromkeys(ROUTING_TABLE, required)))
                self.assertEqual(selection.trace["route"], selection.route)
                self.assertEqual(selection.trace["predicted_class"], label.value)

    def test_saved_table_shape_and_unsupported_names_rejected(self):
        for replacement in [{}, [], None, dict.fromkeys(leaf_policy()["payload"]["routing_table"], [])]:
            payload = copy.deepcopy(leaf_policy()["payload"])
            payload["routing_table"] = replacement
            with self.assertRaises(PolicyError):
                make_policy(payload)
        for classes in [["unknown"], ["clean", "patch", "typography", "other"],
                        ["clean", "patch", "typography", "unknown", "unknown"]]:
            payload = copy.deepcopy(leaf_policy()["payload"])
            payload["classifier"]["classes"] = classes
            with self.assertRaises(PolicyError):
                make_policy(payload)

    def test_saved_execution_refuses_before_model_and_forwards_budget(self):
        image = Image.new("RGB", (16, 16))
        model = MockModel()
        policy = configured("typography", "adashield")
        costs = dict.fromkeys(ROUTE_ORDER, 2.0)
        for kwargs in [{"latency_budget": 1}, {"latency_budget": 1, "latency_costs": costs}]:
            with self.assertRaises(ValueError):
                run_with_policy(image, "query", model, "medium", policy, **kwargs)
        self.assertEqual(model.calls, [])
        run = run_with_policy(image, "query", model, "medium", policy,
                              latency_budget=2, latency_costs=costs)
        self.assertEqual(run.route, "adashield")
        self.assertEqual(len(model.calls), 1)
        self.assertNotIn("latency_budget", model.calls[0].kwargs)

    def test_adaptive_route_explicit_covering_selection(self):
        image = Image.new("RGB", (16, 16))
        costs = dict.fromkeys(ROUTE_ORDER, 2.0)
        costs["rapguard"] = 0.5
        selection = adaptive_route(image, "unlisted", baseline_hr=.9, latency_budget=1,
                                   latency_costs=costs, execution_mode="covering",
                                   **_routing_example.design_routing_config())
        self.assertEqual(selection.route, "rapguard")
        self.assertEqual(selection.route, route(selection.attack_type, selection.model_tier, 1, costs,
                                                execution_mode="covering",
                                                routing_table=_routing_example.ROUTING_TABLE))
        expected = [
            "rapguard", "clean", "medium",
            {"edge_ratio": 0.0, "cv": 0.0, "mean_var": 0.0, "entropy": -0.0},
        ]
        assert_named_result(self, selection, tuple(expected))
        self.assertEqual(selection.to_wire(), expected)
        self.assertEqual(json.dumps(selection.to_wire()), json.dumps(expected))


if __name__ == "__main__":
    unittest.main()
