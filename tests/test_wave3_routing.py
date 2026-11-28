"""Check assigned and covering routes, budget limits, and loading the router by file path."""

import importlib.util
import itertools
import json
import os
from pathlib import Path
import unittest

import numpy as np
from PIL import Image

from mars_routing import routing
from mars_routing import routing as _routing_example
from mars_routing.configured_routing import route_with_policy, content_hash
from mars_routing.policy_tables import build_routing_table
from mars_routing.route_selection import ROUTE_ORDER, RoutingInfeasibleError, select_covering_route
from tests.test_measured_routing import configured


def load_by_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Wave3RoutingTest(unittest.TestCase):
    def test_direct_path_import_without_package_or_sys_path_changes(self):
        module = load_by_path("standalone_routing", Path(routing.__file__))
        self.assertEqual(len(module.ROUTING_TABLE), 12)
        for key, expected in module.ROUTING_TABLE.items():
            self.assertEqual(module.route(*key, routing_table=_routing_example.ROUTING_TABLE), expected)

    def test_actual_unmodified_marslib_loads_new_routing(self):
        configured = os.environ.get("MARS_ARCHIVE_LOADER")
        if not configured or not Path(configured).is_file():
            self.skipTest("set MARS_ARCHIVE_LOADER to the authorized loader source file (see PROVENANCE.md)")
        path = Path(configured).resolve()
        helper = load_by_path("archived_marslib", path)
        # Only relocate the repo: the archived loader implementation is real.
        helper.CANONICAL_ROUTING_PATH = Path(routing.__file__)
        self.assertEqual(helper.canonical_table_as_strings(), {
            f"{a.value}|{t.value}": name for (a, t), name in routing.ROUTING_TABLE.items()
        })
        self.assertEqual(helper.canonical_thresholds(), routing.DEFAULT_THRESHOLDS)

    def test_assigned_mode_all_binary_profiles_routes_and_budgets(self):
        # Finite proof: 256 profiles × 8 assigned routes × 4 budgets.
        for values in itertools.product((0., 1.), repeat=8):
            costs = dict(zip(ROUTE_ORDER, values))
            for required, budget in itertools.product(ROUTE_ORDER, (None, 0., .5, 1.)):
                table = dict.fromkeys(routing.ROUTING_TABLE, required)
                kwargs = dict(latency_budget=budget, latency_costs=costs, routing_table=table)
                attack = routing.AttackType.PATCH
                tier = routing.ModelTier.MEDIUM
                if budget is not None and costs[required] > budget:
                    with self.assertRaises(RoutingInfeasibleError):
                        routing.route(attack, tier, **kwargs)
                else:
                    self.assertEqual(routing.route(attack, tier, **kwargs), required)

    def test_covering_budget_only_admits_the_unconstrained_minimum_7_2_6(self):
        for values in itertools.product((0., 1.), repeat=8):
            costs = dict(zip(ROUTE_ORDER, values))
            for required in ROUTE_ORDER:
                chosen = select_covering_route(required, latency_costs=costs)
                for budget in [0., .5, 1.]:
                    if budget >= costs[chosen]:
                        self.assertEqual(select_covering_route(required, budget, costs), chosen)
                    else:
                        with self.assertRaises(RoutingInfeasibleError):
                            select_covering_route(required, budget, costs)

    def test_built_table_is_not_replaced_by_a_cheaper_cover(self):
        costs = dict.fromkeys(ROUTE_ORDER, 4.)
        costs.update({"adashield": 2., "adashield+rapguard": 1.})
        built = build_routing_table(
            {"patch": {"adashield": .95, "adashield+rapguard": .80}},
            {"patch": {"patch": 1.}}, {"patch": 1.},
            latency_budget=3, latency_costs=costs,
        )
        self.assertEqual(built, {"patch": "adashield"})
        policy = configured("patch", built["patch"])
        image = Image.new("RGB", (16, 16))
        selected = route_with_policy(image, "medium", policy, latency_budget=3, latency_costs=costs)
        self.assertEqual(selected.route, "adashield")
        self.assertEqual(selected.trace["assigned_route"], "adashield")
        self.assertEqual(selected.trace["execution_mode"], "assigned")
        self.assertEqual(selected.trace["latency_budget"], 3)
        self.assertEqual(selected.trace["latency_profile_sha256"], content_hash(costs))
        selected = route_with_policy(image, "medium", policy, latency_budget=3,
                                     latency_costs=costs, execution_mode="covering")
        self.assertEqual(selected.route, "adashield+rapguard")
        self.assertEqual(selected.trace["assigned_route"], "adashield")
        with self.assertRaises(RoutingInfeasibleError):
            route_with_policy(image, "medium", policy, latency_budget=1, latency_costs=costs)

    def test_k_zero_unknown_before_all_priority_rules(self):
        for shape in [(2, 2), (15, 15), (15, 2000), (2000, 15)]:
            for value in [0, 127, 255]:
                classification = routing.classify_attack_type(
                    np.full(shape, value, dtype=np.uint8), thresholds=_routing_example.DEFAULT_THRESHOLDS)
                self.assertEqual(classification.attack_type, routing.AttackType.UNKNOWN)
                self.assertEqual(classification.features["cv"], 0.)
                self.assertEqual(classification.features["mean_var"], 0.)
        noise = np.random.default_rng(0).integers(0, 256, (15, 2000), dtype=np.uint8)
        self.assertEqual(routing.classify_attack_type(noise, thresholds=_routing_example.DEFAULT_THRESHOLDS).attack_type,
                         routing.AttackType.UNKNOWN)

    def test_official_qwen_ids_are_explicit_aliases(self):
        for name in ["Qwen3-VL-8B", "Qwen3-VL-32B", "Qwen2.5-VL-7B", "Qwen2.5-VL-32B"]:
            self.assertEqual(routing.profile_model(f"Qwen/{name}-Instruct"), routing.profile_model(name))
        with self.assertRaises(ValueError):
            routing.profile_model("unrelated-Qwen3-VL-8B-Instruct")

    def test_numpy_scalar_thresholds_and_costs(self):
        routing.classify_attack_type(np.zeros((16, 16), dtype=np.uint8),
                                     {"edge_threshold": np.float32(.08), "gradient_threshold": np.int64(30)})
        self.assertEqual(routing.route("clean", "medium", np.float32(1), {"none": np.int64(1)}, routing_table=_routing_example.ROUTING_TABLE), "none")
        selected = route_with_policy(Image.new("L", (16, 16)), "medium", configured("clean", "none"),
                                     latency_budget=np.float32(1), latency_costs={"none": np.int64(1)})
        self.assertEqual(json.loads(json.dumps(selected.trace))["latency_budget"], 1.)


if __name__ == "__main__":
    unittest.main()
