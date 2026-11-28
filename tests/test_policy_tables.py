"""Compare table objectives and worst-case values with independent finite enumeration."""

import copy
import itertools
import unittest

from mars_routing.policy_tables import (
    best_constant_route, build_routing_table, expected_policy_value,
    oracle_value, worst_case_value,
)
from mars_routing.route_selection import ROUTE_ORDER, RoutingInfeasibleError, select_covering_route


class PolicyTablesContractTest(unittest.TestCase):
    def test_formula_matches_direct_enumeration(self):
        effects = {"clean": {"none": .8, "adashield": .3},
                   "patch": {"none": .1, "adashield": .9}}
        confusion = {"clean": {"clean": .75, "patch": .25},
                     "patch": {"clean": .5, "patch": .5}}
        priors = {"clean": .25, "patch": .75}
        table = {"clean": "none", "patch": "adashield"}
        # 16 equiprobable records: 3 clean->clean, 1 clean->patch,
        # 6 patch->clean, 6 patch->patch. Independent of the formula's loops.
        direct = (sum([.8] * 3 + [.3] + [.1] * 6 + [.9] * 6)) / 16
        self.assertAlmostEqual(expected_policy_value(table, effects, confusion, priors), direct)
        # P(patch | predicted clean) = 2/3: the best route is adashield,
        # even in that cell, contrary to treating C's columns as posteriors.
        self.assertEqual(build_routing_table(effects, confusion, priors),
                         {"clean": "adashield", "patch": "adashield"})

    def test_exhaustive_optimality_vs_all_policies_constant_and_oracle(self):
        # 16 binary effect matrices × 9 confusion matrices × 3 priors ×
        # 4 cost profiles × 3 budgets = 5,184 finite design problems.
        routes = ("none", "adashield")
        labels = ("clean", "patch")
        for outcomes in itertools.product((0.0, 1.0), repeat=4):
            effects = {label: dict(zip(routes, outcomes[2*i:2*i+2])) for i, label in enumerate(labels)}
            for clean_prob, patch_prob, prior_prob in itertools.product((0., .5, 1.), repeat=3):
                confusion = {"clean": {"clean": clean_prob, "patch": 1-clean_prob},
                             "patch": {"clean": patch_prob, "patch": 1-patch_prob}}
                priors = {"clean": prior_prob, "patch": 1-prior_prob}
                for profile in itertools.product((0., 1.), repeat=2):
                    costs = dict(zip(routes, profile))
                    for budget in [None, 0., 1.]:
                        options = [name for name in routes if budget is None or costs[name] <= budget]
                        kwargs = {"latency_budget": budget, "latency_costs": costs}
                        if not options:
                            for call in [build_routing_table,]:
                                with self.assertRaises(RoutingInfeasibleError):
                                    call(effects, confusion, priors, **kwargs)
                            for call in [best_constant_route, oracle_value]:
                                with self.assertRaises(RoutingInfeasibleError):
                                    call(effects, priors, **kwargs)
                            continue
                        table = build_routing_table(effects, confusion, priors, **kwargs)
                        actual = expected_policy_value(table, effects, confusion, priors)
                        # Enumerate every feasible table independently.
                        all_scores = [sum(priors[a] * confusion[a][b] * effects[a][candidate[i]]
                                          for a in labels for i, b in enumerate(labels))
                                      for candidate in itertools.product(options, repeat=2)]
                        self.assertAlmostEqual(actual, max(all_scores))
                        constant = best_constant_route(effects, priors, **kwargs)
                        direct_constant = max(sum(priors[a] * effects[a][d] for a in labels) for d in options)
                        self.assertAlmostEqual(constant["value"], direct_constant)
                        self.assertGreaterEqual(actual + 1e-12, constant["value"])
                        direct_oracle = sum(priors[a] * max(effects[a][d] for d in options) for a in labels)
                        self.assertAlmostEqual(oracle_value(effects, priors, **kwargs), direct_oracle)
                        self.assertLessEqual(actual, direct_oracle + 1e-12)
                        reversed_effects = {a: dict(reversed(list(effects[a].items()))) for a in reversed(labels)}
                        reversed_confusion = {a: dict(reversed(list(confusion[a].items()))) for a in reversed(labels)}
                        self.assertEqual(table, build_routing_table(reversed_effects, reversed_confusion,
                                                                   dict(reversed(list(priors.items()))), **kwargs))

    def test_ties_zero_probability_unknown_and_input_immutability(self):
        effects = {"clean": {"adashield": 1., "none": 0.},
                   "patch": {"adashield": 0., "none": 1.}}
        confusion = {a: {"clean": 1., "unknown": 0.} for a in effects}
        prior = {"clean": .75, "patch": .25}
        before = copy.deepcopy(dict(effects=effects, confusion=confusion, priors=prior))
        self.assertEqual(build_routing_table(effects, confusion, prior),
                         {"clean": "adashield", "unknown": "adashield"})
        prior = {"clean": .5, "patch": .5}
        self.assertEqual(build_routing_table(effects, confusion, prior),
                         {"clean": "none", "unknown": "none"})
        self.assertEqual(best_constant_route(effects, prior)["route"], "none")
        self.assertEqual(dict(effects=effects, confusion=confusion, priors={"clean": .75, "patch": .25}),
                         before)

    def test_worst_case_matches_all_reachable_choices(self):
        effects = {"clean": {"none": .9, "adashield": .5},
                   "patch": {"none": .1, "adashield": .8}}
        priors = {"clean": .25, "patch": .75}
        table = {"clean": "none", "patch": "adashield", "unknown": "none"}
        nonempty = [list(combo) for size in [1, 2, 3]
                    for combo in itertools.combinations(table, size)]
        for clean, patch in itertools.product(nonempty, repeat=2):
            reachable = {"clean": clean, "patch": patch}
            direct = min(.25 * effects["clean"][table[a]] + .75 * effects["patch"][table[b]]
                         for a, b in itertools.product(clean, patch))
            self.assertAlmostEqual(worst_case_value(table, effects, priors, reachable), direct)
        with self.assertRaises(ValueError):
            worst_case_value(table, effects, priors, {"clean": [], "patch": ["patch"]})
        with self.assertRaises(ValueError):
            worst_case_value(table, effects, priors, {"clean": ["absent"], "patch": ["patch"]})

    def test_invalid_inputs_and_missing_measurements_are_errors(self):
        effects = {"clean": {"none": 0., "adashield": 1.}}
        confusion = {"clean": {"clean": 1.}}
        prior = {"clean": 1.}
        valid = dict(effects=effects, confusion=confusion, priors=prior)
        invalid = [
            dict(valid, effects={}),
            dict(valid, confusion={}),
            dict(valid, priors={}),
            dict(valid, confusion={"clean": {"clean": .7}}),
            dict(valid, priors={"clean": -.5}),
            dict(valid, priors={"clean": float("nan")}),
            dict(valid, effects={"clean": {"none": float("inf")}}),
            dict(valid, effects={"clean": {"invented": 1.}}),
            dict(valid, effects={"clean": {"none": True}}),
            dict(effects={"clean": {"none": 1.}, "patch": {}},
                 confusion={"clean": {"clean": 1.}, "patch": {"clean": 1.}},
                 priors={"clean": .5, "patch": .5}),
        ]
        for args in invalid:
            with self.assertRaises(ValueError):
                build_routing_table(**args)
        with self.assertRaisesRegex(ValueError, "measured latency_costs"):
            build_routing_table(effects, confusion, prior, latency_budget=1.)
        with self.assertRaisesRegex(ValueError, "lacks measured routes"):
            build_routing_table(effects, confusion, prior, latency_budget=1., latency_costs={"none": 1.})
        with self.assertRaises(ValueError):
            expected_policy_value({"clean": "smoothvlm"}, effects, confusion, prior)

    def test_coverage_does_not_imply_effect_monotonicity(self):
        effects = {"clean": {"none": 1., "adashield": 0.}}
        confusion = {"clean": {"clean": 1.}}
        priors = {"clean": 1.}
        costs = dict.fromkeys(ROUTE_ORDER, 3.)
        costs.update(none=2., adashield=1.)
        table = build_routing_table(effects, confusion, priors, latency_budget=2., latency_costs=costs)
        self.assertEqual(table, {"clean": "none"})
        self.assertEqual(expected_policy_value(table, effects, confusion, priors), 1.)
        executed = {pred: select_covering_route(name, 2., costs) for pred, name in table.items()}
        self.assertEqual(executed, {"clean": "adashield"})
        self.assertEqual(expected_policy_value(executed, effects, confusion, priors), 0.)


if __name__ == "__main__":
    unittest.main()
