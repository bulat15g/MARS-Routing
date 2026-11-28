"""Check paired-row policy values, optimality, adversarial bounds, and regret on finite inputs."""

import itertools
import random
import unittest

from mars_routing import policy_tables as policies
from mars_routing.route_selection import RoutingInfeasibleError


class RowPolicyContractTest(unittest.TestCase):
    routes = ("none", "adashield")
    labels = ("clean", "patch")

    def test_conditional_rows_correct_the_marginal_counterexample(self):
        rows = [{"none": 1., "adashield": 0.}, {"none": 0., "adashield": 1.}]
        predictions = ["clean", "patch"]
        effects = {"patch": {"none": .5, "adashield": .5}}
        confusion = {"patch": {"clean": .5, "patch": .5}}
        priors = {"patch": 1.}
        marginal = policies.build_routing_table(effects, confusion, priors)
        exact = policies.build_routing_table_rows(rows, predictions)
        self.assertEqual(marginal, {"clean": "none", "patch": "none"})
        self.assertEqual(exact, {"clean": "none", "patch": "adashield"})
        self.assertEqual(policies.row_policy_value(exact, rows, predictions), 1.)
        self.assertEqual(policies.expected_policy_value(exact, effects, confusion, priors), .5)
        k = policies.estimate_regret_matrix(exact, rows, ["patch", "patch"])
        c = policies.estimate_confusion(["patch", "patch"], predictions)
        self.assertEqual(policies.regret_score(c, k), 0.)
        # Oracle + model score is .5, whereas the paired-row value is 1.
        self.assertEqual(policies.oracle_value(effects, priors), .5)

    def test_exhaustive_row_optimality_for_768_finite_problems(self):
        # 16 binary 2x2 outcome matrices, 4 signal vectors, 4 binary cost
        # profiles, 3 budgets (None/0/1). Enumerate every feasible table.
        problems = 0
        for bits in itertools.product((0., 1.), repeat=4):
            rows = [dict(zip(self.routes, bits[:2])), dict(zip(self.routes, bits[2:]))]
            for predictions in itertools.product(self.labels, repeat=2):
                for profile in itertools.product((0., 1.), repeat=2):
                    costs = dict(zip(self.routes, profile))
                    for budget in [None, 0., 1.]:
                        problems += 1
                        feasible = [route for route in self.routes
                                    if budget is None or costs[route] <= budget]
                        kwargs = dict(prediction_types=list(self.labels),
                                      latency_budget=budget, latency_costs=costs)
                        if not feasible:
                            with self.assertRaises(RoutingInfeasibleError):
                                policies.build_routing_table_rows(rows, predictions, **kwargs)
                            continue
                        actual = policies.build_routing_table_rows(rows, predictions, **kwargs)
                        all_tables = [dict(zip(self.labels, routes))
                                      for routes in itertools.product(feasible, repeat=2)]
                        direct = [sum(row[table[pred]] for row, pred in zip(rows, predictions)) / 2
                                  for table in all_tables]
                        value = policies.row_policy_value(actual, rows, predictions)
                        self.assertEqual(value, max(direct))
                        self.assertGreaterEqual(value, max(sum(row[route] for row in rows) / 2
                                                           for route in feasible))
        self.assertEqual(problems, 768)

    def test_exhaustive_row_adversary_and_image_bounds(self):
        # 16 matrices x 4 tables x 9 row-reachability patterns = 576 cases.
        # Direct adversarial enumeration chooses a prediction for each row.
        choices = [("clean",), ("patch",), ("clean", "patch")]
        cases = 0
        for bits in itertools.product((0., 1.), repeat=4):
            rows = [dict(zip(self.routes, bits[:2])), dict(zip(self.routes, bits[2:]))]
            for route_pair in itertools.product(self.routes, repeat=2):
                table = dict(zip(self.labels, route_pair))
                image = set(table.values())
                floor = sum(min(row[route] for route in image) for row in rows) / 2
                self.assertEqual(policies.row_image_value(rows, image), floor)
                for reachable in itertools.product(choices, repeat=2):
                    cases += 1
                    direct = min(sum(rows[i][table[pred]] for i, pred in enumerate(attacker)) / 2
                                 for attacker in itertools.product(*reachable))
                    actual = policies.row_worst_case_value(table, rows, reachable)
                    self.assertEqual(actual, direct)
                    nominal = [reachable[0][0], reachable[1][0]]
                    self.assertLessEqual(floor, actual)
                    self.assertLessEqual(actual, policies.row_policy_value(table, rows, nominal))
                    if reachable == (choices[2], choices[2]):
                        self.assertEqual(actual, floor)
            # Full reachability: max_R V_wc^row equals the best constant.
            adversarial = [policies.row_worst_case_value(dict(zip(self.labels, pair)), rows,
                                                        [self.labels, self.labels])
                           for pair in itertools.product(self.routes, repeat=2)]
            constant = max(sum(row[route] for row in rows) / 2 for route in self.routes)
            self.assertEqual(max(adversarial), constant)
        self.assertEqual(cases, 576)

    def test_image_function_is_antitone_with_added_routes(self):
        rows = [{"none": 1., "adashield": 0., "rapguard": .5},
                {"none": 0., "adashield": 1., "rapguard": .5}]
        subsets = [set(combo) for size in [1, 2, 3]
                   for combo in itertools.combinations(rows[0], size)]
        for smaller, larger in itertools.product(subsets, repeat=2):
            if smaller <= larger:
                self.assertGreaterEqual(policies.row_image_value(rows, smaller),
                                        policies.row_image_value(rows, larger))
        self.assertEqual(policies.row_image_value(rows, {"none"}), .5)
        self.assertEqual(policies.row_image_value(rows, {"none", "adashield"}), 0.)

    def test_type_model_is_weaker_than_row_adversary(self):
        rows = [{"none": 1., "adashield": 0.}, {"none": 0., "adashield": 1.}]
        table = {"clean": "none", "patch": "adashield"}
        effects = {"patch": {"none": .5, "adashield": .5}}
        prior = {"patch": 1.}
        self.assertEqual(policies.worst_case_value(table, effects, prior,
                                                  {"patch": self.labels}), .5)
        self.assertEqual(policies.row_worst_case_value(table, rows,
                                                      [self.labels, self.labels]), 0.)

    def test_weighted_counts_regret_and_zero_mass_completion(self):
        rows = [{"none": 1., "adashield": 0.}, {"none": 0., "adashield": 1.},
                {"none": 0., "adashield": .5}]
        true = ["clean", "clean", "patch"]
        pred = ["clean", "patch", "patch"]
        weights = [1, 2, 1]
        table = {"clean": "none", "patch": "adashield", "unknown": "none"}
        c = policies.estimate_confusion(true, pred, weights=weights,
                                       prediction_types=list(table))
        self.assertEqual(c["clean"], {"clean": 1/3, "patch": 2/3, "unknown": 0.})
        self.assertEqual(c["patch"], {"clean": 0., "patch": 1., "unknown": 0.})
        k = policies.estimate_regret_matrix(table, rows, true, weights=weights)
        self.assertEqual(k["clean"], {"clean": .25, "patch": 0., "unknown": .25})
        self.assertEqual(k["patch"], {"clean": .125, "patch": 0., "unknown": .125})
        self.assertAlmostEqual(policies.regret_score(c, k), -1/12)
        self.assertEqual(policies.row_policy_value(table, rows, pred, weights=weights), .875)
        fitted = policies.build_routing_table_rows(rows, pred, weights=weights,
                                                   prediction_types=list(table))
        self.assertEqual(fitted["unknown"], "adashield")
        self.assertEqual(policies.row_policy_value(fitted, rows, pred, weights=weights), .875)

    def test_claim_3_1_on_200_seeded_random_matrices(self):
        # Sampled examples, not an exhaustive proof over real matrices.
        rng = random.Random(314159)
        for _ in range(200):
            true = ["clean", "patch"] * rng.randint(1, 8)
            pred = [rng.choice(self.labels) for _ in true]
            rows = [{route: rng.randint(-10, 10) / 10 for route in self.routes} for _ in true]
            weights = [rng.randint(1, 8) for _ in true]
            total = sum(weights)
            table = {label: rng.choice(self.routes) for label in self.labels}
            c = policies.estimate_confusion(true, pred, weights=weights,
                                           prediction_types=list(self.labels))
            k = policies.estimate_regret_matrix(table, rows, true, weights=weights)
            effects = {}
            priors = {}
            for label in self.labels:
                indices = [i for i, value in enumerate(true) if value == label]
                mass = sum(weights[i] for i in indices)
                priors[label] = mass / total
                effects[label] = {route: sum(weights[i] * rows[i][route] for i in indices) / mass
                                  for route in self.routes}
                for prediction in self.labels:
                    expected = priors[label] * (max(effects[label].values())
                                                - effects[label][table[prediction]])
                    self.assertAlmostEqual(k[label][prediction], expected, places=12)
            oracle = sum(priors[label] * max(effects[label].values()) for label in self.labels)
            model_value = sum(priors[t] * c[t][p] * effects[t][table[p]]
                              for t in self.labels for p in self.labels)
            best_constant = max(sum(priors[t] * effects[t][route] for t in self.labels)
                                for route in self.routes)
            loss = -policies.regret_score(c, k)
            self.assertAlmostEqual(model_value, oracle - loss, places=12)
            self.assertAlmostEqual(model_value - best_constant,
                                   (oracle - best_constant) - loss, places=12)
            if abs(model_value - best_constant) > 1e-10:
                self.assertEqual(model_value > best_constant, loss < oracle - best_constant)

    def test_missing_nonfinite_and_misaligned_rows_are_errors(self):
        valid = [{"none": 0., "adashield": 1.}]
        invalid = [[], [{}], [{"none": float("nan")}], [{"none": True}],
                   [{"none": 0.}, {"adashield": 1.}], [{"unavailable": 0.}]]
        for rows in invalid:
            with self.assertRaises(ValueError):
                policies.build_routing_table_rows(rows, ["clean"] * len(rows))
        for predictions in [[], ["unavailable"], ["clean", "patch"], "clean"]:
            with self.assertRaises(ValueError):
                policies.build_routing_table_rows(valid, predictions)
        for weights in [[0.], [-1.], [float("inf")], [], [1., 2.]]:
            with self.assertRaises(ValueError):
                policies.build_routing_table_rows(valid, ["clean"], weights=weights)
        with self.assertRaises(ValueError):
            policies.build_routing_table_rows(valid, ["clean"], prediction_types=["patch"])
        with self.assertRaises(ValueError):
            policies.row_policy_value({"patch": "none"}, valid, ["clean"])
        for reachable in [[], [[]], [["patch"]]]:
            with self.assertRaises(ValueError):
                policies.row_worst_case_value({"clean": "none"}, valid, reachable)
        with self.assertRaises(ValueError):
            policies.row_image_value(valid, [])
        with self.assertRaises(ValueError):
            policies.estimate_confusion(["clean", "patch"], ["clean", "patch"], weights=[1., 0.])
        with self.assertRaises(ValueError):
            policies.estimate_regret_matrix({"clean": "none"}, valid * 2,
                                            ["clean", "patch"], weights=[1., 0.])
        invalid_regret = [
            dict(confusion={"clean": {"clean": .5}}, regret={"clean": {"clean": 0.}}),
            dict(confusion={"clean": {"clean": 1.}}, regret={"clean": {"clean": -1.}}),
            dict(confusion={"clean": {"clean": 1.}}, regret={"clean": {"patch": 0.}}),
        ]
        for args in invalid_regret:
            with self.assertRaises(ValueError):
                policies.regret_score(**args)

    def test_probability_mass_tolerance_is_not_one_part_in_a_thousand(self):
        # Review mutation M28: loose relative tolerance accepts these rows.
        for delta in [-.0005, .0005]:
            with self.assertRaises(ValueError):
                policies.expected_policy_value(
                    {"clean": "none"}, {"clean": {"none": 1.}},
                    {"clean": {"clean": 1. + delta}}, {"clean": 1.},
                )


if __name__ == "__main__":
    unittest.main()
