"""Check regret-based tree scoring, fit coverage, and invalid table rejection."""

import copy
import unittest
from unittest.mock import patch

import numpy as np

from mars_routing.calibration import component_groups, fit_policy, rows_digest
from mars_routing.configured_routing import PolicyError, canonical_route_table
from tests.test_calibration_contract import synthetic_export


class RegretCalibrationContract(unittest.TestCase):
    def test_invalid_table_fails_before_search(self):
        export = synthetic_export()
        rows, manifest, config = export.rows, export.manifest, export.config
        with patch("mars_routing.calibration._folds", side_effect=AssertionError("search started")):
            for table in ({}, {**canonical_route_table(), "clean|medium": "invalid"}):
                with self.assertRaises(PolicyError):
                    fit_policy(rows, manifest, config, routing_table=table)

    def test_alternative_score_uses_held_out_confusion_and_regret(self):
        try:
            from sklearn.tree import DecisionTreeClassifier
        except ImportError:
            self.skipTest("optional offline scikit-learn is absent")
        export = synthetic_export()
        rows, manifest, config = export.rows, export.manifest, export.config
        table = canonical_route_table()
        for tier in ("strong", "medium", "weak"):
            table.update({f"clean|{tier}": "none", f"patch|{tier}": "adashield",
                          f"typography|{tier}": "rapguard"})
        outcomes = {row["sample_id"]: {"none": 1., "adashield": 0., "rapguard": 0.}
                    for row in rows}
        default = fit_policy(rows, manifest, config, routing_table=table)
        fitted = fit_policy(
            rows, manifest, config, routing_table=table,
            score="negative_expected_regret", outcomes=outcomes, model_tier="medium",
        )
        policy = fitted.policy
        log = fitted.candidate_log
        self.assertEqual(default.policy["payload"]["search"]["score"], "macro_f1_minus_attack_to_clean")
        self.assertEqual(policy["payload"]["search"]["score"], "negative_expected_regret")
        self.assertEqual(log["outcomes_sha256"], rows_digest(outcomes))
        self.assertEqual(log["score_model"], "true_type_marginals")
        self.assertNotEqual(log["selected"]["features"], default.candidate_log["selected"]["features"])
        groups = component_groups(rows)
        labels = np.array([row["label"] for row in rows])
        # Here all true-type marginal utilities are identical: the negative
        # <C,K> is exactly minus the fraction assigned a non-none route.
        for candidate in log["candidates"]:
            selected = candidate["features"]
            matrix = np.array([[row["features"][name] for name in selected] for row in rows], dtype=np.float32)
            fold_expected = []
            for fold, actual in zip(log["fold_group_sets"], candidate["folds"]):
                train = [i for i, group in enumerate(groups) if group in fold["train"]]
                held_out = [i for i, group in enumerate(groups) if group in fold["held_out"]]
                tree = DecisionTreeClassifier(criterion="gini", max_depth=candidate["depth"],
                                              min_samples_leaf=1, random_state=config["seed"])
                tree.fit(matrix[train], labels[train])
                expected = -float(np.mean(tree.predict(matrix[held_out]) != "clean"))
                self.assertAlmostEqual(actual["score"], expected, places=14)
                self.assertEqual(actual["score"], actual["negative_expected_regret"])
                fold_expected.append(expected)
            self.assertAlmostEqual(candidate["score"], sum(fold_expected) / 3, places=14)
        repeated = fit_policy(rows, manifest, config, routing_table=table,
                              score="negative_expected_regret", outcomes=outcomes)
        self.assertEqual(repeated.policy["sha256"], policy["sha256"])
        self.assertEqual(repeated.candidate_log["outcomes_sha256"], log["outcomes_sha256"])

    def test_outcomes_have_exact_fit_coverage_and_available_routes(self):
        export = synthetic_export()
        rows, manifest, config = export.rows, export.manifest, export.config
        outcomes = {row["sample_id"]: {"none": 1., "adashield": 0., "smoothvlm": 0.,
                                     "adashield+rapguard": 0.} for row in rows}
        missing = copy.deepcopy(outcomes)
        missing.pop(rows[0]["sample_id"])
        extra = {**outcomes, "test-row": outcomes[rows[0]["sample_id"]]}
        unavailable = {key: {"none": 1.} for key in outcomes}
        nonfinite = copy.deepcopy(outcomes)
        nonfinite[rows[0]["sample_id"]]["none"] = float("nan")
        for changed in [None, missing, extra, unavailable, nonfinite]:
            with self.assertRaises(PolicyError):
                fit_policy(rows, manifest, config, score="negative_expected_regret", outcomes=changed)
        with self.assertRaises(PolicyError):
            fit_policy(rows, manifest, config, score="unsupported")
        with self.assertRaises(PolicyError):
            fit_policy(rows, manifest, config, outcomes=outcomes)


if __name__ == "__main__":
    unittest.main()
