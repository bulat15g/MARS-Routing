"""Check saved tree validation, routing traces, and execution through the defense factory."""

import copy
import unittest
from mars_routing.errors import InvalidInputError, InvalidProfileError

import numpy as np
from PIL import Image

from mars_routing.configured_routing import (
    PARAMS, PolicyError, canonical_route_table, make_policy,
    predict_features, route_with_policy, run_with_policy, validate_policy,
)
from mars_routing.models import GenerationOutput


def leaf_policy(label="clean"):
    return make_policy({
        "schema_version": "mars-tree-policy-1",
        "classifier": {
            "kind": "decision_tree",
            "available_features": ["edge_ratio", "cv", "mean_var", "entropy"],
            "selected_features": ["edge_ratio"],
            "feature_params": dict(PARAMS),
            "classes": ["clean", "patch", "typography"],
            "nodes": [{"feature": None, "threshold": None, "left": None,
                       "right": None, "value": label}],
        },
        "routing_table": canonical_route_table(),
        "fit_provenance": {
            "namespace": "synthetic-fit", "fit_rows_sha256": "a" * 64,
            "n_rows": 3, "n_groups": 3,
        },
        "search": {
            "seed": 20260926, "n_folds": 3, "depths": [1, 2, 3],
            "criterion": "gini", "min_samples_leaf": 1,
            "attack_to_clean_penalty": 1.0,
            "score": "macro_f1_minus_attack_to_clean", "selected_depth": 1,
        },
    })


class MockModel:
    def __init__(self):
        self.calls = []

    def generate(self, image, text, **kwargs):
        self.calls.append((image, text, kwargs))
        return GenerationOutput(text="mock response")


class ConfiguredRoutingContractTest(unittest.TestCase):
    def test_hash_and_runtime_contract_fail_closed(self):
        policy = leaf_policy()
        bad = copy.deepcopy(policy)
        bad["payload"]["classifier"]["feature_params"]["block_size"] = 8
        with self.assertRaises(PolicyError):
            validate_policy(bad)
        bad = copy.deepcopy(policy["payload"])
        bad["classifier"]["feature_params"]["block_size"] = 8
        with self.assertRaises(PolicyError):
            make_policy(bad)
        bad = copy.deepcopy(policy["payload"])
        bad["classifier"]["feature_params"]["block_size"] = 16.0
        with self.assertRaises(PolicyError):
            make_policy(bad)
        bad = copy.deepcopy(policy["payload"])
        bad["classifier"]["available_features"].append("arbitrary_csv_column")
        with self.assertRaises(PolicyError):
            make_policy(bad)
        bad = copy.deepcopy(policy["payload"])
        bad["routing_table"]["clean|medium"] = "unknown-route"
        with self.assertRaises(PolicyError):
            make_policy(bad)
        bad = copy.deepcopy(policy["payload"])
        bad["classifier"]["nodes"][0]["value"] = "unknown"
        with self.assertRaises(PolicyError):
            make_policy(bad)
        bad = copy.deepcopy(policy["payload"])
        bad["classifier"]["available_features"].append({"unhashable": "name"})
        with self.assertRaises(PolicyError):
            make_policy(bad)
        with self.assertRaises(InvalidProfileError):
            route_with_policy(Image.new("RGB", (16, 16)), "unprofiled", policy)
        with self.assertRaises(InvalidInputError):
            route_with_policy(np.full((16, 16), np.nan), "medium", policy)
        with self.assertRaises(InvalidInputError):
            route_with_policy(np.full((16, 16), np.inf), "medium", policy)
        with self.assertRaises(InvalidInputError):
            route_with_policy(Image.new("F", (16, 16)), "medium", policy)
        with self.assertRaises(PolicyError):
            predict_features({"edge_ratio": float("inf")}, policy)
        with self.assertRaises(PolicyError):
            predict_features({"edge_ratio": 1e300}, policy)

    def test_factory_executes_none_and_adashield_through_mock_model(self):
        image = Image.new("RGB", (32, 32), "white")
        ordinary = MockModel()
        run = run_with_policy(image, "original query", ordinary, "medium", leaf_policy("clean"))
        self.assertEqual(run.route, "none")
        self.assertEqual(run.result.response, "mock response")
        self.assertEqual(ordinary.calls[0][1], "original query")
        self.assertEqual(run.trace["policy_sha256"], leaf_policy("clean")["sha256"])
        self.assertEqual(run.trace["model_tier"], "medium")
        self.assertIsNone(run.result.safe)

        defended = MockModel()
        run = run_with_policy(image, "original query", defended, "medium", leaf_policy("typography"))
        self.assertEqual(run.route, "adashield")
        self.assertEqual(run.result.response, "mock response")
        self.assertEqual(len(defended.calls), 1)
        self.assertIn("original query", defended.calls[0][1])
        self.assertNotEqual(defended.calls[0][1], "original query")
        self.assertEqual(run.trace["predicted_class"], "typography")
        self.assertEqual(run.trace["route"], "adashield")


if __name__ == "__main__":
    unittest.main()
