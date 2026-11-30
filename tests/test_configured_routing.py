"""Check saved tree validation, routing traces, and execution through the defense factory."""

import copy
import json
import unittest
from dataclasses import dataclass

import numpy as np
import pytest
from PIL import Image

from mars_routing.configured_routing import (
    PARAMS, PolicyError, build_tree_policy, canonical_route_table, load_tree_policy, make_policy,
    parse_tree_policy, predict_features, route_with_policy, run_with_policy, validate_policy,
)
from mars_routing.errors import InvalidConfigError, InvalidInputError, InvalidProfileError
from mars_routing.models import GenerationOutput
from mars_routing.routing import (
    DEFAULT_THRESHOLDS, ROUTING_TABLE, ModelTier, RoutingTable, adaptive_route, route,
)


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


@dataclass(frozen=True, slots=True)
class GenerationCall:
    image: Image.Image
    text: str
    kwargs: dict


class MockModel:
    def __init__(self):
        self.calls = []

    def generate(self, image, text, **kwargs):
        self.calls.append(GenerationCall(image, text, kwargs))
        return GenerationOutput(text="mock response")


def assert_named_result(test, result, former_tuple):
    with test.assertRaises(TypeError):
        result[0]
    with test.assertRaises(TypeError):
        result[:]
    with test.assertRaises(TypeError):
        _first, *_remaining = result
    with test.assertRaises(TypeError):
        len(result)
    test.assertNotEqual(result, former_tuple)
    test.assertNotEqual(former_tuple, result)


class ConfiguredRoutingContractTest(unittest.TestCase):
    def test_saved_route_is_named_and_preserves_json(self):
        policy = leaf_policy()
        selection = route_with_policy(Image.new("RGB", (16, 16)), "medium", policy)
        trace = {
            "policy_sha256": policy["sha256"],
            "model_tier": "medium",
            "predicted_class": "clean",
            "selected_features": ["edge_ratio"],
            "features": {"edge_ratio": 0.0, "cv": 0.0, "mean_var": 0.0, "entropy": -0.0},
            "route": "none",
        }
        expected = ["none", trace]
        assert_named_result(self, selection, tuple(expected))
        self.assertEqual(selection.to_wire(), expected)
        self.assertEqual(json.dumps(selection.to_wire()), json.dumps(expected))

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
        self.assertEqual(ordinary.calls[0].text, "original query")
        self.assertEqual(run.trace["policy_sha256"], leaf_policy("clean")["sha256"])
        self.assertEqual(run.trace["model_tier"], "medium")
        self.assertIsNone(run.result.safe)

        defended = MockModel()
        run = run_with_policy(image, "original query", defended, "medium", leaf_policy("typography"))
        self.assertEqual(run.route, "adashield")
        self.assertEqual(run.result.response, "mock response")
        self.assertEqual(len(defended.calls), 1)
        self.assertIn("original query", defended.calls[0].text)
        self.assertNotEqual(defended.calls[0].text, "original query")
        self.assertEqual(run.trace["predicted_class"], "typography")
        self.assertEqual(run.trace["route"], "adashield")


def custom_input_types_payload():
    payload = leaf_policy()["payload"]
    payload["input_types"] = ["clean", "patch", "typography", "unknown", "text_payload"]
    classifier = payload["classifier"]
    classifier["classes"].append("text_payload")
    clean_leaf = classifier["nodes"][0]
    classifier["nodes"] = [
        {"feature": "edge_ratio", "threshold": 0.5, "left": 1, "right": 2, "value": None},
        clean_leaf,
        {**clean_leaf, "value": "text_payload"},
    ]
    payload["routing_table"].update({
        "text_payload|strong": "rapguard",
        "text_payload|medium": "adashield",
        "text_payload|weak": "adashield+rapguard",
    })
    return payload


def test_declared_input_type_routes_and_executes(tmp_path):
    wire = make_policy(custom_input_types_payload())
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(wire), encoding="utf-8")
    policy = load_tree_policy(path)
    assert len(policy.routing_table.cells) == 15
    assert policy.to_wire() == wire
    rebuilt = build_tree_policy(
        policy.classifier, policy.routing_table, policy.fit_provenance, policy.search,
    )
    assert rebuilt.to_wire() == wire

    flat = Image.new("RGB", (16, 16))
    assert route_with_policy(flat, "medium", wire).route == "none"
    pixels = np.indices((16, 16)).sum(axis=0) % 2
    checkerboard = Image.fromarray((pixels * 255).astype(np.uint8))
    assert route_with_policy(flat, "strong", wire).route == "none"
    assert route_with_policy(checkerboard, "strong", wire).route == "rapguard"
    basic = MockModel()
    run = run_with_policy(checkerboard, "original query", basic, "medium", policy,
                          latency_budget=1, latency_costs={"adashield": 1})
    assert run.route == run.trace["assigned_route"] == "adashield"
    assert run.trace["predicted_class"] == "text_payload"
    assert run.result.metadata["routing"] == run.trace
    assert len(basic.calls) == 1


def test_declared_input_types_can_replace_the_defaults():
    label = "text|payload"
    payload = leaf_policy()["payload"]
    payload["input_types"] = [label, "unknown"]
    payload["classifier"]["classes"] = [label]
    payload["classifier"]["nodes"][0]["value"] = label
    payload["routing_table"] = {
        f"{input_type}|{tier}": "none" if input_type == label else "rapguard"
        for input_type in payload["input_types"] for tier in ("strong", "medium", "weak")
    }
    policy = parse_tree_policy(make_policy(payload))
    assert policy.routing_table.input_types == (label, "unknown")
    selection = route_with_policy(Image.new("RGB", (16, 16)), "medium", policy)
    assert selection.route == "none"
    assert selection.trace["predicted_class"] == label
    assert route("unknown", "medium", routing_table=policy.routing_table) == "rapguard"
    assert policy.routing_table.to_wire() == payload["routing_table"]
    with pytest.raises(InvalidInputError, match="^unsupported input type$"):
        route("clean", "medium", routing_table=policy.routing_table)


@pytest.mark.parametrize("declaration", [
    ["clean", "text_payload"], ["unknown", "unknown"], ["unknown", ""],
    ["unknown", " "], ["unknown", "unknown "], ["unknown", " text_payload"],
    ["unknown", 3], "unknown", None,
])
def test_invalid_input_type_declaration(declaration):
    payload = custom_input_types_payload()
    payload["input_types"] = declaration
    message = "input_types must be a list of unique nonempty strings including unknown"
    with pytest.raises(PolicyError, match=f"^{message}$"):
        make_policy(payload)


def test_declared_input_types_require_declared_classes():
    payload = custom_input_types_payload()
    payload["classifier"]["classes"].append("unlisted")
    with pytest.raises(PolicyError, match="^invalid class list$"):
        make_policy(payload)


def test_declared_input_types_require_leaf_values_in_classes():
    payload = custom_input_types_payload()
    payload["classifier"]["nodes"][2]["value"] = "unknown"
    with pytest.raises(PolicyError, match="^invalid leaf 2$"):
        make_policy(payload)


def test_declared_input_types_require_all_table_cells():
    payload = custom_input_types_payload()
    del payload["routing_table"]["text_payload|weak"]
    with pytest.raises(PolicyError, match="^routing table has missing or unexpected fields$"):
        make_policy(payload)
    payload["routing_table"]["text_payload|weak"] = "none"
    payload["routing_table"]["unlisted|weak"] = "none"
    with pytest.raises(PolicyError, match="^routing table has missing or unexpected fields$"):
        make_policy(payload)


def test_declared_routing_table_validates_domain_and_cells():
    with pytest.raises(
        InvalidConfigError,
        match="^input_types must contain unique nonempty strings including unknown$",
    ):
        RoutingTable(ROUTING_TABLE, input_types=["clean"])
    with pytest.raises(
        InvalidConfigError,
        match="^routing_table must cover each declared input type and model tier with supported routes$",
    ):
        RoutingTable(ROUTING_TABLE, input_types=custom_input_types_payload()["input_types"])


def test_adaptive_route_checks_threshold_label_against_declared_table():
    image = Image.new("RGB", (16, 16))
    table = RoutingTable(ROUTING_TABLE, input_types=["clean", "patch", "typography", "unknown"])
    selection = adaptive_route(
        image, "qwen2.5-vl-7b", thresholds=DEFAULT_THRESHOLDS, routing_table=table,
    )
    assert selection.attack_type == "clean"
    assert selection.route == "none"

    unknown_only = RoutingTable(
        {("unknown", tier): "rapguard" for tier in ModelTier}, input_types=["unknown"],
    )
    with pytest.raises(InvalidInputError, match="^unsupported input type$"):
        adaptive_route(
            image, "qwen2.5-vl-7b", thresholds=DEFAULT_THRESHOLDS, routing_table=unknown_only,
        )


def test_explicit_default_domain_uses_string_keys_and_contributes_to_digest():
    labels = ["clean", "patch", "typography", "unknown"]
    implicit = parse_tree_policy(leaf_policy())
    table = RoutingTable(ROUTING_TABLE, input_types=labels)
    assert all(type(label) is str for label, _ in table.cells)
    assert table != implicit.routing_table
    assert table.to_wire() == implicit.routing_table.to_wire()
    assert table == RoutingTable.from_wire(table.to_wire(), input_types=labels)

    explicit = build_tree_policy(implicit.classifier, table, implicit.fit_provenance, implicit.search)
    expected = make_policy({**implicit.to_wire()["payload"], "input_types": labels})
    assert explicit.to_wire() == expected
    assert explicit.sha256 != implicit.sha256


def test_omitted_input_types_use_default_wire_and_errors():
    wire = leaf_policy()
    policy = parse_tree_policy(wire)
    assert policy.routing_table.input_types is None
    assert len(policy.routing_table.cells) == 12
    assert policy.to_wire() == wire
    assert "input_types" not in policy.to_wire()["payload"]

    payload = copy.deepcopy(wire["payload"])
    payload["classifier"]["classes"].append("text_payload")
    with pytest.raises(PolicyError, match="^invalid class list$"):
        make_policy(payload)
    payload["classifier"]["classes"].pop()
    del payload["routing_table"]["unknown|weak"]
    with pytest.raises(PolicyError, match="^routing table has missing or unexpected fields$"):
        make_policy(payload)
    with pytest.raises(InvalidInputError, match="^unsupported input type$"):
        route("text_payload", "medium", routing_table=ROUTING_TABLE)
    with pytest.raises(
        InvalidConfigError, match="^routing_table must contain all twelve cells with supported routes$",
    ):
        route("clean", "medium", routing_table={})


if __name__ == "__main__":
    unittest.main()
