"""Check routing input and budget boundaries, feature calculations, and saved-tree validation."""

import copy
import math

import numpy as np
import pytest
from PIL import Image

from mars_routing import configured_routing as saved
from mars_routing import policy_tables as tables
from mars_routing import route_selection as selection
from mars_routing import routing
from mars_routing import routing as _routing_example
from mars_routing.errors import InvalidBudgetError, InvalidConfigError
from tests.test_configured_routing import leaf_policy


ROUTES = (
    "none", "rapguard", "adashield", "smoothvlm", "adashield+rapguard",
    "smoothvlm+rapguard", "smoothvlm+adashield", "smoothvlm+adashield+rapguard",
)


@pytest.mark.parametrize("required", ROUTES)
def test_covering_without_measurements_preserves_assignment(required):
    assert selection.select_covering_route(required) == required
    assert selection.select_assigned_route(required) == required


@pytest.mark.parametrize("bad", [True, -1, math.nan, math.inf, "1"])
def test_budget_errors_are_observable_before_selection(bad):
    with pytest.raises(InvalidBudgetError):
        selection.select_assigned_route("adashield", bad, {"adashield": 1.0})
    with pytest.raises(InvalidBudgetError):
        selection.select_covering_route("adashield", bad, dict.fromkeys(ROUTES, 1.0))


def test_assigned_never_substitutes_a_cheaper_cover_and_zero_cost_is_valid():
    costs = dict.fromkeys(ROUTES, 10.0)
    costs["smoothvlm+adashield"] = 0.0
    assert selection.select_covering_route("adashield", 0.0, costs) == "smoothvlm+adashield"
    with pytest.raises(selection.RoutingInfeasibleError):
        selection.select_assigned_route("adashield", 0.0, costs)
    assert selection.select_assigned_route("none", 0.0, {"none": 0.0}) == "none"
    with pytest.raises(InvalidBudgetError):
        selection.select_covering_route("adashield", latency_costs={"adashield": 1.0})
    with pytest.raises(InvalidConfigError):
        selection.select_covering_route("unsupported")


def test_probability_bounds_apply_even_inside_sum_tolerance():
    # The public expectation API must reject a probability >1, even if the
    # floating-point sum is within tolerance of 1. No private helper oracle.
    for probability in [1 + 5e-13, -5e-13]:
        priors = {"clean": probability} if probability > 1 else {"clean": probability, "patch": 1.0}
        effects = {label: {"none": 0.5} for label in priors}
        confusion = {label: {"clean": 1.0} for label in priors}
        with pytest.raises(ValueError):
            tables.expected_policy_value({"clean": "none"}, effects, confusion, priors)


def test_unreachable_table_cells_still_require_available_routes():
    with pytest.raises(ValueError):
        tables.row_worst_case_value(
            {"clean": "none", "patch": "unsupported"}, [{"none": 0.0}], [{"clean"}])
    assert tables.row_worst_case_value(
        {"clean": "none", "patch": "rapguard"},
        [{"none": 0.25, "rapguard": 0.75}], [{"clean"}]) == 0.25


def test_ndarray_grayscale_uses_rgb_weights_and_ignores_alpha():
    rgb = np.array([[[100, 0, 0], [0, 100, 0]],
                    [[0, 0, 100], [100, 100, 100]]], dtype=np.uint8)
    expected = np.array([[29, 58], [11, 99]], dtype=np.uint8)
    np.testing.assert_array_equal(routing.normalize_image(rgb), expected)
    for alpha in [0, 255]:
        rgba = np.concatenate([rgb, np.full((2, 2, 1), alpha, dtype=np.uint8)], axis=2)
        np.testing.assert_array_equal(routing.normalize_image(rgba), expected)


@pytest.mark.parametrize("shape", [(2, 4), (4, 2), (2, 2)])
def test_minimal_edge_grids_have_both_directions(shape):
    checker = ((np.indices(shape).sum(axis=0) % 2) * 255).astype(np.uint8)
    assert routing.compute_edge_ratio(checker) == 1.0
    assert routing.compute_edge_ratio(np.zeros(shape, dtype=np.uint8)) == 0.0


def test_entropy_includes_zero_and_adjacent_uint8_levels():
    assert routing.compute_entropy(np.array([[0, 1], [0, 1]], dtype=np.uint8)) == 1.0
    assert routing.compute_entropy(np.array([[0, 255], [0, 255]], dtype=np.uint8)) == 1.0
    assert routing.compute_entropy(np.zeros((2, 2), dtype=np.uint8)) == 0.0
    assert routing.compute_entropy(np.tile(np.arange(256, dtype=np.uint8), (2, 1))) == 8.0


def test_single_pixel_blocks_are_valid_and_have_zero_variance():
    variance = routing.compute_block_variance_cv(
        np.array([[0, 1], [2, 3]], dtype=np.uint8), block_size=1)
    assert variance.cv == 0.0
    assert variance.mean_var == 0.0


def test_design_typography_threshold_on_balanced_96_level_image():
    # Exactly 96 equiprobable levels: H=log2(96), strictly between 6 and 7.
    image = np.random.RandomState(7).permutation(
        np.tile(np.arange(96) * 2, 32)).reshape(32, 96).astype(np.uint8)
    classification = routing.classify_attack_type(image, thresholds=_routing_example.DEFAULT_THRESHOLDS)
    features = classification.features
    assert features["entropy"] == pytest.approx(math.log2(96))
    assert features["edge_ratio"] > 0.08
    assert classification.attack_type == routing.AttackType.TYPOGRAPHY
    assert routing.classify_attack_type(image, {"entropy_threshold": 7.0}).attack_type != classification.attack_type


def test_low_edges_do_not_override_high_cv_or_missing_blocks():
    image = np.zeros((32, 32), dtype=np.uint8)
    image[:16, :16] = (np.indices((16, 16)).sum(axis=0) % 2) * 20
    classification = routing.classify_attack_type(image, thresholds=_routing_example.DEFAULT_THRESHOLDS)
    features = classification.features
    assert features["edge_ratio"] == 0.0
    assert features["mean_var"] == 25.0
    assert features["cv"] == pytest.approx(math.sqrt(3) * 25 / (25 + 1e-6))
    assert classification.attack_type == routing.AttackType.UNKNOWN
    assert routing.classify_attack_type(image, {"clean_cv_max": 1.8}).attack_type == routing.AttackType.CLEAN
    small = routing.classify_attack_type(np.zeros((15, 32), dtype=np.uint8),
                                         thresholds=_routing_example.DEFAULT_THRESHOLDS)
    assert small.attack_type == routing.AttackType.UNKNOWN


def test_saved_policy_uses_fixed_feature_contract_and_one_row_provenance():
    payload = copy.deepcopy(leaf_policy()["payload"])
    # Literal specification values; deriving this fixture from PARAMS would
    # silently follow a change in the normative extraction parameters.
    payload["classifier"]["feature_params"] = {"gradient_threshold": 30, "block_size": 16}
    payload["fit_provenance"].update(n_rows=1, n_groups=1)
    policy = saved.make_policy(payload)
    assert saved.predict_features({"edge_ratio": 0.0}, policy) == "clean"
    for params in [{"gradient_threshold": 31, "block_size": 16},
                   {"gradient_threshold": 30, "block_size": 17}]:
        bad = copy.deepcopy(payload)
        bad["classifier"]["feature_params"] = params
        with pytest.raises(saved.PolicyError):
            saved.make_policy(bad)


def test_canonical_policy_json_is_order_independent_and_strict():
    assert saved.canonical_bytes({"b": 1, "a": {"d": 2, "c": "я"}}) == saved.canonical_bytes(
        {"a": {"c": "я", "d": 2}, "b": 1})
    for bad in [math.nan, math.inf, object()]:
        with pytest.raises(saved.PolicyError):
            saved.canonical_bytes({"a": bad})
    policy = leaf_policy()
    policy["unexpected"] = 1
    with pytest.raises(saved.PolicyError):
        saved.validate_policy(policy)


def test_invalid_policy_has_contract_error_and_plain_trace_has_no_budget():
    image = Image.new("RGB", (16, 16))
    with pytest.raises(saved.PolicyError):
        saved.route_with_policy(image, "medium", {})
    policy = leaf_policy()
    selection = saved.route_with_policy(image, "medium", policy)
    assert selection.route == "none"
    assert set(selection.trace) == {"policy_sha256", "model_tier", "predicted_class",
                                    "selected_features", "features", "route"}
    budget_trace = saved.route_with_policy(
        image, "medium", policy, latency_budget=0.0, latency_costs={"none": 0.0}).trace
    assert budget_trace["assigned_route"] == "none"
    assert budget_trace["execution_mode"] == "assigned"
    assert budget_trace["latency_budget"] == 0.0
    assert budget_trace["latency_profile_sha256"] == saved.content_hash({"none": 0.0})


@pytest.mark.parametrize("field,value", [
    ("seed", True), ("seed", 0), ("n_folds", 2), ("depths", [1, 2]),
    ("depths", [1, 2, True]), ("criterion", "entropy"),
    ("min_samples_leaf", True), ("min_samples_leaf", 2),
    ("attack_to_clean_penalty", 1), ("attack_to_clean_penalty", 2.0),
    ("score", "unknown"), ("selected_depth", True), ("selected_depth", 0),
])
def test_saved_search_schema_rejects_nonconforming_fields(field, value):
    payload = copy.deepcopy(leaf_policy()["payload"])
    payload["search"][field] = value
    with pytest.raises(saved.PolicyError):
        saved.make_policy(payload)


@pytest.mark.parametrize("field,value", [
    ("namespace", ""), ("fit_rows_sha256", "a" * 63),
    ("fit_rows_sha256", "G" * 64), ("n_rows", 0), ("n_rows", True),
    ("n_groups", 0), ("n_groups", True), ("n_groups", 4),
])
def test_saved_provenance_requires_real_positive_counts_and_digest(field, value):
    payload = copy.deepcopy(leaf_policy()["payload"])
    payload["fit_provenance"][field] = value
    with pytest.raises(saved.PolicyError):
        saved.make_policy(payload)


def split_payload():
    payload = copy.deepcopy(leaf_policy()["payload"])
    payload["classifier"]["nodes"] = [
        {"feature": "edge_ratio", "threshold": 0.5, "left": 1, "right": 2, "value": None},
        {"feature": None, "threshold": None, "left": None, "right": None, "value": "clean"},
        {"feature": None, "threshold": None, "left": None, "right": None, "value": "patch"},
    ]
    return payload


def test_saved_tree_equality_and_both_children_are_interpreted():
    policy = saved.make_policy(split_payload())
    for value, expected in {0.0: "clean", 0.5: "clean", 0.500001: "patch"}.items():
        assert saved.predict_features({"edge_ratio": value}, policy) == expected


@pytest.mark.parametrize("field,value", [
    ("left", True), ("left", 0), ("left", -1), ("left", 3),
    ("right", 1), ("threshold", True), ("threshold", math.nan),
    ("feature", "entropy"),
])
def test_saved_tree_rejects_invalid_edges_and_split_fields(field, value):
    payload = split_payload()
    payload["classifier"]["nodes"][0][field] = value
    with pytest.raises(saved.PolicyError):
        saved.make_policy(payload)


def test_saved_tree_rejects_unreachable_or_shared_nodes():
    payload = split_payload()
    payload["classifier"]["nodes"].append(copy.deepcopy(payload["classifier"]["nodes"][1]))
    with pytest.raises(saved.PolicyError):
        saved.make_policy(payload)
    payload = split_payload()
    payload["classifier"]["nodes"][1] = {
        "feature": "edge_ratio", "threshold": 0.25, "left": 2, "right": 3, "value": None}
    payload["classifier"]["nodes"].append(
        {"feature": None, "threshold": None, "left": None, "right": None, "value": "clean"})
    with pytest.raises(saved.PolicyError):
        saved.make_policy(payload)
