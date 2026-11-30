"""Validate and interpret saved tree policies.
See docs/policies.md#saved-trees.
"""

from __future__ import annotations

import math
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from PIL import Image

from mars_routing import routing
from mars_routing._routing_records import (
    AttackType, FeatureParams, FitScore, ModelTier,
    RoutingCell, RoutingTable, RoutingThresholds, SavedRoute, valid_input_types,
)
from mars_routing.defenses import build_defense_pipeline
from mars_routing.errors import InvalidConfigError, InvalidProfileError, PipelinePhaseError
from mars_routing.helpers.hashing import sha256_hex
from mars_routing.helpers.json_io import encode_json, read_json
from mars_routing.helpers.validation import (
    finite_int_or_float, has_exact_keys, has_unique_nonempty_strings,
)
from mars_routing.route_selection import ExecutionMode, ROUTE_TO_DEFENSE_ID

FEATURES = ("edge_ratio", "cv", "mean_var", "entropy")
CLASSES = tuple(attack.value for attack in AttackType)
TIERS = tuple(tier.value for tier in ModelTier)
PARAMS = {"gradient_threshold": 30, "block_size": 16}
SCHEMA = "mars-tree-policy-1"


class PolicyError(InvalidConfigError):
    """Report an invalid tree policy, feature value, or fit input.
    See docs/policies.md#saved-trees.
    """


@dataclass(frozen=True, slots=True)
class TreeLeaf:
    value: str

    def to_wire(self) -> dict[str, Any]:
        return {"feature": None, "threshold": None, "left": None, "right": None, "value": self.value}


@dataclass(frozen=True, slots=True)
class TreeSplit:
    feature: str
    threshold: int | float
    left: int
    right: int

    def to_wire(self) -> dict[str, Any]:
        return {"feature": self.feature, "threshold": self.threshold,
                "left": self.left, "right": self.right, "value": None}


@dataclass(frozen=True, slots=True)
class TreeClassifier:
    available_features: tuple[str, ...]
    selected_features: tuple[str, ...]
    feature_params: FeatureParams
    classes: tuple[str, ...]
    nodes: tuple[TreeLeaf | TreeSplit, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "available_features", tuple(self.available_features))
        object.__setattr__(self, "selected_features", tuple(self.selected_features))
        object.__setattr__(self, "classes", tuple(self.classes))
        object.__setattr__(self, "nodes", tuple(self.nodes))

    def to_wire(self) -> dict[str, Any]:
        return {
            "kind": "decision_tree",
            "available_features": list(self.available_features),
            "selected_features": list(self.selected_features),
            "feature_params": self.feature_params.to_wire(),
            "classes": list(self.classes),
            "nodes": [node.to_wire() for node in self.nodes],
        }


@dataclass(frozen=True, slots=True)
class FitProvenance:
    namespace: str
    fit_rows_sha256: str
    n_rows: int
    n_groups: int


@dataclass(frozen=True, slots=True)
class TreeSearch:
    seed: int
    n_folds: int
    depths: tuple[int, ...]
    criterion: str
    min_samples_leaf: int
    attack_to_clean_penalty: float
    score: str
    selected_depth: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "depths", tuple(self.depths))

    def to_wire(self) -> dict[str, Any]:
        return {**asdict(self), "depths": list(self.depths)}


@dataclass(frozen=True, slots=True)
class TreePolicy:
    """Hold a validated classifier, routing table, and fit metadata.
    See docs/policies.md#saved-trees.
    """

    classifier: TreeClassifier
    routing_table: RoutingTable
    fit_provenance: FitProvenance
    search: TreeSearch
    sha256: str

    def __post_init__(self) -> None:
        validate_policy(self.to_wire())

    def to_wire(self) -> dict[str, Any]:
        return {"payload": _tree_payload(self.classifier, self.routing_table,
                                         self.fit_provenance, self.search), "sha256": self.sha256}


def _tree_payload(classifier: TreeClassifier, table: RoutingTable,
                  provenance: FitProvenance, search: TreeSearch) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema_version": SCHEMA,
        "classifier": classifier.to_wire(),
        "routing_table": table.to_wire(),
        "fit_provenance": asdict(provenance),
        "search": search.to_wire(),
    }
    if table.input_types is not None:
        payload["input_types"] = list(table.input_types)
    return payload


def canonical_bytes(value: Any) -> bytes:
    """Encode the canonical JSON bytes used for tree and fit digests.
    See docs/policies.md#saved-trees.
    """

    try:
        return encode_json(
            value, sort_keys=True, compact=True, ensure_ascii=False, allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise PolicyError("policy contains non-canonical JSON") from exc


def content_hash(payload: Mapping[str, Any]) -> str:
    """Hash the canonical JSON encoding of a policy payload.
    See docs/policies.md#saved-trees.
    """
    return sha256_hex(canonical_bytes(payload))


def canonical_route_table() -> dict[str, str]:
    """Encode the design routing table with `attack|tier` keys.
    See docs/policies.md#saved-trees.
    """
    return {
        f"{attack.value}|{tier.value}": name
        for (attack, tier), name in routing.ROUTING_TABLE.items()
    }


def _exact_keys(value: Any, keys: set[str], context: str) -> None:
    if not has_exact_keys(value, keys):
        raise PolicyError(f"{context} has missing or unexpected fields")


def _finite_number(value: Any, context: str) -> float:
    return finite_int_or_float(value, context, PolicyError)


def valid_feature_params(value: Any) -> bool:
    return (isinstance(value, dict)
            and set(value) == set(PARAMS)
            and all(type(value[name]) is int and value[name] == expected
                    for name, expected in PARAMS.items()))


def validate_policy(policy: Any) -> dict[str, Any]:
    """Validate the hash and full wire contract of a saved tree.
    See docs/policies.md#saved-trees.
    """
    _exact_keys(policy, {"payload", "sha256"}, "policy")
    payload = policy["payload"]
    payload_keys = {"schema_version", "classifier", "routing_table", "fit_provenance", "search"}
    has_input_types = isinstance(payload, dict) and "input_types" in payload
    if has_input_types:
        payload_keys.add("input_types")
    _exact_keys(payload, payload_keys, "payload")
    if payload["schema_version"] != SCHEMA:
        raise PolicyError("unsupported policy schema")
    if not isinstance(policy["sha256"], str) or policy["sha256"] != content_hash(payload):
        raise PolicyError("policy content hash mismatch")
    input_types = payload.get("input_types", CLASSES)
    if has_input_types and (not isinstance(input_types, list) or not valid_input_types(input_types)):
        raise PolicyError("input_types must be a list of unique nonempty strings including unknown")

    classifier = payload["classifier"]
    _exact_keys(
        classifier,
        {"kind", "available_features", "selected_features", "feature_params",
         "classes", "nodes"},
        "classifier",
    )
    if classifier["kind"] != "decision_tree":
        raise PolicyError("unsupported classifier kind")
    available = classifier["available_features"]
    selected = classifier["selected_features"]
    if (not isinstance(available, list) or not available
            or any(not isinstance(x, str) or x not in FEATURES for x in available)
            or len(available) != len(set(available))):
        raise PolicyError("unsupported available feature")
    if (not isinstance(selected, list) or not selected
            or any(not isinstance(x, str) or x not in available for x in selected)
            or len(selected) != len(set(selected))):
        raise PolicyError("unsupported selected feature")
    if not valid_feature_params(classifier["feature_params"]):
        raise PolicyError("incompatible feature extraction parameters")
    classes = classifier["classes"]
    if has_input_types:
        if (not isinstance(classes, list) or not has_unique_nonempty_strings(classes)
                or not set(classes).issubset(input_types)):
            raise PolicyError("invalid class list")
    elif (not isinstance(classes, list)
            or classes not in [["clean", "patch", "typography"],
                              ["clean", "patch", "typography", "unknown"]]):
        raise PolicyError("invalid class list")

    nodes = classifier["nodes"]
    if not isinstance(nodes, list) or not nodes or len(nodes) > 15:
        raise PolicyError("invalid tree node count")
    for i, node in enumerate(nodes):
        _exact_keys(node, {"feature", "threshold", "left", "right", "value"}, f"node {i}")
        if node["value"] is not None:
            if (node["value"] not in classes or
                    any(node[key] is not None for key in ["feature", "threshold", "left", "right"])):
                raise PolicyError(f"invalid leaf {i}")
        else:
            if node["feature"] not in selected:
                raise PolicyError(f"unsupported node feature {i}")
            _finite_number(node["threshold"], f"node {i} threshold")
            for key in ["left", "right"]:
                child = node[key]
                if isinstance(child, bool) or not isinstance(child, int) or child <= i or child >= len(nodes):
                    raise PolicyError(f"invalid node edge {i}")
            if node["left"] == node["right"]:
                raise PolicyError(f"duplicate node edge {i}")
    visited: set[int] = set()

    def walk(index: int, depth: int) -> None:
        if index in visited or depth > 3:
            raise PolicyError("tree has repeated nodes or exceeds depth 3")
        visited.add(index)
        node = nodes[index]
        if node["value"] is None:
            walk(node["left"], depth + 1)
            walk(node["right"], depth + 1)

    walk(0, 0)
    if len(visited) != len(nodes):
        raise PolicyError("tree has unreachable nodes")

    table = payload["routing_table"]
    expected_cells = {"|".join((label, tier)) for label in input_types for tier in TIERS}
    _exact_keys(table, expected_cells, "routing table")
    if any(not isinstance(name, str) or name not in ROUTE_TO_DEFENSE_ID
           for name in table.values()):
        raise PolicyError("routing table contains an unsupported factory route")
    provenance = payload["fit_provenance"]
    _exact_keys(provenance, {"namespace", "fit_rows_sha256", "n_rows", "n_groups"}, "fit_provenance")
    if (not isinstance(provenance["namespace"], str)
            or not provenance["namespace"]
            or not isinstance(provenance["fit_rows_sha256"], str)
            or len(provenance["fit_rows_sha256"]) != 64
            or any(char not in "0123456789abcdef" for char in provenance["fit_rows_sha256"])
            or isinstance(provenance["n_rows"], bool)
            or not isinstance(provenance["n_rows"], int)
            or provenance["n_rows"] < 1
            or isinstance(provenance["n_groups"], bool)
            or not isinstance(provenance["n_groups"], int)
            or not 1 <= provenance["n_groups"] <= provenance["n_rows"]):
        raise PolicyError("invalid fit provenance")
    search = payload["search"]
    _exact_keys(search, {"seed", "n_folds", "depths", "criterion",
                         "min_samples_leaf", "attack_to_clean_penalty",
                         "score", "selected_depth"}, "search")
    if (type(search["seed"]) is not int or search["seed"] != 20260926
            or type(search["n_folds"]) is not int or search["n_folds"] != 3
            or not isinstance(search["depths"], list)
            or any(type(x) is not int for x in search["depths"])
            or search["depths"] != [1, 2, 3]
            or search["criterion"] != "gini"
            or type(search["min_samples_leaf"]) is not int
            or search["min_samples_leaf"] != 1
            or type(search["attack_to_clean_penalty"]) is not float
            or search["attack_to_clean_penalty"] != 1.0
            or not any(score.value == search["score"] for score in FitScore)
            or type(search["selected_depth"]) is not int
            or search["selected_depth"] not in [1, 2, 3]):
        raise PolicyError("unsupported search specification")
    return policy


def make_policy(payload: dict[str, Any]) -> dict[str, Any]:
    """Wrap and validate a tree policy payload with its SHA-256 digest.
    See docs/policies.md#saved-trees.
    """
    policy = {"payload": payload, "sha256": content_hash(payload)}
    return validate_policy(policy)


def load_policy(path: str | Path) -> dict[str, Any]:
    """JSON-shaped form; new code uses `load_tree_policy`.
    See docs/policies.md#saved-trees.
    """
    return validate_policy(read_json(path, encoding="utf-8"))


def _tree_snapshot(policy: dict[str, Any]) -> TreePolicy:
    payload = policy["payload"]
    classifier = payload["classifier"]
    search = payload["search"]
    return TreePolicy(
        classifier=TreeClassifier(
            available_features=tuple(classifier["available_features"]),
            selected_features=tuple(classifier["selected_features"]),
            feature_params=FeatureParams(**classifier["feature_params"]),
            classes=tuple(classifier["classes"]),
            nodes=tuple(TreeLeaf(node["value"]) if node["value"] is not None else
                        TreeSplit(node["feature"], node["threshold"], node["left"], node["right"])
                        for node in classifier["nodes"]),
        ),
        routing_table=RoutingTable.from_wire(
            payload["routing_table"], input_types=payload.get("input_types"),
        ),
        fit_provenance=FitProvenance(**payload["fit_provenance"]),
        search=TreeSearch(**{**search, "depths": tuple(search["depths"])}),
        sha256=policy["sha256"],
    )


def parse_tree_policy(policy: Any) -> TreePolicy:
    """Validate a wire policy and return a runtime snapshot.
    See docs/policies.md#saved-trees.
    """
    return _tree_snapshot(validate_policy(policy))


def load_tree_policy(path: str | Path) -> TreePolicy:
    """Load a saved tree as a validated runtime snapshot.
    See docs/policies.md#saved-trees.
    """

    return parse_tree_policy(read_json(path, encoding="utf-8"))


def build_tree_policy(classifier: TreeClassifier, table: RoutingTable,
                      provenance: FitProvenance, search: TreeSearch) -> TreePolicy:
    """Build a validated tree policy snapshot from its component records.
    See docs/policies.md#saved-trees.
    """
    wire = make_policy(_tree_payload(classifier, table, provenance, search))
    return TreePolicy(classifier, table, provenance, search, wire["sha256"])


def predict_features(features: Mapping[str, float], policy: TreePolicy | dict[str, Any]) -> str:
    """Apply the tree to selected feature values and return its leaf class.
    See docs/policies.md#saved-trees.
    """
    if not isinstance(policy, TreePolicy):
        validate_policy(policy)
        policy = _tree_snapshot(policy)
    classifier = policy.classifier
    values: dict[str, float] = {}
    for name in classifier.selected_features:
        if name not in features:
            raise PolicyError(f"missing feature: {name}")
        _finite_number(features[name], name)
        try:
            values[name] = struct.unpack("=f", struct.pack("=f", float(features[name])))[0]
        except (OverflowError, struct.error) as exc:
            raise PolicyError("feature overflows float32") from exc
        if not math.isfinite(values[name]):
            raise PolicyError("feature overflows float32")
    nodes = classifier.nodes
    index = 0
    while True:
        node = nodes[index]
        if isinstance(node, TreeLeaf):
            return node.value
        value = values[node.feature]
        index = node.left if value <= node.threshold else node.right


def route_with_policy(
    image: Image.Image | np.ndarray,
    model_tier: str | routing.ModelTier,
    policy: TreePolicy | dict[str, Any],
    *,
    latency_budget: float | None = None,
    latency_costs: dict[str, float] | None = None,
    execution_mode: str = ExecutionMode.ASSIGNED.value,
) -> SavedRoute:
    """Route an image by a saved tree and return the route and trace.
    See docs/policies.md#saved-policy-execution.
    """
    if not isinstance(policy, TreePolicy):
        validate_policy(policy)
        policy = _tree_snapshot(policy)
    tier = model_tier.value if isinstance(model_tier, routing.ModelTier) else model_tier
    if tier not in TIERS:
        raise InvalidProfileError("model tier must be supplied explicitly")
    params = policy.classifier.feature_params
    thresholds = RoutingThresholds(**{**routing.DEFAULT_THRESHOLDS,
                                      "gradient_threshold": params.gradient_threshold,
                                      "block_size": params.block_size})
    features = routing.classify_attack_type(image, thresholds=thresholds).features
    if set(features) != set(FEATURES):
        raise PolicyError("normative extractor returned an unexpected feature set")
    for name, value in features.items():
        _finite_number(value, name)
    attack_class = predict_features(features, policy)
    profile = routing.ModelTier(tier)
    route_name = routing.route(
        attack_class, profile,
        latency_budget=latency_budget, latency_costs=latency_costs,
        routing_table=policy.routing_table,
        execution_mode=execution_mode,
    )
    trace = {
        "policy_sha256": policy.sha256,
        "model_tier": tier,
        "predicted_class": attack_class,
        "selected_features": list(policy.classifier.selected_features),
        "features": {name: float(features[name]) for name in FEATURES},
        "route": route_name,
    }
    if (latency_budget is not None or latency_costs is not None
            or execution_mode != ExecutionMode.ASSIGNED.value):
        trace.update({
            "assigned_route": policy.routing_table.route_for(RoutingCell(attack_class, profile)),
            "execution_mode": execution_mode,
            "latency_budget": None if latency_budget is None else float(latency_budget),
            "latency_profile_sha256": (None if latency_costs is None else
                content_hash({name: float(value) for name, value in latency_costs.items()})),
        })
    return SavedRoute(route_name, trace)


@dataclass(frozen=True, slots=True)
class ConfiguredRun:
    """Hold the selected route, routing trace, and defense result.
    See docs/policies.md#saved-policy-execution.
    """

    route: str
    trace: dict[str, Any]
    result: Any


def run_with_policy(
    image: Image.Image | np.ndarray,
    text: str,
    model: Any,
    model_tier: str | routing.ModelTier,
    policy: TreePolicy | dict[str, Any],
    *,
    seed: int | None = None,
    defense_overrides: dict[str, Any] | None = None,
    latency_budget: float | None = None,
    latency_costs: dict[str, float] | None = None,
    execution_mode: str = ExecutionMode.ASSIGNED.value,
    implementation: str = "measured",
) -> ConfiguredRun:
    """Select and execute a saved-policy route, returning the traced result.
    See docs/policies.md#saved-policy-execution.
    """
    selection = route_with_policy(
        image, model_tier, policy,
        latency_budget=latency_budget, latency_costs=latency_costs,
        execution_mode=execution_mode,
    )
    pipeline = build_defense_pipeline(
        selection.route, model, seed=seed, defense_overrides=defense_overrides,
        implementation=implementation,
    )
    trace = selection.trace
    trace["adapter_implementation"] = pipeline.implementation
    try:
        result = pipeline(image, text, seed=seed)
    except PipelinePhaseError as exc:
        exc.result.metadata["routing"] = trace
        raise
    result.metadata["routing"] = trace
    return ConfiguredRun(route=selection.route, trace=trace, result=result)
