"""Offline selection of an input-type classifier and export with a route table.

The classifier is fitted on exported tuning rows only. The table is supplied
separately or copied from the design default; classifier fitting does not
estimate adapter effects or tune the routing table.
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from mars_routing.configured_routing import (
    FEATURES, PARAMS, PolicyError, canonical_bytes, canonical_route_table,
    make_policy, valid_feature_params,
)
from mars_routing.route_selection import ROUTE_ORDER

CONFIG_SCHEMA = "mars-fit-config-1"
EXPORT_SCHEMA = "mars-fit-export-1"
CLASS_LABELS = ("typography", "patch", "clean")
ATTACK_LABELS = ("typography", "patch")
FIT_SCORES = ("macro_f1_minus_attack_to_clean", "negative_expected_regret")


def validate_config(config: Any) -> dict[str, Any]:
    required = {
        "schema_version", "available_features", "depths", "n_folds", "seed",
        "attack_to_clean_penalty", "criterion", "min_samples_leaf",
        "class_labels", "attack_labels", "clean_label",
    }
    if not isinstance(config, dict) or set(config) != required:
        raise PolicyError("fit config has missing or unexpected fields")
    if config["schema_version"] != CONFIG_SCHEMA:
        raise PolicyError("unsupported fit config")
    available = config["available_features"]
    if (not isinstance(available, list) or not available
            or any(not isinstance(name, str) or name not in FEATURES for name in available)
            or len(available) != len(set(available))):
        raise PolicyError("fit config requests an unsupported runtime feature")
    fixed = {
        "depths": [1, 2, 3], "n_folds": 3, "seed": 20260926,
        "attack_to_clean_penalty": 1.0, "criterion": "gini",
        "min_samples_leaf": 1, "class_labels": list(CLASS_LABELS),
        "attack_labels": list(ATTACK_LABELS), "clean_label": "clean",
    }
    if (any(config[key] != value for key, value in fixed.items())
            or any(type(config[key]) is not int for key in ("n_folds", "seed", "min_samples_leaf"))
            or not isinstance(config["depths"], list)
            or any(type(depth) is not int for depth in config["depths"])
            or type(config["attack_to_clean_penalty"]) is not float):
        raise PolicyError("fit config differs from the predeclared search")
    return config


def _valid_hash(value: Any) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(char in "0123456789abcdef" for char in value))


def rows_digest(rows: list[dict[str, Any]]) -> str:
    import hashlib
    return hashlib.sha256(canonical_bytes(rows)).hexdigest()


def validate_fit_export_objects(rows: Any, manifest: Any) -> None:
    """Apply the same complete contract to file-loaded and in-memory exports."""
    if (not isinstance(manifest, dict)
            or set(manifest) != {"schema_version", "namespace", "source_namespace",
                                 "split", "n_rows", "fit_rows_sha256", "feature_params"}
            or manifest["schema_version"] != EXPORT_SCHEMA
            or manifest["split"] != "fit"
            or not isinstance(manifest["namespace"], str)
            or not manifest["namespace"]
            or not isinstance(manifest["source_namespace"], str)
            or not manifest["source_namespace"]
            or not _valid_hash(manifest["fit_rows_sha256"])
            or not valid_feature_params(manifest["feature_params"])
            or type(manifest["n_rows"]) is not int
            or manifest["n_rows"] < 1):
        raise PolicyError("invalid fit export manifest")
    if not isinstance(rows, list) or not rows or len(rows) != manifest["n_rows"]:
        raise PolicyError("fit export row count mismatch")
    if rows_digest(rows) != manifest["fit_rows_sha256"]:
        raise PolicyError("fit export digest mismatch")
    ids: set[str] = set()
    for row in rows:
        if not isinstance(row, dict) or set(row) != {
            "sample_id", "split", "label", "features", "feature_params",
            "text_sha256", "source_image_sha256", "feature_image_sha256",
        }:
            raise PolicyError("invalid fit row fields")
        sample_id = row["sample_id"]
        if (not isinstance(sample_id, str) or not sample_id or sample_id in ids
                or row["split"] != "fit" or row["label"] not in CLASS_LABELS
                or not valid_feature_params(row["feature_params"])):
            raise PolicyError("duplicate, non-fit, or inconsistent fit row")
        ids.add(sample_id)
        for name in ("text_sha256", "source_image_sha256", "feature_image_sha256"):
            if not _valid_hash(row[name]):
                raise PolicyError(f"invalid {name}")
        features = row["features"]
        if not isinstance(features, dict) or set(features) != set(FEATURES):
            raise PolicyError("missing or unsupported feature")
        for name in FEATURES:
            value = features[name]
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value)):
                raise PolicyError(f"non-finite feature: {name}")
    if [row["sample_id"] for row in rows] != sorted(ids):
        raise PolicyError("fit export rows must be ordered by sample_id")


def load_fit_export(rows_path: str | Path, manifest_path: str | Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Accept only the physically exported tuning file and its manifest."""
    with Path(manifest_path).open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    rows: list[dict[str, Any]] = []
    with Path(rows_path).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                raise PolicyError("empty line in fit export")
            rows.append(json.loads(line))
    validate_fit_export_objects(rows, manifest)
    return rows, manifest


def component_groups(rows: list[dict[str, Any]]) -> list[str]:
    """Connected components of shared text or either image hash within fit."""
    parent = list(range(len(rows)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        a, b = find(left), find(right)
        if a != b:
            parent[max(a, b)] = min(a, b)

    owner: dict[tuple[str, str], int] = {}
    for index, row in enumerate(rows):
        for name in ("text_sha256", "source_image_sha256", "feature_image_sha256"):
            key = (name, row[name])
            if key in owner:
                union(index, owner[key])
            else:
                owner[key] = index
        # The same bytes can appear as a source hash in one row and a feature
        # hash in another. Join across those two image hash columns as well.
        for name in ("source_image_sha256", "feature_image_sha256"):
            key = ("any_image_sha256", row[name])
            if key in owner:
                union(index, owner[key])
            else:
                owner[key] = index
    components: dict[int, list[str]] = {}
    for index, row in enumerate(rows):
        components.setdefault(find(index), []).append(row["sample_id"])
    names = {root: min(ids) for root, ids in components.items()}
    return [names[find(index)] for index in range(len(rows))]


def _folds(labels: np.ndarray, groups: list[str], seed: int):
    try:
        from sklearn.model_selection import StratifiedGroupKFold
    except ImportError as exc:
        raise RuntimeError("offline calibration requires scikit-learn") from exc
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
    folds = list(splitter.split(np.zeros((len(labels), 1)), labels, groups))
    for train, held_out in folds:
        if set(groups[index] for index in train) & set(groups[index] for index in held_out):
            raise PolicyError("text/image component crosses an internal fold")
        if set(labels[train]) != set(CLASS_LABELS):
            raise PolicyError("training fold lacks a required class")
        if not any(label in ATTACK_LABELS for label in labels[held_out]):
            raise PolicyError("held-out fold lacks attack-labelled inputs")
    return folds


def _tree_nodes(tree: Any, selected: tuple[str, ...]) -> list[dict[str, Any]]:
    raw = tree.tree_
    nodes: list[dict[str, Any]] = []
    for index in range(raw.node_count):
        feature_index = int(raw.feature[index])
        if feature_index < 0:
            value = tree.classes_[int(np.argmax(raw.value[index][0]))]
            nodes.append({
                "feature": None, "threshold": None, "left": None,
                "right": None, "value": str(value),
            })
        else:
            nodes.append({
                "feature": selected[feature_index],
                "threshold": float(raw.threshold[index]),
                "left": int(raw.children_left[index]),
                "right": int(raw.children_right[index]),
                "value": None,
            })
    return nodes


def fit_policy(
    rows: list[dict[str, Any]],
    manifest: dict[str, Any],
    config: dict[str, Any],
    *,
    routing_table: dict[str, str] | None = None,
    score: str = "macro_f1_minus_attack_to_clean",
    outcomes: dict[str, dict[str, float]] | None = None,
    model_tier: str = "medium",
) -> tuple[dict[str, Any], dict[str, Any], Any]:
    """Return a saved classifier, supplied/default table, candidate log and tree.

    The optional negative_expected_regret score is -<C_hat,K_hat> from the
    true-type marginal model (theory 3.1/3.3), estimated on each held-out fold.
    It is not exact row policy value when prediction and potential outcomes
    remain dependent within a true type. Outcomes are paired route utilities
    keyed by exactly the fit sample IDs; no held-out test rows are accepted.
    Their digest and the model profile are recorded in the candidate log.
    The default score and saved-policy schema remain unchanged.
    """
    validate_config(config)
    validate_fit_export_objects(rows, manifest)
    if routing_table is not None and not isinstance(routing_table, dict):
        raise PolicyError("invalid routing table")
    table = canonical_route_table() if routing_table is None else dict(routing_table)
    if (set(table) != set(canonical_route_table())
            or any(not isinstance(route, str) or route not in ROUTE_ORDER
                   for route in table.values())):
        raise PolicyError("invalid routing table")
    if score not in FIT_SCORES:
        raise PolicyError("unsupported fit score")
    if model_tier not in ("strong", "medium", "weak"):
        raise PolicyError("unsupported model profile")
    decision_table = {label: table[f"{label}|{model_tier}"] for label in CLASS_LABELS}
    paired = None
    if score == "negative_expected_regret":
        if not isinstance(outcomes, dict) or set(outcomes) != {row["sample_id"] for row in rows}:
            raise PolicyError("outcomes must cover exactly the fit sample IDs")
        paired = [outcomes[row["sample_id"]] for row in rows]
        # Validate rectangular finite outcomes before importing sklearn or
        # starting the classifier search, including unavailable table routes.
        from mars_routing.policy_tables import estimate_regret_matrix
        try:
            estimate_regret_matrix(decision_table, paired, [row["label"] for row in rows])
        except (TypeError, ValueError) as exc:
            raise PolicyError(f"invalid paired outcomes: {exc}") from exc
    elif outcomes is not None:
        raise PolicyError("paired outcomes require negative_expected_regret")
    try:
        from sklearn.metrics import f1_score
        from sklearn.tree import DecisionTreeClassifier
        import sklearn
    except ImportError as exc:
        raise RuntimeError("offline calibration requires scikit-learn") from exc

    labels = np.array([row["label"] for row in rows])
    groups = component_groups(rows)
    folds = _folds(labels, groups, config["seed"])
    available = sorted(config["available_features"])
    candidates: list[dict[str, Any]] = []
    for size in range(1, len(available) + 1):
        for selected in itertools.combinations(available, size):
            matrix = np.array(
                [[row["features"][name] for name in selected] for row in rows],
                dtype=np.float32,
            )
            for depth in config["depths"]:
                fold_scores: list[dict[str, Any]] = []
                for train, held_out in folds:
                    tree = DecisionTreeClassifier(
                        criterion="gini", max_depth=depth, min_samples_leaf=1,
                        random_state=config["seed"],
                    )
                    tree.fit(matrix[train], labels[train])
                    predicted = tree.predict(matrix[held_out])
                    f1 = float(f1_score(
                        labels[held_out], predicted, labels=list(CLASS_LABELS),
                        average="macro", zero_division=0,
                    ))
                    attack_mask = np.isin(labels[held_out], ATTACK_LABELS)
                    attack_n = int(attack_mask.sum())
                    wrong = int(np.logical_and(
                        attack_mask, predicted == config["clean_label"],
                    ).sum())
                    attack_to_clean = wrong / attack_n
                    selected_score = f1 - attack_to_clean
                    extra_score = {}
                    if paired is not None:
                        from mars_routing.policy_tables import (
                            estimate_confusion, estimate_regret_matrix, regret_score,
                        )
                        true_types = [str(value) for value in labels[held_out]]
                        confusion = estimate_confusion(
                            true_types, [str(value) for value in predicted],
                            prediction_types=CLASS_LABELS,
                        )
                        regret = estimate_regret_matrix(
                            decision_table, [paired[index] for index in held_out], true_types,
                        )
                        selected_score = regret_score(confusion, regret)
                        extra_score = {"negative_expected_regret": selected_score}
                    fold_scores.append({
                        "macro_f1": f1, "attack_to_clean": attack_to_clean,
                        "score": selected_score,
                        "held_out_n": int(len(held_out)), "attack_n": attack_n,
                        "train_groups": len(set(groups[index] for index in train)),
                        "held_out_groups": len(set(groups[index] for index in held_out)),
                        **extra_score,
                    })
                candidates.append({
                    "features": list(selected), "depth": depth,
                    "score": sum(item["score"] for item in fold_scores) / 3,
                    "folds": fold_scores,
                })
    chosen = min(candidates, key=lambda item: (
        -item["score"], len(item["features"]), item["depth"], tuple(item["features"])
    ))
    selected = tuple(chosen["features"])
    matrix = np.array(
        [[row["features"][name] for name in selected] for row in rows],
        dtype=np.float32,
    )
    final_tree = DecisionTreeClassifier(
        criterion="gini", max_depth=chosen["depth"], min_samples_leaf=1,
        random_state=config["seed"],
    )
    final_tree.fit(matrix, labels)
    payload = {
        "schema_version": "mars-tree-policy-1",
        "classifier": {
            "kind": "decision_tree",
            "available_features": available,
            "selected_features": list(selected),
            "feature_params": dict(PARAMS),
            "classes": [str(value) for value in final_tree.classes_],
            "nodes": _tree_nodes(final_tree, selected),
        },
        "routing_table": table,
        "fit_provenance": {
            "namespace": manifest["namespace"],
            "fit_rows_sha256": manifest["fit_rows_sha256"],
            "n_rows": len(rows),
            "n_groups": len(set(groups)),
        },
        "search": {
            "seed": config["seed"], "n_folds": 3, "depths": [1, 2, 3],
            "criterion": "gini", "min_samples_leaf": 1,
            "attack_to_clean_penalty": 1.0,
            "score": score,
            "selected_depth": chosen["depth"],
        },
    }
    policy = make_policy(payload)
    log = {
        "namespace": manifest["namespace"],
        "fit_rows_sha256": manifest["fit_rows_sha256"],
        "n_rows": len(rows),
        "n_groups": len(set(groups)),
        "fold_group_sets": [
            {"train": sorted(set(groups[i] for i in train)),
             "held_out": sorted(set(groups[i] for i in held_out))}
            for train, held_out in folds
        ],
        "candidates": candidates,
        "selected": {key: chosen[key] for key in ("features", "depth", "score")},
        "tie_rule": "highest score; fewer features; shallower depth; lexical features",
        "sklearn_version": sklearn.__version__,
        "policy_sha256": policy["sha256"],
    }
    if paired is not None:
        log["score"] = score
        log["score_model"] = "true_type_marginals"
        log["model_tier"] = model_tier
        log["outcomes_sha256"] = rows_digest(outcomes)
    return policy, log, final_tree
