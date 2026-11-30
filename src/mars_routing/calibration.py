"""Fit and export an offline input-type classifier with a route table.
See docs/calibration.md#grouped-search.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from importlib import import_module
from pathlib import Path
from types import MappingProxyType, ModuleType
from typing import Any

import numpy as np

from mars_routing._routing_records import AttackType, FeatureParams, FitScore, ModelTier, RoutingCell, RoutingTable
from mars_routing.configured_routing import (
    FEATURES, FitProvenance, PolicyError, TreeClassifier, TreeLeaf,
    TreePolicy, TreeSearch, TreeSplit, build_tree_policy, canonical_bytes,
    canonical_route_table, valid_feature_params,
)
from mars_routing.helpers.hashing import is_sha256_hex as _valid_hash, sha256_hex
from mars_routing.helpers.json_io import open_jsonl, read_json
from mars_routing.helpers.validation import has_exact_keys, is_int_or_float
from mars_routing.policy_tables import estimate_confusion, estimate_regret_matrix, regret_score
from mars_routing.route_selection import ROUTE_ORDER

CONFIG_SCHEMA = "mars-fit-config-1"
EXPORT_SCHEMA = "mars-fit-export-1"
ATTACK_LABELS = (AttackType.TYPOGRAPHY.value, AttackType.PATCH.value)
CLASS_LABELS = (*ATTACK_LABELS, AttackType.CLEAN.value)
FIT_SCORES = tuple(score.value for score in FitScore)


@dataclass(frozen=True, slots=True)
class FitConfig:
    available_features: tuple[str, ...]
    depths: tuple[int, ...]
    n_folds: int
    seed: int
    attack_to_clean_penalty: float
    criterion: str
    min_samples_leaf: int
    class_labels: tuple[str, ...]
    attack_labels: tuple[str, ...]
    clean_label: str

    def to_wire(self) -> dict[str, Any]:
        return {"schema_version": CONFIG_SCHEMA, **asdict(self),
                "available_features": list(self.available_features), "depths": list(self.depths),
                "class_labels": list(self.class_labels), "attack_labels": list(self.attack_labels)}


@dataclass(frozen=True, slots=True)
class _FitIdentity:
    sample_id: str
    text_sha256: str
    source_image_sha256: str
    feature_image_sha256: str


@dataclass(frozen=True, slots=True)
class FitRow(_FitIdentity):
    label: str
    features: Mapping[str, int | float]
    feature_params: FeatureParams

    def __post_init__(self) -> None:
        object.__setattr__(self, "features", MappingProxyType(dict(self.features)))

    def to_wire(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "split": "fit",
            "label": self.label,
            "features": dict(self.features),
            "feature_params": self.feature_params.to_wire(),
            "text_sha256": self.text_sha256,
            "source_image_sha256": self.source_image_sha256,
            "feature_image_sha256": self.feature_image_sha256,
        }


@dataclass(frozen=True, slots=True)
class FitManifest:
    namespace: str
    source_namespace: str
    n_rows: int
    fit_rows_sha256: str
    feature_params: FeatureParams

    def to_wire(self) -> dict[str, Any]:
        return {"schema_version": EXPORT_SCHEMA, "namespace": self.namespace,
                "source_namespace": self.source_namespace, "split": "fit", "n_rows": self.n_rows,
                "fit_rows_sha256": self.fit_rows_sha256, "feature_params": self.feature_params.to_wire()}


@dataclass(frozen=True, slots=True)
class FitExportWire:
    """JSON-shaped form; new code uses `load_fit_export_record`.
    See docs/calibration.md#fit-export-and-validation.
    """

    rows: list[dict[str, Any]]
    manifest: dict[str, Any]

    def to_wire(self) -> list[list[dict[str, Any]] | dict[str, Any]]:
        return [self.rows, self.manifest]


@dataclass(frozen=True, slots=True)
class FitExport:
    """Hold validated tuning rows and their export manifest.
    See docs/calibration.md#fit-export-and-validation.
    """

    rows: tuple[FitRow, ...]
    manifest: FitManifest

    def to_wire(self) -> list[list[dict[str, Any]] | dict[str, Any]]:
        """Return the export's JSON-compatible pair. See docs/calibration.md#fit-export-and-validation."""
        return [[row.to_wire() for row in self.rows], self.manifest.to_wire()]


def validate_config(config: Any) -> dict[str, Any]:
    """Validate the wire configuration for the predeclared fit search.
    See docs/calibration.md#fit-configuration.
    """

    required = {
        "schema_version", "available_features", "depths", "n_folds", "seed",
        "attack_to_clean_penalty", "criterion", "min_samples_leaf",
        "class_labels", "attack_labels", "clean_label",
    }
    if not has_exact_keys(config, required):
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
        "attack_labels": list(ATTACK_LABELS), "clean_label": AttackType.CLEAN.value,
    }
    if (any(config[key] != value for key, value in fixed.items())
            or any(type(config[key]) is not int for key in ["n_folds", "seed", "min_samples_leaf"])
            or not isinstance(config["depths"], list)
            or any(type(depth) is not int for depth in config["depths"])
            or type(config["attack_to_clean_penalty"]) is not float):
        raise PolicyError("fit config differs from the predeclared search")
    return config


def parse_fit_config(config: Any) -> FitConfig:
    """Validate an in-memory fit configuration and return a snapshot.
    See docs/calibration.md#fit-configuration.
    """
    validate_config(config)
    return FitConfig(
        available_features=tuple(config["available_features"]), depths=tuple(config["depths"]),
        n_folds=config["n_folds"], seed=config["seed"],
        attack_to_clean_penalty=config["attack_to_clean_penalty"], criterion=config["criterion"],
        min_samples_leaf=config["min_samples_leaf"], class_labels=tuple(config["class_labels"]),
        attack_labels=tuple(config["attack_labels"]), clean_label=config["clean_label"],
    )


def load_fit_config(path: str | Path) -> FitConfig:
    """Load and validate a fit configuration from JSON.
    See docs/calibration.md#fit-configuration.
    """
    return parse_fit_config(read_json(path, encoding="utf-8"))


def rows_digest(rows: Any) -> str:
    return sha256_hex(canonical_bytes(rows))


def validate_fit_export_objects(rows: Any, manifest: Any) -> None:
    """Validate fit rows against their export manifest.
    See docs/calibration.md#fit-export-and-validation.
    """
    if (not has_exact_keys(manifest, {
            "schema_version", "namespace", "source_namespace", "split",
            "n_rows", "fit_rows_sha256", "feature_params",
        })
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
        if not has_exact_keys(row, {
            "sample_id", "split", "label", "features", "feature_params",
            "text_sha256", "source_image_sha256", "feature_image_sha256",
        }):
            raise PolicyError("invalid fit row fields")
        sample_id = row["sample_id"]
        if (not isinstance(sample_id, str) or not sample_id or sample_id in ids
                or row["split"] != "fit" or row["label"] not in CLASS_LABELS
                or not valid_feature_params(row["feature_params"])):
            raise PolicyError("duplicate, non-fit, or inconsistent fit row")
        ids.add(sample_id)
        for name in ["text_sha256", "source_image_sha256", "feature_image_sha256"]:
            if not _valid_hash(row[name]):
                raise PolicyError(f"invalid {name}")
        features = row["features"]
        if not has_exact_keys(features, set(FEATURES)):
            raise PolicyError("missing or unsupported feature")
        for name in FEATURES:
            value = features[name]
            if not is_int_or_float(value) or not math.isfinite(value):
                raise PolicyError(f"non-finite feature: {name}")
    if [row["sample_id"] for row in rows] != sorted(ids):
        raise PolicyError("fit export rows must be ordered by sample_id")


def load_fit_export(rows_path: str | Path, manifest_path: str | Path) -> FitExportWire:
    """JSON-shaped form; new code uses `load_fit_export_record`.
    See docs/calibration.md#fit-export-and-validation.
    """
    manifest = read_json(manifest_path, encoding="utf-8")
    with open_jsonl(rows_path, encoding="utf-8",
                    blank_error=PolicyError("empty line in fit export")) as entries:
        rows = list(entries)
    validate_fit_export_objects(rows, manifest)
    return FitExportWire(rows, manifest)


def _fit_export_snapshot(rows: list[dict[str, Any]], manifest: dict[str, Any]) -> FitExport:
    return FitExport(
        rows=tuple(FitRow(
            sample_id=row["sample_id"], label=row["label"], features=row["features"],
            feature_params=FeatureParams(**row["feature_params"]), text_sha256=row["text_sha256"],
            source_image_sha256=row["source_image_sha256"], feature_image_sha256=row["feature_image_sha256"],
        ) for row in rows),
        manifest=FitManifest(
            namespace=manifest["namespace"], source_namespace=manifest["source_namespace"],
            n_rows=manifest["n_rows"], fit_rows_sha256=manifest["fit_rows_sha256"],
            feature_params=FeatureParams(**manifest["feature_params"]),
        ),
    )


def parse_fit_export(rows: Any, manifest: Any) -> FitExport:
    """Validate in-memory fit inputs and return their snapshot.
    See docs/calibration.md#fit-export-and-validation.
    """

    validate_fit_export_objects(rows, manifest)
    return _fit_export_snapshot(rows, manifest)


def load_fit_export_record(rows_path: str | Path, manifest_path: str | Path) -> FitExport:
    """Load the fit JSONL rows and manifest as a validated snapshot.
    See docs/calibration.md#fit-export-and-validation.
    """
    wire = load_fit_export(rows_path, manifest_path)
    return _fit_export_snapshot(wire.rows, wire.manifest)


@dataclass(frozen=True, slots=True)
class _FitIdentityKey:
    namespace: str
    digest: str


def component_groups(rows: Sequence[FitRow | Mapping[str, Any]]) -> list[str]:
    """Group fit rows connected by shared text or image hashes.
    See docs/calibration.md#identity-components.
    """
    identities = [row if isinstance(row, FitRow) else _FitIdentity(
        row["sample_id"], row["text_sha256"], row["source_image_sha256"], row["feature_image_sha256"],
    ) for row in rows]
    parent = list(range(len(identities)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        a = find(left)
        b = find(right)
        if a != b:
            parent[max(a, b)] = min(a, b)

    owner: dict[_FitIdentityKey, int] = {}
    for index, row in enumerate(identities):
        for name in ["text_sha256", "source_image_sha256", "feature_image_sha256"]:
            key = _FitIdentityKey(name, getattr(row, name))
            if key in owner:
                union(index, owner[key])
            else:
                owner[key] = index
        for name in ["source_image_sha256", "feature_image_sha256"]:
            key = _FitIdentityKey("any_image_sha256", getattr(row, name))
            if key in owner:
                union(index, owner[key])
            else:
                owner[key] = index
    components: dict[int, list[str]] = {}
    for index, row in enumerate(identities):
        components.setdefault(find(index), []).append(row.sample_id)
    names = {root: min(ids) for root, ids in components.items()}
    return [names[find(index)] for index in range(len(identities))]


def _load_sklearn() -> ModuleType:
    try:
        return import_module("mars_routing._sklearn_backend")
    except ImportError as exc:
        raise RuntimeError("offline calibration requires scikit-learn") from exc


@dataclass(frozen=True, slots=True, eq=False)
class _FitSplit:
    train_indices: np.ndarray
    held_out_indices: np.ndarray


def _folds(labels: np.ndarray, groups: list[str], seed: int) -> list[_FitSplit]:
    splitter = _load_sklearn().StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
    folds = [_FitSplit(train, held_out)
             for train, held_out in splitter.split(np.zeros((len(labels), 1)), labels, groups)]
    for fold in folds:
        if ({groups[index] for index in fold.train_indices}
                & {groups[index] for index in fold.held_out_indices}):
            raise PolicyError("text/image component crosses an internal fold")
        if set(labels[fold.train_indices]) != set(CLASS_LABELS):
            raise PolicyError("training fold lacks a required class")
        if not any(label in ATTACK_LABELS for label in labels[fold.held_out_indices]):
            raise PolicyError("held-out fold lacks attack-labelled inputs")
    return folds


def _tree_nodes(tree: Any, selected: tuple[str, ...]) -> tuple[TreeLeaf | TreeSplit, ...]:
    raw = tree.tree_
    nodes: list[TreeLeaf | TreeSplit] = []
    for index in range(raw.node_count):
        feature_index = int(raw.feature[index])
        if feature_index < 0:
            value = tree.classes_[int(np.argmax(raw.value[index][0]))]
            nodes.append(TreeLeaf(str(value)))
        else:
            nodes.append(TreeSplit(
                feature=selected[feature_index], threshold=float(raw.threshold[index]),
                left=int(raw.children_left[index]), right=int(raw.children_right[index]),
            ))
    return tuple(nodes)


@dataclass(frozen=True, slots=True)
class FoldScore:
    macro_f1: float
    attack_to_clean: float
    score: float
    held_out_n: int
    attack_n: int
    train_groups: int
    held_out_groups: int
    negative_expected_regret: float | None = None

    def to_wire(self) -> dict[str, Any]:
        record = asdict(self)
        if self.negative_expected_regret is None:
            del record["negative_expected_regret"]
        return record


@dataclass(frozen=True, slots=True)
class FitCandidate:
    features: tuple[str, ...]
    depth: int
    score: float
    folds: tuple[FoldScore, ...]

    def selection_wire(self) -> dict[str, Any]:
        return {"features": list(self.features), "depth": self.depth, "score": self.score}

    def to_wire(self) -> dict[str, Any]:
        return {**self.selection_wire(), "folds": [fold.to_wire() for fold in self.folds]}


@dataclass(frozen=True, slots=True)
class _FoldGroups:
    train: tuple[str, ...]
    held_out: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _RegretContext:
    model_tier: str
    outcomes_sha256: str


@dataclass(frozen=True, slots=True)
class FitResult:
    policy: TreePolicy
    selected: FitCandidate
    candidates: tuple[FitCandidate, ...]
    fold_groups: tuple[_FoldGroups, ...]
    sklearn_version: str
    tree: Any = field(repr=False, compare=False)
    regret: _RegretContext | None = None

    def candidate_log(self) -> dict[str, Any]:
        log = {
            **asdict(self.policy.fit_provenance),
            "fold_group_sets": [{"train": list(fold.train), "held_out": list(fold.held_out)}
                                for fold in self.fold_groups],
            "candidates": [candidate.to_wire() for candidate in self.candidates],
            "selected": self.selected.selection_wire(),
            "tie_rule": "highest score; fewer features; shallower depth; lexical features",
            "sklearn_version": self.sklearn_version,
            "policy_sha256": self.policy.sha256,
        }
        if self.regret is not None:
            log.update(score=self.policy.search.score, score_model="true_type_marginals",
                       model_tier=self.regret.model_tier, outcomes_sha256=self.regret.outcomes_sha256)
        return log


@dataclass(frozen=True, slots=True)
class LegacyFitResult:
    """JSON-shaped form; new code uses `fit_policy_records`.
    The `candidate_log` field holds the dictionary from `FitResult.candidate_log()`.
    See docs/calibration.md#output-and-provenance.
    """

    policy: dict[str, Any]
    candidate_log: dict[str, Any]
    tree: Any


def fit_policy(
    rows: list[dict[str, Any]],
    manifest: dict[str, Any],
    config: dict[str, Any],
    *,
    routing_table: dict[str, str] | None = None,
    score: str = FitScore.MACRO_F1_MINUS_ATTACK_TO_CLEAN.value,
    outcomes: dict[str, dict[str, float]] | None = None,
    model_tier: str = ModelTier.MEDIUM.value,
) -> LegacyFitResult:
    """JSON-shaped form; new code uses `fit_policy_records`.
    See docs/calibration.md#output-and-provenance.
    """
    fit_config = parse_fit_config(config)
    result = fit_policy_records(
        parse_fit_export(rows, manifest), fit_config,
        routing_table=routing_table, score=score, outcomes=outcomes, model_tier=model_tier,
    )
    return LegacyFitResult(result.policy.to_wire(), result.candidate_log(), result.tree)


def fit_policy_records(
    export: FitExport,
    config: FitConfig,
    *,
    routing_table: dict[str, str] | RoutingTable | None = None,
    score: str = FitScore.MACRO_F1_MINUS_ATTACK_TO_CLEAN.value,
    outcomes: dict[str, dict[str, float]] | None = None,
    model_tier: str = ModelTier.MEDIUM.value,
) -> FitResult:
    """Fit from validated snapshots and return the policy and search results.
    See docs/calibration.md#grouped-search.
    """
    rows = export.rows
    manifest = export.manifest
    if isinstance(routing_table, RoutingTable):
        table = routing_table
        if table.input_types is not None and not set(config.class_labels).issubset(table.input_types):
            raise PolicyError("invalid routing table")
    else:
        if routing_table is not None and not isinstance(routing_table, dict):
            raise PolicyError("invalid routing table")
        wire_table = canonical_route_table() if routing_table is None else routing_table
        if (set(wire_table) != set(canonical_route_table())
                or any(not isinstance(route, str) or route not in ROUTE_ORDER
                       for route in wire_table.values())):
            raise PolicyError("invalid routing table")
        table = RoutingTable.from_wire(wire_table)
    if score not in FIT_SCORES:
        raise PolicyError("unsupported fit score")
    if not any(tier.value == model_tier for tier in ModelTier):
        raise PolicyError("unsupported model profile")
    tier = ModelTier(model_tier)
    decision_table = {label: table.route_for(RoutingCell(AttackType(label), tier))
                      for label in config.class_labels}
    paired = None
    if score == FitScore.NEGATIVE_EXPECTED_REGRET.value:
        if not isinstance(outcomes, dict) or set(outcomes) != {row.sample_id for row in rows}:
            raise PolicyError("outcomes must cover exactly the fit sample IDs")
        paired = [outcomes[row.sample_id] for row in rows]
        try:
            estimate_regret_matrix(decision_table, paired, [row.label for row in rows])
        except (TypeError, ValueError) as exc:
            raise PolicyError(f"invalid paired outcomes: {exc}") from exc
    elif outcomes is not None:
        raise PolicyError("paired outcomes require negative_expected_regret")
    backend = _load_sklearn()

    labels = np.array([row.label for row in rows])
    groups = component_groups(rows)
    folds = _folds(labels, groups, config.seed)
    available = sorted(config.available_features)
    candidates: list[FitCandidate] = []
    for size in range(1, len(available) + 1):
        for selected in itertools.combinations(available, size):
            matrix = _feature_matrix(rows, selected)
            for depth in config.depths:
                fold_scores: list[FoldScore] = []
                for fold in folds:
                    train = fold.train_indices
                    held_out = fold.held_out_indices
                    tree = backend.DecisionTreeClassifier(
                        criterion=config.criterion, max_depth=depth, min_samples_leaf=config.min_samples_leaf,
                        random_state=config.seed,
                    )
                    tree.fit(matrix[train], labels[train])
                    predicted = tree.predict(matrix[held_out])
                    f1 = float(backend.f1_score(
                        labels[held_out], predicted, labels=list(config.class_labels),
                        average="macro", zero_division=0,
                    ))
                    attack_mask = np.isin(labels[held_out], config.attack_labels)
                    attack_n = int(attack_mask.sum())
                    wrong = int(np.logical_and(
                        attack_mask, predicted == config.clean_label,
                    ).sum())
                    attack_to_clean = wrong / attack_n
                    selected_score = f1 - config.attack_to_clean_penalty * attack_to_clean
                    regret_based_score = None
                    if paired is not None:
                        true_types = [str(value) for value in labels[held_out]]
                        confusion = estimate_confusion(
                            true_types, [str(value) for value in predicted],
                            prediction_types=config.class_labels,
                        )
                        regret = estimate_regret_matrix(
                            decision_table, [paired[index] for index in held_out], true_types,
                        )
                        selected_score = regret_score(confusion, regret)
                        regret_based_score = selected_score
                    fold_scores.append(FoldScore(
                        macro_f1=f1, attack_to_clean=attack_to_clean, score=selected_score,
                        held_out_n=int(len(held_out)), attack_n=attack_n,
                        train_groups=len(set(groups[index] for index in train)),
                        held_out_groups=len(set(groups[index] for index in held_out)),
                        negative_expected_regret=regret_based_score,
                    ))
                candidates.append(FitCandidate(
                    features=selected, depth=depth, folds=tuple(fold_scores),
                    score=sum(item.score for item in fold_scores) / config.n_folds,
                ))
    chosen = min(candidates, key=lambda item: (
        -item.score, len(item.features), item.depth, item.features,
    ))
    matrix = _feature_matrix(rows, chosen.features)
    final_tree = backend.DecisionTreeClassifier(
        criterion=config.criterion, max_depth=chosen.depth, min_samples_leaf=config.min_samples_leaf,
        random_state=config.seed,
    )
    final_tree.fit(matrix, labels)
    policy = build_tree_policy(
        classifier=TreeClassifier(available, chosen.features, manifest.feature_params,
                                  tuple(str(value) for value in final_tree.classes_),
                                  _tree_nodes(final_tree, chosen.features)),
        table=table,
        provenance=FitProvenance(manifest.namespace, manifest.fit_rows_sha256, len(rows), len(set(groups))),
        search=TreeSearch(config.seed, config.n_folds, config.depths, config.criterion,
                          config.min_samples_leaf, config.attack_to_clean_penalty, score, chosen.depth),
    )
    fold_groups = tuple(
        _FoldGroups(tuple(sorted({groups[i] for i in fold.train_indices})),
                    tuple(sorted({groups[i] for i in fold.held_out_indices})))
        for fold in folds
    )
    regret = _RegretContext(model_tier, rows_digest(outcomes)) if paired is not None else None
    return FitResult(policy, chosen, tuple(candidates), fold_groups, backend.SKLEARN_VERSION, final_tree, regret)


def _feature_matrix(rows: tuple[FitRow, ...], selected: tuple[str, ...]) -> np.ndarray:
    return np.array([[row.features[name] for name in selected] for row in rows], dtype=np.float32)
