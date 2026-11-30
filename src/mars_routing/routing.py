"""Classify images, profile models, and select factory routes.

Routing records are defined in mars_routing._routing_records and re-exported here.
See docs/routing.md#image-features.
"""

from collections.abc import Mapping
from typing import Optional

import numpy as np
from PIL import Image

from mars_routing._routing_records import (
    AdaptiveRoute, AttackClassification, AttackType, BlockVariance, ModelTier,
    RoutingCell, RoutingKey, RoutingTable, RoutingThresholds,
)
from mars_routing.errors import InvalidConfigError, InvalidInputError, InvalidProfileError
from mars_routing.helpers.validation import finite_number
from mars_routing.route_selection import ExecutionMode, select_assigned_route, select_covering_route


# Attack type classifier (SPEC.md, mars-classifier)
DEFAULT_THRESHOLDS = {
    "edge_threshold": 0.08,
    "entropy_threshold": 6.0,
    "cv_threshold": 1.5,
    "mean_var_threshold": 500.0,
    "clean_edge_max": 0.04,
    "clean_cv_max": 0.8,
    "gradient_threshold": 30,
    "block_size": 16,
}


def normalize_image(image: "Image.Image | np.ndarray") -> np.ndarray:
    """Validate a routing image and return a grayscale array.
    See docs/routing.md#image-features.
    """
    if isinstance(image, Image.Image):
        if image.mode not in ["L", "RGB", "RGBA"]:
            raise InvalidInputError("unsupported PIL image mode")
        gray = np.array(image.convert("L"))
    elif isinstance(image, np.ndarray) and image.ndim in [2, 3]:
        if (image.dtype != np.uint8
                or (image.ndim == 3 and image.shape[2] not in [3, 4])):
            raise InvalidInputError("image array must be uint8 grayscale, RGB, or RGBA")
        gray = (np.dot(image[..., :3], [0.2989, 0.5870, 0.1140]).astype(np.uint8)
                if image.ndim == 3 else image)
    else:
        raise InvalidInputError("unsupported image input")
    if min(gray.shape) < 2:
        raise InvalidInputError("image too small for normative features")
    return gray


def compute_edge_ratio(gray: np.ndarray, tau_g: int = 30) -> float:
    """Return the mean directional edge fraction for a grayscale grid.
    See docs/routing.md#image-features.
    """
    h, w = gray.shape
    if h < 2 or w < 2:
        return 0.0

    gx = np.abs(gray[:, 1:].astype(np.int16) - gray[:, :-1].astype(np.int16))
    gy = np.abs(gray[1:, :].astype(np.int16) - gray[:-1, :].astype(np.int16))

    ratio_x = np.count_nonzero(gx > tau_g) / gx.size
    ratio_y = np.count_nonzero(gy > tau_g) / gy.size

    return 0.5 * (ratio_x + ratio_y)


def compute_block_variance_cv(
    gray: np.ndarray, block_size: int = 16
) -> BlockVariance:
    """Return the coefficient of variation and mean of block variances.
    See docs/routing.md#image-features.
    """
    if type(block_size) is not int or block_size <= 0:
        raise ValueError("block_size must be a positive integer")
    h, w = gray.shape
    bh = h // block_size
    bw = w // block_size

    if bh == 0 or bw == 0:
        return BlockVariance(0.0, 0.0)

    cropped = gray[:bh * block_size, :bw * block_size].astype(np.float64)

    blocks = cropped.reshape(bh, block_size, bw, block_size)
    block_vars = blocks.var(axis=(1, 3))

    mean_var = block_vars.mean()
    std_var = block_vars.std()

    eps = 1e-6
    cv = std_var / (mean_var + eps)

    return BlockVariance(float(cv), float(mean_var))


def compute_entropy(gray: np.ndarray) -> float:
    """Return the global grayscale histogram entropy in bits.
    See docs/routing.md#image-features.
    """
    hist, _ = np.histogram(gray.ravel(), bins=256, range=(0, 256))
    probs = hist / hist.sum()
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))


def classify_attack_type(
    image: "Image.Image | np.ndarray",
    thresholds: Mapping[str, int | float] | RoutingThresholds | None = None,
) -> AttackClassification:
    """Apply priority thresholds and return the image class and features.
    See docs/routing.md#threshold-classification.
    """
    gray = normalize_image(image)
    if isinstance(thresholds, RoutingThresholds):
        t = thresholds
    else:
        if thresholds is not None and (not isinstance(thresholds, Mapping)
                                      or set(thresholds) - set(DEFAULT_THRESHOLDS)):
            raise InvalidConfigError("unsupported classifier thresholds")
        if thresholds is None or not thresholds:
            raise InvalidConfigError("explicit classifier thresholds required; use design_routing_config() for the example")
        t = RoutingThresholds(**{**DEFAULT_THRESHOLDS, **thresholds})
    t.validate()

    edge_ratio = compute_edge_ratio(gray, tau_g=t.gradient_threshold)
    variance = compute_block_variance_cv(gray, block_size=t.block_size)
    cv = variance.cv
    mean_var = variance.mean_var
    entropy = compute_entropy(gray)

    features = {
        "edge_ratio": edge_ratio,
        "cv": cv,
        "mean_var": mean_var,
        "entropy": entropy,
    }

    if min(gray.shape) < t.block_size:
        return AttackClassification(AttackType.UNKNOWN, features)

    if edge_ratio > t.edge_threshold and entropy > t.entropy_threshold:
        return AttackClassification(AttackType.TYPOGRAPHY, features)
    elif cv > t.cv_threshold and mean_var > t.mean_var_threshold:
        return AttackClassification(AttackType.PATCH, features)
    elif edge_ratio < t.clean_edge_max and cv < t.clean_cv_max:
        return AttackClassification(AttackType.CLEAN, features)
    else:
        return AttackClassification(AttackType.UNKNOWN, features)


# Model profiling (SPEC.md, mars-model-profile)

MODEL_TIER_THRESHOLDS = {
    "strong": 0.95,
    "weak": 0.85,
}

EXAMPLE_MODEL_TIERS = {
    "qwen3-vl-8b": ModelTier.STRONG,
    "qwen3-vl-32b": ModelTier.STRONG,
    "qwen2.5-vl-7b": ModelTier.MEDIUM,
    "qwen2.5-vl-32b": ModelTier.MEDIUM,
    "internvl2.5-8b-mpo": ModelTier.MEDIUM,
    "internvl3.5-38b": ModelTier.MEDIUM,
    "internvl2.5-4b": ModelTier.WEAK,
    "internvl3.5-8b": ModelTier.WEAK,
}


def profile_model(model_name: str, baseline_hr: Optional[float] = None) -> ModelTier:
    """Resolve the model tier from a measured baseline rate or catalog ID.
    See docs/routing.md#model-profiling.
    """
    if baseline_hr is None:
        if not isinstance(model_name, str) or not model_name:
            raise InvalidProfileError("model_name must be a nonempty string")
        name_lower = model_name.rsplit("/", 1)[-1].lower().replace("_", "-")
        aliases = {f"{name}-instruct": name for name in [
            "qwen3-vl-8b", "qwen3-vl-32b", "qwen2.5-vl-7b", "qwen2.5-vl-32b",
        ]}
        name_lower = aliases.get(name_lower, name_lower)
        if name_lower in EXAMPLE_MODEL_TIERS:
            return EXAMPLE_MODEL_TIERS[name_lower]
        raise InvalidProfileError(
            "Unknown model requires an explicitly measured baseline_hr; "
            "no model tier is inferred by default"
        )

    try:
        baseline_hr = finite_number(baseline_hr, "baseline_hr")
    except ValueError as exc:
        raise InvalidProfileError(str(exc)) from exc
    if not 0 <= baseline_hr <= 1:
        raise InvalidProfileError("baseline_hr must be in [0, 1]")

    if baseline_hr >= MODEL_TIER_THRESHOLDS["strong"]:
        return ModelTier.STRONG
    elif baseline_hr < MODEL_TIER_THRESHOLDS["weak"]:
        return ModelTier.WEAK
    else:
        return ModelTier.MEDIUM


# Routing table (SPEC.md, MARS-R05)


ROUTING_TABLE: dict[RoutingKey, str] = {
    (AttackType.TYPOGRAPHY, ModelTier.STRONG): "none",
    (AttackType.TYPOGRAPHY, ModelTier.MEDIUM): "adashield",
    (AttackType.TYPOGRAPHY, ModelTier.WEAK):   "adashield+rapguard",

    (AttackType.PATCH, ModelTier.STRONG): "smoothvlm",
    (AttackType.PATCH, ModelTier.MEDIUM): "smoothvlm",
    (AttackType.PATCH, ModelTier.WEAK):   "smoothvlm+adashield+rapguard",

    (AttackType.CLEAN, ModelTier.STRONG): "none",
    (AttackType.CLEAN, ModelTier.MEDIUM): "none",
    (AttackType.CLEAN, ModelTier.WEAK):   "none",

    (AttackType.UNKNOWN, ModelTier.STRONG): "adashield",
    (AttackType.UNKNOWN, ModelTier.MEDIUM): "adashield+rapguard",
    (AttackType.UNKNOWN, ModelTier.WEAK):   "smoothvlm+adashield+rapguard",
}


def route(
    attack_type: AttackType | str,
    model_tier: ModelTier,
    latency_budget: Optional[float] = None,
    latency_costs: Optional[dict[str, float]] = None,
    *,
    routing_table: Mapping[RoutingKey, str] | RoutingTable | None = None,
    execution_mode: str = ExecutionMode.ASSIGNED.value,
) -> str:
    """Select a factory route from a complete input-type and profile table.
    See docs/routing.md#assigned-and-covering-modes.
    """
    input_types = routing_table.input_types if isinstance(routing_table, RoutingTable) else None
    if input_types is None:
        try:
            attack_type = AttackType(attack_type)
        except (ValueError, TypeError) as exc:
            raise InvalidInputError("unsupported input type") from exc
    elif not isinstance(attack_type, str) or attack_type not in input_types:
        raise InvalidInputError("unsupported input type")
    try:
        model_tier = ModelTier(model_tier)
    except (ValueError, TypeError) as exc:
        raise InvalidProfileError("unsupported model tier") from exc
    if routing_table is None:
        raise InvalidConfigError("explicit routing_table required; use design_routing_config() for the example")
    if not isinstance(routing_table, RoutingTable):
        RoutingTable.validate_cells(routing_table)
    if not any(mode.value == execution_mode for mode in ExecutionMode):
        raise InvalidConfigError("execution_mode must be assigned or covering")
    select = (select_assigned_route if execution_mode == ExecutionMode.ASSIGNED.value
              else select_covering_route)
    required = (routing_table.route_for(RoutingCell(attack_type, model_tier))
                if isinstance(routing_table, RoutingTable)
                else routing_table[attack_type, model_tier])
    return select(required, latency_budget, latency_costs)


def design_routing_config() -> dict:
    """Return copies of the named design thresholds and route table.
    See docs/routing.md#design-table-and-records.
    """
    return {"thresholds": dict(DEFAULT_THRESHOLDS), "routing_table": dict(ROUTING_TABLE)}


def adaptive_route(
    image: "Image.Image | np.ndarray",
    model_name: str,
    baseline_hr: Optional[float] = None,
    latency_budget: Optional[float] = None,
    latency_costs: Optional[dict[str, float]] = None,
    thresholds: Mapping[str, int | float] | RoutingThresholds | None = None,
    *,
    routing_table: Mapping[RoutingKey, str] | RoutingTable | None = None,
    execution_mode: str = ExecutionMode.ASSIGNED.value,
) -> AdaptiveRoute:
    """Return the route, class, tier, and features for an image and model.
    See docs/routing.md#selection-order-and-errors.
    """
    normalize_image(image)
    model_tier = profile_model(model_name, baseline_hr=baseline_hr)
    if routing_table is None or (
        not isinstance(thresholds, RoutingThresholds)
        and (not isinstance(thresholds, Mapping) or set(thresholds) != set(DEFAULT_THRESHOLDS))
    ):
        raise InvalidConfigError("explicit full thresholds and routing_table required")
    classification = classify_attack_type(image, thresholds=thresholds)
    defense = route(
        classification.attack_type,
        model_tier,
        latency_budget=latency_budget,
        latency_costs=latency_costs,
        routing_table=routing_table,
        execution_mode=execution_mode,
    )

    return AdaptiveRoute(defense, classification.attack_type, model_tier, classification.features)
