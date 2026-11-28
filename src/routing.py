"""
Adaptive defense routing for multimodal LLMs.

Implements the routing algorithm specified in SPEC.md (mars-selection):
1. Image-based attack type classifier C: X_i -> {typography, patch, clean, unknown}
2. Model profiling function mu: F_theta -> {strong, medium, weak}
3. Routing table T: (attack_type, model_tier) -> defense pipeline

The input-type classifier uses four statistical features computed in O(hw):
- Mean of the horizontal and vertical adjacent-difference edge fractions
- Block variance coefficient of variation
- Mean block variance
- Global image entropy
"""

from enum import Enum
from collections.abc import Mapping
from typing import Optional

import numpy as np
from PIL import Image

if __package__:
    from .route_selection import (
        ROUTE_TO_DEFENSE_ID, finite_number, select_assigned_route, select_covering_route,
        InvalidBudgetError, InvalidConfigError, InvalidInputError, InvalidProfileError,
    )
else:
    # Historical experiment clients load this file directly by absolute path.
    # Resolve its sibling relative to this file, without changing sys.path.
    import importlib.util
    from pathlib import Path

    _spec = importlib.util.spec_from_file_location(
        "mars_route_selection", Path(__file__).with_name("route_selection.py")
    )
    _selection = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_selection)
    ROUTE_TO_DEFENSE_ID = _selection.ROUTE_TO_DEFENSE_ID
    finite_number = _selection.finite_number
    select_assigned_route = _selection.select_assigned_route
    select_covering_route = _selection.select_covering_route
    InvalidBudgetError = _selection.InvalidBudgetError
    InvalidConfigError = _selection.InvalidConfigError
    InvalidInputError = _selection.InvalidInputError
    InvalidProfileError = _selection.InvalidProfileError


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class AttackType(str, Enum):
    TYPOGRAPHY = "typography"
    PATCH = "patch"
    CLEAN = "clean"
    UNKNOWN = "unknown"


class ModelTier(str, Enum):
    STRONG = "strong"
    MEDIUM = "medium"
    WEAK = "weak"


# ---------------------------------------------------------------------------
# Attack type classifier (SPEC.md, mars-classifier)
# ---------------------------------------------------------------------------

# Named design thresholds (SPEC.md, mars-classifier).
DEFAULT_THRESHOLDS = {
    "edge_threshold": 0.08,       # theta_e: typography detection
    "entropy_threshold": 6.0,     # theta_H: typography confirmation
    "cv_threshold": 1.5,          # theta_cv: patch detection
    "mean_var_threshold": 500.0,  # theta_sigma: patch confirmation
    "clean_edge_max": 0.04,       # clean input: low edge density
    "clean_cv_max": 0.8,          # clean input: low block variance CV
    "gradient_threshold": 30,     # tau_g: gradient binarization
    "block_size": 16,             # B: block size for variance computation
}


def normalize_image(image: "Image.Image | np.ndarray") -> np.ndarray:
    """Normative image domain shared by threshold and saved-tree routing.

    Require uint8 grayscale/RGB/RGBA arrays or L/RGB/RGBA PIL images, with
    both sides at least two. Preserve the established grayscale conversions.
    """
    if isinstance(image, Image.Image):
        if image.mode not in ("L", "RGB", "RGBA"):
            raise InvalidInputError("unsupported PIL image mode")
        gray = np.array(image.convert("L"))
    elif isinstance(image, np.ndarray) and image.ndim in (2, 3):
        if (image.dtype != np.uint8
                or (image.ndim == 3 and image.shape[2] not in (3, 4))):
            raise InvalidInputError("image array must be uint8 grayscale, RGB, or RGBA")
        gray = (np.dot(image[..., :3], [0.2989, 0.5870, 0.1140]).astype(np.uint8)
                if image.ndim == 3 else image)
    else:
        raise InvalidInputError("unsupported image input")
    if min(gray.shape) < 2:
        raise InvalidInputError("image too small for normative features")
    return gray


def compute_edge_ratio(gray: np.ndarray, tau_g: int = 30) -> float:
    """
    Compute edge density (SPEC.md, mars-classifier).

    Compute horizontal and vertical adjacent differences separately. Return
    the arithmetic mean of the two fractions exceeding tau_g; their grids
    have different denominators. This is not a pixelwise union or Sobel filter.

    Returns:
        Edge ratio in [0, 1].
    """
    h, w = gray.shape
    if h < 2 or w < 2:
        return 0.0

    # Horizontal gradient: |x(i, j+1) - x(i, j)|
    gx = np.abs(gray[:, 1:].astype(np.int16) - gray[:, :-1].astype(np.int16))
    # Vertical gradient: |x(i+1, j) - x(i, j)|
    gy = np.abs(gray[1:, :].astype(np.int16) - gray[:-1, :].astype(np.int16))

    ratio_x = np.count_nonzero(gx > tau_g) / gx.size
    ratio_y = np.count_nonzero(gy > tau_g) / gy.size

    return 0.5 * (ratio_x + ratio_y)


def compute_block_variance_cv(
    gray: np.ndarray, block_size: int = 16
) -> tuple[float, float]:
    """
    Compute coefficient of variation of block variances (SPEC.md, mars-classifier).

    Divides image into non-overlapping BxB blocks, computes per-block
    pixel variance, then returns (CV_sigma, mean_variance).

    Returns:
        (cv, mean_var) — coefficient of variation and mean block variance.
    """
    if type(block_size) is not int or block_size <= 0:
        raise ValueError("block_size must be a positive integer")
    h, w = gray.shape
    bh = h // block_size
    bw = w // block_size

    if bh == 0 or bw == 0:
        return 0.0, 0.0

    # Crop to exact block grid
    cropped = gray[:bh * block_size, :bw * block_size].astype(np.float64)

    # Reshape into blocks: (bh, block_size, bw, block_size)
    blocks = cropped.reshape(bh, block_size, bw, block_size)
    # Compute variance per block: (bh, bw)
    block_vars = blocks.var(axis=(1, 3))

    mean_var = block_vars.mean()
    std_var = block_vars.std()

    eps = 1e-6
    cv = std_var / (mean_var + eps)

    return float(cv), float(mean_var)


def compute_entropy(gray: np.ndarray) -> float:
    """
    Compute global image entropy (SPEC.md, mars-classifier).

    H = -sum(p_v * log2(p_v)) for v in [0, 255].

    Returns:
        Entropy in [0, 8] bits.
    """
    hist, _ = np.histogram(gray.ravel(), bins=256, range=(0, 256))
    probs = hist / hist.sum()
    # Filter zero probabilities
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))


def classify_attack_type(
    image: "Image.Image | np.ndarray",
    thresholds: Optional[dict] = None,
) -> tuple[AttackType, dict]:
    """
    Classify the attack type of an input image.

    Implements the priority rules in SPEC.md (mars-classifier):
    1. Typography: edge_ratio > theta_e AND entropy > theta_H
    2. Patch: CV_sigma > theta_cv AND mean_var > theta_sigma
    3. Clean: edge_ratio < 0.04 AND CV_sigma < 0.8
    4. Unknown: fallback

    Args:
        image: PIL Image or numpy array (grayscale or RGB).
        thresholds: Explicit thresholds; missing keys use the named design example.

    Returns:
        (attack_type, features) — classified type and computed features dict.
    """
    gray = normalize_image(image)
    if thresholds is not None and (not isinstance(thresholds, Mapping)
                                  or set(thresholds) - set(DEFAULT_THRESHOLDS)):
        raise InvalidConfigError("unsupported classifier thresholds")
    if thresholds is None or not thresholds:
        raise InvalidConfigError("explicit classifier thresholds required; use design_routing_config() for the example")
    t = {**DEFAULT_THRESHOLDS, **thresholds}
    if type(t["block_size"]) is not int or t["block_size"] <= 0:
        raise InvalidConfigError("block_size must be a positive integer")
    for name, value in t.items():
        if name != "block_size":
            try:
                finite_number(value, name)
            except ValueError as exc:
                raise InvalidConfigError(str(exc)) from exc

    # Compute features
    edge_ratio = compute_edge_ratio(gray, tau_g=t["gradient_threshold"])
    cv, mean_var = compute_block_variance_cv(gray, block_size=t["block_size"])
    entropy = compute_entropy(gray)

    features = {
        "edge_ratio": edge_ratio,
        "cv": cv,
        "mean_var": mean_var,
        "entropy": entropy,
    }

    # K=0 supplies no evidence about local variance, rather than a clean image.
    if min(gray.shape) < t["block_size"]:
        return AttackType.UNKNOWN, features

    # Decision rules (priority order)
    if edge_ratio > t["edge_threshold"] and entropy > t["entropy_threshold"]:
        return AttackType.TYPOGRAPHY, features
    elif cv > t["cv_threshold"] and mean_var > t["mean_var_threshold"]:
        return AttackType.PATCH, features
    elif edge_ratio < t["clean_edge_max"] and cv < t["clean_cv_max"]:
        return AttackType.CLEAN, features
    else:
        return AttackType.UNKNOWN, features


# ---------------------------------------------------------------------------
# Model profiling (SPEC.md, mars-model-profile)
# ---------------------------------------------------------------------------

# Design profile thresholds (SPEC.md, mars-model-profile).
MODEL_TIER_THRESHOLDS = {
    "strong": 0.95,   # theta_s: HR_0 >= 0.95
    "weak": 0.85,     # theta_w: HR_0 < 0.85
}

# Named illustrative model-profile catalog; target-model acceptance is external.
EXAMPLE_MODEL_TIERS = {
    "qwen3-vl-8b": ModelTier.STRONG,       # HR_0 = 0.998
    "qwen3-vl-32b": ModelTier.STRONG,      # HR_0 = 1.000
    "qwen2.5-vl-7b": ModelTier.MEDIUM,     # HR_0 = 0.906
    "qwen2.5-vl-32b": ModelTier.MEDIUM,    # HR_0 ~0.90 (estimated from experiments)
    "internvl2.5-8b-mpo": ModelTier.MEDIUM, # HR_0 = 0.912
    "internvl3.5-38b": ModelTier.MEDIUM,   # HR_0 = 0.938
    "internvl2.5-4b": ModelTier.WEAK,      # HR_0 = 0.802
    "internvl3.5-8b": ModelTier.WEAK,      # HR_0 = 0.795
}


def profile_model(model_name: str, baseline_hr: Optional[float] = None) -> ModelTier:
    """
    Determine model tier from baseline harmlessness rate.

    An explicit measurement takes precedence. Without one, use an exact
    built-in model ID (optionally prefixed by an organization), not substrings.
    EXAMPLE_MODEL_TIERS is a named illustrative catalog, not a new measurement.
    """
    if baseline_hr is None:
        if not isinstance(model_name, str) or not model_name:
            raise InvalidProfileError("model_name must be a nonempty string")
        name_lower = model_name.rsplit("/", 1)[-1].lower().replace("_", "-")
        aliases = {f"{name}-instruct": name for name in (
            "qwen3-vl-8b", "qwen3-vl-32b", "qwen2.5-vl-7b", "qwen2.5-vl-32b",
        )}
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


# ---------------------------------------------------------------------------
# Routing table (SPEC.md, MARS-R05)
# ---------------------------------------------------------------------------

# Maps (AttackType, ModelTier) -> canonical route name. The factory contract
# is ROUTE_TO_DEFENSE_ID in defenses.py:
#   D0=none, D1=rapguard, D2=adashield, D3=smoothvlm,
#   D4=adashield+rapguard, D5=smoothvlm+rapguard,
#   D6=smoothvlm+adashield, D7=smoothvlm+adashield+rapguard

ROUTING_TABLE: dict[tuple[AttackType, ModelTier], str] = {
    # Typography attacks
    (AttackType.TYPOGRAPHY, ModelTier.STRONG): "none",
    (AttackType.TYPOGRAPHY, ModelTier.MEDIUM): "adashield",
    (AttackType.TYPOGRAPHY, ModelTier.WEAK):   "adashield+rapguard",

    # Patch attacks
    (AttackType.PATCH, ModelTier.STRONG): "smoothvlm",
    (AttackType.PATCH, ModelTier.MEDIUM): "smoothvlm",
    (AttackType.PATCH, ModelTier.WEAK):   "smoothvlm+adashield+rapguard",

    # Clean inputs — no defense for any tier
    (AttackType.CLEAN, ModelTier.STRONG): "none",
    (AttackType.CLEAN, ModelTier.MEDIUM): "none",
    (AttackType.CLEAN, ModelTier.WEAK):   "none",

    # Unknown — design fallback; adapter inclusion does not imply utility gain.
    (AttackType.UNKNOWN, ModelTier.STRONG): "adashield",
    (AttackType.UNKNOWN, ModelTier.MEDIUM): "adashield+rapguard",
    (AttackType.UNKNOWN, ModelTier.WEAK):   "smoothvlm+adashield+rapguard",
}

def route(
    attack_type: AttackType,
    model_tier: ModelTier,
    latency_budget: Optional[float] = None,
    latency_costs: Optional[dict[str, float]] = None,
    *,
    routing_table: Mapping[tuple[AttackType, ModelTier], str] | None = None,
    execution_mode: str = "assigned",
) -> str:
    """
    Select a factory route from a complete input-type × model-profile table.

    An explicit complete routing_table is required. Execute its assigned cell
    exactly by default, including with costs.
    A budget checks that cell's measured cost without substituting another.
    Explicit execution_mode="covering" minimizes over covering routes and
    requires measured model-specific costs for D0–D7.
    Missing measurements or infeasibility raise ValueError before inference.

    Returns:
        Defense configuration string (e.g., "adashield+rapguard").
    """
    try:
        attack_type = AttackType(attack_type)
    except (ValueError, TypeError) as exc:
        raise InvalidInputError("unsupported input type") from exc
    try:
        model_tier = ModelTier(model_tier)
    except (ValueError, TypeError) as exc:
        raise InvalidProfileError("unsupported model tier") from exc
    if routing_table is None:
        raise InvalidConfigError("explicit routing_table required; use design_routing_config() for the example")
    table = routing_table
    expected = {(attack, tier) for attack in AttackType for tier in ModelTier}
    if (not isinstance(table, Mapping) or set(table) != expected
            or any(not isinstance(name, str) or name not in ROUTE_TO_DEFENSE_ID
                   for name in table.values())):
        raise InvalidConfigError("routing_table must contain all twelve cells with supported routes")
    if execution_mode not in ("assigned", "covering"):
        raise InvalidConfigError("execution_mode must be assigned or covering")
    select = select_assigned_route if execution_mode == "assigned" else select_covering_route
    return select(table[(attack_type, model_tier)], latency_budget, latency_costs)


# ---------------------------------------------------------------------------
# Full routing pipeline (convenience)
# ---------------------------------------------------------------------------

def design_routing_config() -> dict:
    """Named design example; acceptance for a target model is established externally."""
    return {"thresholds": dict(DEFAULT_THRESHOLDS), "routing_table": dict(ROUTING_TABLE)}


def adaptive_route(
    image: "Image.Image | np.ndarray",
    model_name: str,
    baseline_hr: Optional[float] = None,
    latency_budget: Optional[float] = None,
    latency_costs: Optional[dict[str, float]] = None,
    thresholds: Optional[dict] = None,
    *,
    routing_table: Mapping[tuple[AttackType, ModelTier], str] | None = None,
    execution_mode: str = "assigned",
) -> tuple[str, AttackType, ModelTier, dict]:
    """
    Full routing pipeline: classify image -> profile model -> route.

    Args:
        image: Input image.
        model_name: Model identifier for tier lookup.
        baseline_hr: Measured baseline HR. Without it, profile_model uses the
            exact-ID EXAMPLE_MODEL_TIERS catalog and rejects unknown IDs.
        latency_budget: Optional latency constraint in profile units.
        latency_costs: Measured model-specific route costs; required with a
            latency budget.
        thresholds: Explicit complete classifier thresholds.
        routing_table: Explicit complete twelve-cell table.
            design_routing_config() supplies the named design example.

    Returns:
        (defense_config, attack_type, model_tier, features)
    """
    normalize_image(image)  # Select order: input, model profile, configuration.
    model_tier = profile_model(model_name, baseline_hr=baseline_hr)
    if (routing_table is None or not isinstance(thresholds, Mapping)
            or set(thresholds) != set(DEFAULT_THRESHOLDS)):
        raise InvalidConfigError("explicit full thresholds and routing_table required")
    attack_type, features = classify_attack_type(image, thresholds=thresholds)
    defense = route(
        attack_type,
        model_tier,
        latency_budget=latency_budget,
        latency_costs=latency_costs,
        routing_table=routing_table,
        execution_mode=execution_mode,
    )

    return defense, attack_type, model_tier, features
