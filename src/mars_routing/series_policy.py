"""Execute the saved September threshold policy.
See docs/policies.md#archived-series.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import InitVar, dataclass, field
from json import JSONDecodeError
from pathlib import Path
from types import MappingProxyType
from typing import Any

from PIL import Image

from mars_routing import routing
from mars_routing._routing_records import AttackClassification, RoutingTable, RoutingThresholds, SavedRoute
from mars_routing.configured_routing import ConfiguredRun
from mars_routing.defenses import build_defense_pipeline
from mars_routing.errors import InvalidConfigError, InvalidInputError, InvalidProfileError, PipelinePhaseError
from mars_routing.helpers.hashing import sha256_hex
from mars_routing.helpers.json_io import encode_json, read_json
from mars_routing.helpers.paths import bundled_config_path
from mars_routing.helpers.validation import has_exact_keys
from mars_routing.route_selection import ExecutionMode, ROUTE_TO_DEFENSE_ID


DEFAULT_SERIES_POLICY = bundled_config_path(__file__, "series_2026_09_05.json")


@dataclass(frozen=True, slots=True)
class SeriesPolicy:
    """Snapshot validated series thresholds, routes, and archival JSON.
    See docs/policies.md#archived-series.
    """

    document: InitVar[Any]
    policy_sha256: str = field(init=False)
    thresholds: RoutingThresholds = field(init=False)
    routing_table: RoutingTable = field(init=False)
    _wire: Mapping[str, Any] = field(init=False, repr=False, compare=False)

    def __post_init__(self, document: Any) -> None:
        try:
            snapshot = deepcopy(document)
        except (TypeError, ValueError) as exc:
            raise InvalidConfigError("invalid series JSON") from exc
        wire = validate_series_policy(snapshot)
        thresholds = RoutingThresholds(**wire["thresholds"])
        thresholds.validate()
        object.__setattr__(self, "policy_sha256", wire["policy_sha256"])
        object.__setattr__(self, "thresholds", thresholds)
        object.__setattr__(self, "routing_table", RoutingTable.from_wire(wire["routing_table"]))
        object.__setattr__(self, "_wire", MappingProxyType(wire))

    def to_wire(self) -> dict[str, Any]:
        return deepcopy(dict(self._wire))


def validate_series_policy(policy: Any) -> dict[str, Any]:
    """Check the series digest and threshold and routing table keys.
    See docs/policies.md#archived-series.
    """
    if not isinstance(policy, dict) or policy.get("schema_version") != 3:
        raise InvalidConfigError("expected a series schema-3 threshold policy")
    try:
        encoded = encode_json(
            {k: v for k, v in policy.items() if k not in {"created_utc", "policy_sha256"}},
            sort_keys=True, ensure_ascii=False, allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise InvalidConfigError("invalid series JSON") from exc
    if sha256_hex(encoded) != policy.get("policy_sha256"):
        raise InvalidConfigError("series policy hash mismatch")
    thresholds = policy.get("thresholds")
    if not has_exact_keys(thresholds, set(routing.DEFAULT_THRESHOLDS)):
        raise InvalidConfigError("series policy requires all eight thresholds")
    table = policy.get("routing_table")
    cells = {f"{attack.value}|{tier.value}" for attack in routing.AttackType for tier in routing.ModelTier}
    if (not has_exact_keys(table, cells)
            or any(not isinstance(name, str) or name not in ROUTE_TO_DEFENSE_ID
                   for name in table.values())):
        raise InvalidConfigError("series policy requires a complete supported routing table")
    return policy


def _read_series_document(path: str | Path) -> Any:
    try:
        return read_json(path, encoding="utf-8")
    except (OSError, JSONDecodeError) as exc:
        raise InvalidConfigError("cannot load series configuration") from exc


def load_series_policy(path: str | Path) -> dict[str, Any]:
    """Load a validated, mutable series document.
    See docs/policies.md#archived-series.
    """
    return validate_series_policy(_read_series_document(path))


def parse_series_policy(policy: Any) -> SeriesPolicy:
    """Validate and compile a series document for repeated routing.
    See docs/policies.md#archived-series.
    """
    return SeriesPolicy(policy)


def load_series_policy_record(path: str | Path) -> SeriesPolicy:
    """Load and compile a series configuration from a file.
    See docs/policies.md#archived-series.
    """
    return parse_series_policy(_read_series_document(path))


def route_series(image, model_tier, policy: SeriesPolicy | dict[str, Any] | None = None, *,
                 latency_budget=None, latency_costs=None) -> SavedRoute:
    """Route a decoded RGB image with the saved thresholds and table.
    See docs/policies.md#archived-series.
    """
    if policy is None:
        raise InvalidConfigError("explicit series policy required; call load_series_policy(path)")
    if not isinstance(policy, SeriesPolicy):
        policy = parse_series_policy(policy)
    if not isinstance(image, Image.Image) or image.mode != "RGB":
        raise InvalidInputError("series routing requires a decoded PIL RGB image")
    try:
        tier = routing.ModelTier(model_tier)
    except (ValueError, TypeError) as exc:
        raise InvalidProfileError("invalid series model tier") from exc
    classification = AttackClassification.from_result(
        routing.classify_attack_type(image, thresholds=policy.thresholds)
    )
    name = routing.route(
        classification.attack_type, tier, routing_table=policy.routing_table,
        latency_budget=latency_budget, latency_costs=latency_costs,
        execution_mode=ExecutionMode.ASSIGNED.value,
    )
    return SavedRoute(name, {
        "policy_sha256": policy.policy_sha256, "model_tier": tier.value,
        "predicted_class": classification.attack_type.value,
        "features": classification.features, "route": name,
        "adapter_implementation": "measured", "execution_mode": ExecutionMode.ASSIGNED.value,
    })


def run_series(image, text, model, model_tier, policy: SeriesPolicy | dict[str, Any] | None = None, *,
               latency_budget=None, latency_costs=None):
    """Route and execute with measured adapters using the supplied model.
    See docs/policies.md#archived-series.
    """
    selection = SavedRoute.from_result(route_series(
        image, model_tier, policy, latency_budget=latency_budget, latency_costs=latency_costs,
    ))
    config = getattr(model, "config", None)
    if config is not None and getattr(config, "prompt_policy", None) != "series_2026_09_05":
        raise InvalidConfigError("run_series requires model prompt_policy='series_2026_09_05'")
    try:
        result = build_defense_pipeline(selection.route, model, implementation="measured")(image, text)
    except PipelinePhaseError as exc:
        exc.result.metadata["routing"] = selection.trace
        raise
    result.metadata["routing"] = selection.trace
    return ConfiguredRun(route=selection.route, trace=selection.trace, result=result)
