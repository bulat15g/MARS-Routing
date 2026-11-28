"""Execute the saved September threshold policy, without changing defaults.

The bundled policy retains the reference thresholds and tuning results.
Its public metadata is included in the integrity digest.
Only three thresholds are marked calibrated by that file; the remaining
threshold choices and fixed feature parameters retain their original status.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import InitVar, dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

from PIL import Image

from mars_routing import routing
from mars_routing._routing_records import RoutingTable, RoutingThresholds
from mars_routing.configured_routing import ConfiguredRun
from mars_routing.defenses import build_defense_pipeline
from mars_routing.errors import InvalidConfigError, InvalidInputError, InvalidProfileError, PipelinePhaseError
from mars_routing.route_selection import ROUTE_TO_DEFENSE_ID


_PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_SERIES_POLICY = _PACKAGE_DIR / "configs" / "series_2026_09_05.json"
if not DEFAULT_SERIES_POLICY.is_file() and _PACKAGE_DIR.parent.name == "src":
    DEFAULT_SERIES_POLICY = _PACKAGE_DIR.parents[1] / "configs" / DEFAULT_SERIES_POLICY.name


@dataclass(frozen=True, slots=True)
class SeriesPolicy:
    """Validated series routing data with a snapshot of its archival wire form."""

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
    if not isinstance(policy, dict) or policy.get("schema_version") != 3:
        raise InvalidConfigError("expected a series schema-3 threshold policy")
    try:
        encoded = json.dumps({k: v for k, v in policy.items()
                              if k not in ("created_utc", "policy_sha256")},
                             sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    except (TypeError, ValueError) as exc:
        raise InvalidConfigError("invalid series JSON") from exc
    if hashlib.sha256(encoded).hexdigest() != policy.get("policy_sha256"):
        raise InvalidConfigError("series policy hash mismatch")
    thresholds = policy.get("thresholds")
    if not isinstance(thresholds, dict) or set(thresholds) != set(routing.DEFAULT_THRESHOLDS):
        raise InvalidConfigError("series policy requires all eight thresholds")
    table = policy.get("routing_table")
    cells = {f"{attack.value}|{tier.value}" for attack in routing.AttackType for tier in routing.ModelTier}
    if (not isinstance(table, dict) or set(table) != cells
            or any(not isinstance(name, str) or name not in ROUTE_TO_DEFENSE_ID
                   for name in table.values())):
        raise InvalidConfigError("series policy requires a complete supported routing table")
    return policy


def _read_series_document(path: str | Path) -> Any:
    try:
        with Path(path).open(encoding="utf-8") as stream:
            return json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise InvalidConfigError("cannot load series configuration") from exc


def load_series_policy(path: str | Path) -> dict[str, Any]:
    """Load the mutable wire document for callers inspecting or editing JSON."""
    return validate_series_policy(_read_series_document(path))


def parse_series_policy(policy: Any) -> SeriesPolicy:
    """Validate and compile a wire policy for repeated routing."""
    return SeriesPolicy(policy)


def load_series_policy_record(path: str | Path) -> SeriesPolicy:
    """Load and compile once for use with route_series and run_series."""
    return parse_series_policy(_read_series_document(path))


def route_series(image, model_tier, policy: SeriesPolicy | dict[str, Any] | None = None, *,
                 latency_budget=None, latency_costs=None):
    """Use calibrated priority thresholds and the saved design table exactly.

    model_tier is required; the archived series explicitly supplies medium.
    Input representation follows the series: PIL RGB.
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
    attack, features = routing.classify_attack_type(image, thresholds=policy.thresholds)
    name = routing.route(attack, tier, routing_table=policy.routing_table, latency_budget=latency_budget,
                         latency_costs=latency_costs, execution_mode="assigned")
    return name, {"policy_sha256": policy.policy_sha256, "model_tier": tier.value,
                  "predicted_class": attack.value, "features": features, "route": name,
                  "adapter_implementation": "measured", "execution_mode": "assigned"}


def run_series(image, text, model, model_tier, policy: SeriesPolicy | dict[str, Any] | None = None, *,
               latency_budget=None, latency_costs=None):
    """Routing plus measured adapters; model prompt_policy must be set separately.

    For archived chat templates use ModelConfig(prompt_policy='series_2026_09_05').
    This helper loads no weights and never falls back to EXAMPLE_MODEL_TIERS.
    """
    name, trace = route_series(image, model_tier, policy, latency_budget=latency_budget,
                               latency_costs=latency_costs)
    config = getattr(model, "config", None)
    if config is not None and getattr(config, "prompt_policy", None) != "series_2026_09_05":
        raise InvalidConfigError("run_series requires model prompt_policy='series_2026_09_05'")
    try:
        result = build_defense_pipeline(name, model, implementation="measured")(image, text)
    except PipelinePhaseError as exc:
        exc.result.metadata["routing"] = trace
        raise
    result.metadata["routing"] = trace
    return ConfiguredRun(route=name, trace=trace, result=result)
