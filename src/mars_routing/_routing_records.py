"""Define shared routing inputs and result records.
See docs/routing.md#design-table-and-records.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from enum import Enum
from types import MappingProxyType
from typing import Any, TypeAlias

from mars_routing.errors import InvalidConfigError
from mars_routing.helpers.validation import finite_number, has_unique_nonempty_strings
from mars_routing.route_selection import ROUTE_TO_DEFENSE_ID


class AttackType(str, Enum):
    TYPOGRAPHY = "typography"
    PATCH = "patch"
    CLEAN = "clean"
    UNKNOWN = "unknown"


def valid_input_types(names: object) -> bool:
    return (
        has_unique_nonempty_strings(names)
        and AttackType.UNKNOWN in names
        and all(name == name.strip() for name in names)
    )


class ModelTier(str, Enum):
    STRONG = "strong"
    MEDIUM = "medium"
    WEAK = "weak"


class FitScore(str, Enum):
    MACRO_F1_MINUS_ATTACK_TO_CLEAN = "macro_f1_minus_attack_to_clean"
    NEGATIVE_EXPECTED_REGRET = "negative_expected_regret"


@dataclass(frozen=True, slots=True)
class BlockVariance:
    cv: float
    mean_var: float

    def to_wire(self) -> list[float]:
        return [self.cv, self.mean_var]


@dataclass(frozen=True, slots=True)
class AttackClassification:
    attack_type: AttackType
    features: dict[str, float]

    def to_wire(self) -> list[str | dict[str, float]]:
        return [self.attack_type.value, self.features]


@dataclass(frozen=True, slots=True)
class AdaptiveRoute:
    route: str
    attack_type: AttackType
    model_tier: ModelTier
    features: dict[str, float]

    def to_wire(self) -> list[str | dict[str, float]]:
        return [self.route, self.attack_type.value, self.model_tier.value, self.features]


@dataclass(frozen=True, slots=True)
class SavedRoute:
    """Hold a route selected by a saved policy and its routing trace.
    See docs/policies.md#saved-policy-execution.
    """

    route: str
    trace: dict[str, Any]

    def to_wire(self) -> list[str | dict[str, Any]]:
        return [self.route, self.trace]


@dataclass(frozen=True, slots=True)
class FeatureParams:
    gradient_threshold: int
    block_size: int

    def to_wire(self) -> dict[str, int]:
        return {"gradient_threshold": self.gradient_threshold, "block_size": self.block_size}


@dataclass(frozen=True, slots=True)
class RoutingThresholds:
    """Hold the eight parameters of threshold classification.
    See docs/routing.md#threshold-classification.
    """

    edge_threshold: int | float
    entropy_threshold: int | float
    cv_threshold: int | float
    mean_var_threshold: int | float
    clean_edge_max: int | float
    clean_cv_max: int | float
    gradient_threshold: int | float
    block_size: int

    def validate(self) -> None:
        if type(self.block_size) is not int or self.block_size <= 0:
            raise InvalidConfigError("block_size must be a positive integer")
        for field in fields(self):
            if field.name != "block_size":
                try:
                    finite_number(getattr(self, field.name), field.name)
                except ValueError as exc:
                    raise InvalidConfigError(str(exc)) from exc


@dataclass(frozen=True, slots=True)
class RoutingCell:
    attack_type: AttackType | str
    model_tier: ModelTier


RoutingKey: TypeAlias = tuple[AttackType | str, ModelTier | str]


@dataclass(frozen=True, slots=True)
class RoutingTable:
    """Snapshot a complete table of supported factory routes.
    See docs/routing.md#design-table-and-records.
    """

    cells: Mapping[RoutingKey, str]
    input_types: Sequence[str] | None = field(default=None, kw_only=True, repr=False)
    _routes: Mapping[RoutingCell, str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.input_types is None:
            self.validate_cells(self.cells)
        else:
            self.validate_cells(self.cells, input_types=self.input_types)
            object.__setattr__(self, "input_types", tuple(self.input_types))
        # Use the underlying string value for enum keys in a declared table.
        normalize_label = AttackType if self.input_types is None else str.__str__
        cells = {
            (normalize_label(attack), ModelTier(tier)): name
            for (attack, tier), name in self.cells.items()
        }
        object.__setattr__(self, "cells", MappingProxyType(cells))
        object.__setattr__(self, "_routes", MappingProxyType({
            RoutingCell(attack, tier): name for (attack, tier), name in cells.items()
        }))

    @staticmethod
    def validate_cells(
        table: Mapping[RoutingKey, str], *, input_types: Sequence[str] | None = None,
    ) -> None:
        if input_types is not None and not valid_input_types(input_types):
            raise InvalidConfigError(
                "input_types must contain unique nonempty strings including unknown"
            )
        types = AttackType if input_types is None else input_types
        expected = {(attack, tier) for attack in types for tier in ModelTier}
        if (not isinstance(table, Mapping) or set(table) != expected
                or any(not isinstance(name, str) or name not in ROUTE_TO_DEFENSE_ID
                       for name in table.values())):
            if input_types is None:
                raise InvalidConfigError(
                    "routing_table must contain all twelve cells with supported routes"
                )
            raise InvalidConfigError(
                "routing_table must cover each declared input type and model tier with supported routes"
            )

    def route_for(self, cell: RoutingCell) -> str:
        return self._routes[cell]

    @classmethod
    def from_wire(
        cls, table: Mapping[str, str], *, input_types: Sequence[str] | None = None,
    ) -> RoutingTable:
        cells = {}
        for cell, name in table.items():
            attack, tier = cell.split("|") if input_types is None else cell.rsplit("|", 1)
            label = AttackType(attack) if input_types is None else attack
            cells[label, ModelTier(tier)] = name
        return cls(cells) if input_types is None else cls(cells, input_types=input_types)

    def to_wire(self) -> dict[str, str]:
        return {"|".join((cell.attack_type, cell.model_tier)): name
                for cell, name in self._routes.items()}
