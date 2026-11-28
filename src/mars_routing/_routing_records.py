"""Define shared routing inputs and result records.
See docs/routing.md#design-table-and-records.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from enum import Enum
from types import MappingProxyType
from typing import Any, TypeAlias

from mars_routing.errors import InvalidConfigError
from mars_routing.helpers.records import PositionalRecord
from mars_routing.helpers.validation import finite_number
from mars_routing.route_selection import ROUTE_TO_DEFENSE_ID


class AttackType(str, Enum):
    TYPOGRAPHY = "typography"
    PATCH = "patch"
    CLEAN = "clean"
    UNKNOWN = "unknown"


class ModelTier(str, Enum):
    STRONG = "strong"
    MEDIUM = "medium"
    WEAK = "weak"


class FitScore(str, Enum):
    MACRO_F1_MINUS_ATTACK_TO_CLEAN = "macro_f1_minus_attack_to_clean"
    NEGATIVE_EXPECTED_REGRET = "negative_expected_regret"


@dataclass(frozen=True, slots=True, eq=False)
class BlockVariance(PositionalRecord):
    cv: float
    mean_var: float


@dataclass(frozen=True, slots=True, eq=False)
class AttackClassification(PositionalRecord):
    attack_type: AttackType
    features: dict[str, float]

    @classmethod
    def from_result(
        cls, result: AttackClassification | tuple[AttackType, dict[str, float]],
    ) -> AttackClassification:
        return result if isinstance(result, cls) else cls(*result)


@dataclass(frozen=True, slots=True, eq=False)
class AdaptiveRoute(PositionalRecord):
    route: str
    attack_type: AttackType
    model_tier: ModelTier
    features: dict[str, float]


@dataclass(frozen=True, slots=True, eq=False)
class SavedRoute(PositionalRecord):
    route: str
    trace: dict[str, Any]

    @classmethod
    def from_result(cls, result: SavedRoute | tuple[str, dict[str, Any]]) -> SavedRoute:
        return result if isinstance(result, cls) else cls(*result)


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
    attack_type: AttackType
    model_tier: ModelTier


RoutingKey: TypeAlias = tuple[AttackType | str, ModelTier | str]


@dataclass(frozen=True, slots=True)
class RoutingTable:
    """Snapshot a complete table of supported factory routes.
    See docs/routing.md#design-table-and-records.
    """

    cells: Mapping[RoutingKey, str]
    _routes: Mapping[RoutingCell, str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.validate_cells(self.cells)
        cells = {(AttackType(attack), ModelTier(tier)): name
                 for (attack, tier), name in self.cells.items()}
        object.__setattr__(self, "cells", MappingProxyType(cells))
        object.__setattr__(self, "_routes", MappingProxyType({
            RoutingCell(attack, tier): name for (attack, tier), name in cells.items()
        }))

    @staticmethod
    def validate_cells(table: Mapping[RoutingKey, str]) -> None:
        expected = {(attack, tier) for attack in AttackType for tier in ModelTier}
        if (not isinstance(table, Mapping) or set(table) != expected
                or any(not isinstance(name, str) or name not in ROUTE_TO_DEFENSE_ID
                       for name in table.values())):
            raise InvalidConfigError("routing_table must contain all twelve cells with supported routes")

    def route_for(self, cell: RoutingCell) -> str:
        return self._routes[cell]

    @classmethod
    def from_wire(cls, table: Mapping[str, str]) -> RoutingTable:
        cells = {}
        for cell, name in table.items():
            attack, tier = cell.split("|")
            cells[AttackType(attack), ModelTier(tier)] = name
        return cls(cells)

    def to_wire(self) -> dict[str, str]:
        return {f"{cell.attack_type.value}|{cell.model_tier.value}": name
                for cell, name in self._routes.items()}
