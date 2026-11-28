"""Validated routing records shared by the policy interpreters."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from enum import Enum
from types import MappingProxyType

from mars_routing.errors import InvalidConfigError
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


@dataclass(frozen=True, slots=True)
class FeatureParams:
    gradient_threshold: int
    block_size: int

    def to_wire(self) -> dict[str, int]:
        return {"gradient_threshold": self.gradient_threshold, "block_size": self.block_size}


@dataclass(frozen=True, slots=True)
class RoutingThresholds:
    edge_threshold: int | float
    entropy_threshold: int | float
    cv_threshold: int | float
    mean_var_threshold: int | float
    clean_edge_max: int | float
    clean_cv_max: int | float
    gradient_threshold: int | float
    block_size: int

    def validate(self) -> None:
        # Keep numeric validation at classification, after image normalization.
        if type(self.block_size) is not int or self.block_size <= 0:
            raise InvalidConfigError("block_size must be a positive integer")
        for field in fields(self):
            if field.name != "block_size":
                try:
                    finite_number(getattr(self, field.name), field.name)
                except ValueError as exc:
                    raise InvalidConfigError(str(exc)) from exc


@dataclass(frozen=True, slots=True)
class RoutingTable:
    cells: Mapping[tuple[AttackType, ModelTier], str]

    def __post_init__(self) -> None:
        self.validate_cells(self.cells)
        cells = {(AttackType(attack), ModelTier(tier)): name
                 for (attack, tier), name in self.cells.items()}
        object.__setattr__(self, "cells", MappingProxyType(cells))

    @staticmethod
    def validate_cells(table: Mapping[tuple[AttackType, ModelTier], str]) -> None:
        expected = {(attack, tier) for attack in AttackType for tier in ModelTier}
        if (not isinstance(table, Mapping) or set(table) != expected
                or any(not isinstance(name, str) or name not in ROUTE_TO_DEFENSE_ID
                       for name in table.values())):
            raise InvalidConfigError("routing_table must contain all twelve cells with supported routes")

    @classmethod
    def from_wire(cls, table: Mapping[str, str]) -> RoutingTable:
        cells = {}
        for cell, name in table.items():
            attack, tier = cell.split("|")
            cells[AttackType(attack), ModelTier(tier)] = name
        return cls(cells)

    def to_wire(self) -> dict[str, str]:
        return {f"{attack.value}|{tier.value}": name for (attack, tier), name in self.cells.items()}
