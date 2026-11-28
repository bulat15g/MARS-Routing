"""Factory route names, adapter coverage, and measured-cost selection.

This module uses only the standard library and knows no routing table.
Coverage concerns adapter membership, not empirical safety or equivalence.
"""

from collections.abc import Mapping
import math
from numbers import Real

if __package__:
    from .errors import InvalidBudgetError, InvalidConfigError, InvalidInputError, InvalidProfileError
else:
    import importlib.util
    from pathlib import Path
    _spec = importlib.util.spec_from_file_location("mars_runtime_errors", Path(__file__).with_name("errors.py"))
    _errors = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_errors)
    InvalidBudgetError, InvalidConfigError = _errors.InvalidBudgetError, _errors.InvalidConfigError
    InvalidInputError, InvalidProfileError = _errors.InvalidInputError, _errors.InvalidProfileError


ROUTE_TO_DEFENSE_ID = {
    "none": "D0",
    "rapguard": "D1",
    "adashield": "D2",
    "smoothvlm": "D3",
    "adashield+rapguard": "D4",
    "smoothvlm+rapguard": "D5",
    "smoothvlm+adashield": "D6",
    "smoothvlm+adashield+rapguard": "D7",
}
ROUTE_ORDER = tuple(ROUTE_TO_DEFENSE_ID)  # D0, ..., D7: deterministic ties.
ROUTE_ADAPTERS = {
    name: frozenset() if name == "none" else frozenset(name.split("+"))
    for name in ROUTE_ORDER
}


class RoutingInfeasibleError(ValueError):
    """No admissible route meets the supplied measured budget."""


def finite_number(value: float, context: str) -> float:
    try:
        if (isinstance(value, bool) or not isinstance(value, Real)
                or not math.isfinite(value)):
            raise ValueError(f"{context} must be a finite number")
        return float(value)
    except OverflowError as exc:
        raise ValueError(f"{context} must be a finite representable number") from exc


def route_covers(candidate: str, required: str) -> bool:
    """Whether candidate contains every adapter required by the cell."""
    if candidate not in ROUTE_ADAPTERS or required not in ROUTE_ADAPTERS:
        raise ValueError("unsupported factory route")
    return ROUTE_ADAPTERS[required] <= ROUTE_ADAPTERS[candidate]


def measured_costs(
    latency_costs: Mapping[str, float], required_routes: tuple[str, ...],
) -> dict[str, float]:
    """Reject absent, negative, or non-finite measurements; never impute costs."""
    if not isinstance(latency_costs, Mapping):
        raise InvalidBudgetError("latency_costs must be a measured route mapping")
    if any(name not in ROUTE_TO_DEFENSE_ID for name in latency_costs):
        raise InvalidBudgetError("latency_costs contains an unsupported factory route")
    missing = set(required_routes) - set(latency_costs)
    if missing:
        raise InvalidBudgetError(f"latency_costs lacks measured routes: {sorted(missing)}")
    try:
        costs = {name: finite_number(value, f"cost of {name}")
                 for name, value in latency_costs.items()}
    except ValueError as exc:
        raise InvalidBudgetError(str(exc)) from exc
    if any(value < 0 for value in costs.values()):
        raise InvalidBudgetError("latency_costs must be nonnegative")
    return costs


def feasible_routes(
    candidates: tuple[str, ...], latency_budget: float | None = None,
    latency_costs: Mapping[str, float] | None = None,
) -> tuple[str, ...]:
    """Filter an explicit candidate set; costs and budget use the same units."""
    if not candidates or any(name not in ROUTE_TO_DEFENSE_ID for name in candidates):
        raise InvalidConfigError("candidates must be nonempty supported factory routes")
    if latency_budget is not None:
        try:
            latency_budget = finite_number(latency_budget, "latency_budget")
        except ValueError as exc:
            raise InvalidBudgetError(str(exc)) from exc
        if latency_budget < 0:
            raise InvalidBudgetError("latency_budget must be nonnegative")
        if latency_costs is None:
            raise InvalidBudgetError("latency_budget requires a measured latency_costs profile")
    costs = None if latency_costs is None else measured_costs(latency_costs, candidates)
    feasible = tuple(name for name in candidates
                     if latency_budget is None or costs[name] <= latency_budget)
    if not feasible:
        raise RoutingInfeasibleError("No route satisfies the measured latency_budget")
    return feasible


def select_covering_route(
    required: str, latency_budget: float | None = None,
    latency_costs: Mapping[str, float] | None = None,
) -> str:
    """Explicit opt-in minimization over routes covering the assigned adapters.

    A cost-aware call requires all eight measurements to certify minimality.
    No adapter is removed to meet a budget. Infeasibility raises before inference.
    Equal costs choose the lowest factory ID.
    """
    if required not in ROUTE_TO_DEFENSE_ID:
        raise InvalidConfigError("unsupported required route")
    if latency_costs is None and latency_budget is None:
        return required
    candidates = tuple(name for name in ROUTE_ORDER if route_covers(name, required))
    costs = None if latency_costs is None else measured_costs(latency_costs, ROUTE_ORDER)
    feasible = feasible_routes(candidates, latency_budget, costs)
    return min(feasible, key=lambda name: (costs[name], ROUTE_ORDER.index(name)))


def select_assigned_route(
    required: str, latency_budget: float | None = None,
    latency_costs: Mapping[str, float] | None = None,
) -> str:
    """Execute the assigned cell exactly; a budget only checks admissibility.

    Only the assigned route needs a measurement. Adapter inclusion implies
    neither utility dominance nor equivalence, so no substitute is searched.
    """
    feasible_routes((required,), latency_budget, latency_costs)
    return required
