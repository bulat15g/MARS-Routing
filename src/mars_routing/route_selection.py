"""Define factory routes, adapter coverage, and measured-cost selection.
See docs/routing.md#assigned-and-covering-modes.
"""

from collections.abc import Mapping
from enum import Enum

from mars_routing.errors import InvalidBudgetError, InvalidConfigError, InvalidInputError, InvalidProfileError
from mars_routing.helpers.validation import finite_number as finite_number


class ExecutionMode(str, Enum):
    ASSIGNED = "assigned"
    COVERING = "covering"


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
ROUTE_ORDER = tuple(ROUTE_TO_DEFENSE_ID)
ROUTE_ADAPTERS = {
    name: frozenset() if name == "none" else frozenset(name.split("+"))
    for name in ROUTE_ORDER
}


class RoutingInfeasibleError(ValueError):
    """Report that no admissible route meets the measured budget.
    See docs/routing.md#assigned-and-covering-modes.
    """


def route_covers(candidate: str, required: str) -> bool:
    """Check whether the candidate contains every required adapter.
    See docs/routing.md#assigned-and-covering-modes.
    """
    if candidate not in ROUTE_ADAPTERS or required not in ROUTE_ADAPTERS:
        raise ValueError("unsupported factory route")
    return ROUTE_ADAPTERS[required] <= ROUTE_ADAPTERS[candidate]


def measured_costs(
    latency_costs: Mapping[str, float], required_routes: tuple[str, ...],
) -> dict[str, float]:
    """Validate a measured cost profile for the required routes.
    See docs/routing.md#assigned-and-covering-modes.
    """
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
    """Filter explicit candidates by a measured route budget.
    See docs/routing.md#assigned-and-covering-modes.
    """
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
    """Select a minimum-cost covering route when costs are supplied.
    See docs/routing.md#assigned-and-covering-modes.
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
    """Check and return the assigned route.
    See docs/routing.md#assigned-and-covering-modes.
    """
    feasible_routes((required,), latency_budget, latency_costs)
    return required
