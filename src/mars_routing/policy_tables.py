"""Compute finite-table values for one protected model.
See docs/policies.md#factored-evaluation.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math

from mars_routing._routing_records import AttackType
from mars_routing.helpers.validation import finite_number
from mars_routing.helpers.validation import sequence_items as _sequence
from mars_routing.route_selection import ROUTE_ORDER, feasible_routes


INPUT_TYPES = frozenset(attack.value for attack in AttackType)


@dataclass(frozen=True, slots=True)
class _TypeMarginals:
    values: Mapping[str, Mapping[str, float]]
    prior: Mapping[str, float]
    routes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _JointMass:
    marginals: _TypeMarginals
    predictions: tuple[str, ...]
    probabilities: Mapping[str, Mapping[str, float]]


@dataclass(frozen=True, slots=True)
class _PairedOutcomes:
    values: Sequence[Mapping[str, float]]
    weights: Sequence[float]
    routes: tuple[str, ...]


def _distribution(values: Mapping[str, float], keys: set[str], context: str) -> dict[str, float]:
    if not isinstance(values, Mapping) or set(values) != keys:
        raise ValueError(f"{context} has missing or unexpected labels")
    result = {key: finite_number(values[key], context) for key in sorted(keys)}
    if (any(value < 0 or value > 1 for value in result.values())
            or not math.isclose(math.fsum(result.values()), 1.0, rel_tol=0, abs_tol=1e-12)):
        raise ValueError(f"{context} must be a probability distribution")
    return result


def _effects_and_priors(effects, priors) -> _TypeMarginals:
    if not isinstance(effects, Mapping) or not effects or not set(effects) <= INPUT_TYPES:
        raise ValueError("effects must have nonempty supported true-type rows")
    true_types = sorted(effects)
    first = effects[true_types[0]]
    if not isinstance(first, Mapping) or not first or not set(first) <= set(ROUTE_ORDER):
        raise ValueError("effects must have nonempty supported route columns")
    routes = tuple(name for name in ROUTE_ORDER if name in first)
    values = {}
    for label in true_types:
        row = effects[label]
        if not isinstance(row, Mapping) or set(row) != set(routes):
            raise ValueError("effects must be rectangular, with no missing values")
        values[label] = {name: finite_number(row[name], "effect") for name in routes}
    return _TypeMarginals(values, _distribution(priors, set(true_types), "priors"), routes)


def _joint(effects, confusion, priors) -> _JointMass:
    marginals = _effects_and_priors(effects, priors)
    values = marginals.values
    prior = marginals.prior
    if not isinstance(confusion, Mapping) or set(confusion) != set(values):
        raise ValueError("confusion true-type rows must match effects")
    first = confusion[next(iter(values))]
    if not isinstance(first, Mapping) or not first or not set(first) <= INPUT_TYPES:
        raise ValueError("confusion must have nonempty supported prediction columns")
    predictions = tuple(sorted(first))
    matrix = {label: _distribution(confusion[label], set(predictions), "confusion row")
              for label in values}
    joint = {label: {pred: prior[label] * matrix[label][pred] for pred in predictions}
             for label in values}
    return _JointMass(marginals, predictions, joint)


def _table(table, predictions, routes):
    if (not isinstance(table, Mapping) or set(table) != set(predictions)
            or any(not isinstance(name, str) or name not in routes for name in table.values())):
        raise ValueError("table must assign an available effect route to every prediction")


def build_routing_table(
    effects: dict[str, dict[str, float]],
    confusion: dict[str, dict[str, float]],
    priors: dict[str, float],
    *,
    latency_budget: float | None = None,
    latency_costs: dict[str, float] | None = None,
) -> dict[str, str]:
    """Maximize factored utility independently for each prediction.
    See docs/policies.md#factored-evaluation.
    """
    model = _joint(effects, confusion, priors)
    values = model.marginals.values
    prior = model.marginals.prior
    joint = model.probabilities
    feasible = feasible_routes(model.marginals.routes, latency_budget, latency_costs)
    table = {}
    for pred in model.predictions:
        mass = math.fsum(joint[label][pred] for label in values)
        weights = ({label: joint[label][pred] / mass for label in values}
                   if mass > 0 else prior)
        table[pred] = max(feasible, key=lambda name: math.fsum(
            weights[label] * values[label][name] for label in values
        ))
    return table


def expected_policy_value(
    table: dict[str, str], effects: dict[str, dict[str, float]],
    confusion: dict[str, dict[str, float]], priors: dict[str, float],
) -> float:
    """Return the table value under the true-type marginal model.
    See docs/policies.md#factored-evaluation.
    """
    model = _joint(effects, confusion, priors)
    values = model.marginals.values
    joint = model.probabilities
    predictions = model.predictions
    routes = model.marginals.routes
    _table(table, predictions, routes)
    return math.fsum(joint[label][pred] * values[label][table[pred]]
                     for label in values for pred in predictions)


def best_constant_route(
    effects: dict[str, dict[str, float]], priors: dict[str, float], *,
    latency_budget: float | None = None,
    latency_costs: dict[str, float] | None = None,
) -> dict[str, str | float]:
    """JSON-shaped form; new code uses `best_constant_route_record`.
    See docs/policies.md#factored-evaluation.
    """
    return best_constant_route_record(
        effects, priors, latency_budget=latency_budget, latency_costs=latency_costs,
    ).to_wire()


@dataclass(frozen=True, slots=True)
class BestConstantRoute:
    """Hold the best feasible constant route and its expected value.
    See docs/policies.md#factored-evaluation.
    """

    route: str
    value: float

    def to_wire(self) -> dict[str, str | float]:
        return {"route": self.route, "value": self.value}


def best_constant_route_record(
    effects: dict[str, dict[str, float]], priors: dict[str, float], *,
    latency_budget: float | None = None,
    latency_costs: dict[str, float] | None = None,
) -> BestConstantRoute:
    """Return the best feasible constant route and its value as a record.
    See docs/policies.md#factored-evaluation.
    """
    model = _effects_and_priors(effects, priors)
    values = model.values
    prior = model.prior
    feasible = feasible_routes(model.routes, latency_budget, latency_costs)
    scores = {name: math.fsum(prior[label] * values[label][name] for label in values)
              for name in feasible}
    name = max(feasible, key=scores.__getitem__)
    return BestConstantRoute(name, scores[name])


def oracle_value(
    effects: dict[str, dict[str, float]], priors: dict[str, float], *,
    latency_budget: float | None = None,
    latency_costs: dict[str, float] | None = None,
) -> float:
    """Return the value of an oracle selecting routes by true input type.
    See docs/policies.md#factored-evaluation.
    """
    model = _effects_and_priors(effects, priors)
    values = model.values
    prior = model.prior
    feasible = feasible_routes(model.routes, latency_budget, latency_costs)
    return math.fsum(prior[label] * max(values[label][name] for name in feasible)
                     for label in values)


def worst_case_value(
    table: dict[str, str], effects: dict[str, dict[str, float]],
    priors: dict[str, float], reachable_predictions: dict[str, list[str]],
) -> float:
    """Compute worst-case value over reachable predictions by true type.
    See docs/policies.md#reachability-and-worst-case-value.
    """
    model = _effects_and_priors(effects, priors)
    values = model.values
    prior = model.prior
    routes = model.routes
    if not isinstance(table, Mapping) or not table or not set(table) <= INPUT_TYPES:
        raise ValueError("table must have nonempty supported prediction keys")
    _table(table, table, routes)
    if (not isinstance(reachable_predictions, Mapping)
            or set(reachable_predictions) != set(values)):
        raise ValueError("reachability rows must match true types")
    minima = {}
    for label in values:
        predictions = reachable_predictions[label]
        if (not isinstance(predictions, (list, tuple, set, frozenset)) or not predictions
                or any(not isinstance(pred, str) or pred not in table for pred in predictions)):
            raise ValueError("reachable predictions must be nonempty and present in the table")
        minima[label] = min(values[label][table[pred]] for pred in predictions)
    return math.fsum(prior[label] * minima[label] for label in values)


def _row_weights(length, weights):
    if not length:
        raise ValueError("paired rows must be nonempty")
    raw = [1.0] * length if weights is None else _sequence(weights, "weights")
    if len(raw) != length:
        raise ValueError("weights must align with rows")
    raw = [finite_number(value, "row weight") for value in raw]
    try:
        total = math.fsum(raw)
    except OverflowError as error:
        raise ValueError("row weights must have a finite positive sum") from error
    if any(value < 0 for value in raw) or total <= 0 or not math.isfinite(total):
        raise ValueError("row weights must be nonnegative with finite positive sum")
    return [value / total for value in raw]


def _row_outcomes(outcomes, weights) -> _PairedOutcomes:
    rows = _sequence(outcomes, "outcomes")
    normalized = _row_weights(len(rows), weights)
    first = rows[0]
    if (not isinstance(first, Mapping) or not first
            or not set(first) <= set(ROUTE_ORDER)):
        raise ValueError("outcomes must have nonempty supported route columns")
    routes = tuple(name for name in ROUTE_ORDER if name in first)
    values = []
    for row in rows:
        if not isinstance(row, Mapping) or set(row) != set(routes):
            raise ValueError("outcomes must be rectangular, with no missing values")
        values.append({name: finite_number(row[name], "row outcome") for name in routes})
    return _PairedOutcomes(values, normalized, routes)


def _row_labels(labels, length, context):
    labels = _sequence(labels, context)
    if len(labels) != length or any(not isinstance(label, str) or label not in INPUT_TYPES
                                    for label in labels):
        raise ValueError(f"{context} must align with rows and use supported labels")
    return labels


def _prediction_types(predictions, prediction_types):
    if prediction_types is None:
        return sorted(set(predictions))
    labels = _sequence(prediction_types, "prediction_types")
    if (not labels
            or any(not isinstance(label, str) or label not in INPUT_TYPES for label in labels)
            or len(set(labels)) != len(labels)
            or not set(predictions) <= set(labels)):
        raise ValueError("prediction_types must be distinct supported labels covering predictions")
    return sorted(labels)


def build_routing_table_rows(
    outcomes, predictions, *, weights=None, prediction_types=None,
    latency_budget=None, latency_costs=None,
) -> dict[str, str]:
    """Maximize paired-row utility independently for each prediction.
    See docs/policies.md#paired-evaluation.
    """
    paired = _row_outcomes(outcomes, weights)
    values = paired.values
    weight = paired.weights
    predictions = _row_labels(predictions, len(values), "predictions")
    cells = _prediction_types(predictions, prediction_types)
    feasible = feasible_routes(paired.routes, latency_budget, latency_costs)
    table = {}
    for pred in cells:
        indices = [i for i, label in enumerate(predictions) if label == pred and weight[i] > 0]
        if not indices:
            indices = list(range(len(values)))
        table[pred] = max(feasible, key=lambda route: math.fsum(
            weight[i] * values[i][route] for i in indices
        ))
    return table


def row_policy_value(table, outcomes, predictions, *, weights=None) -> float:
    """Return the weighted value of the table on aligned paired rows.
    See docs/policies.md#paired-evaluation.
    """
    paired = _row_outcomes(outcomes, weights)
    values = paired.values
    weight = paired.weights
    routes = paired.routes
    predictions = _row_labels(predictions, len(values), "predictions")
    if not isinstance(table, Mapping) or not table or not set(table) <= INPUT_TYPES:
        raise ValueError("table must have nonempty supported prediction keys")
    _table(table, table, routes)
    if not set(predictions) <= set(table):
        raise ValueError("table lacks observed predictions")
    return math.fsum(weight[i] * row[table[predictions[i]]] for i, row in enumerate(values))


def row_worst_case_value(table, outcomes, reachable_predictions, *, weights=None) -> float:
    """Minimize each row's utility over its reachable predictions.
    See docs/policies.md#reachability-and-worst-case-value.
    """
    paired = _row_outcomes(outcomes, weights)
    values = paired.values
    weight = paired.weights
    routes = paired.routes
    if not isinstance(table, Mapping) or not table or not set(table) <= INPUT_TYPES:
        raise ValueError("table must have nonempty supported prediction keys")
    _table(table, table, routes)
    reachable = _sequence(reachable_predictions, "reachable_predictions")
    if len(reachable) != len(values):
        raise ValueError("reachable_predictions must align with rows")
    minima = []
    for row, cells in zip(values, reachable):
        if (not isinstance(cells, (list, tuple, set, frozenset)) or not cells
                or any(not isinstance(label, str) or label not in table for label in cells)):
            raise ValueError("reachable predictions must be nonempty and present in the table")
        minima.append(min(row[table[label]] for label in cells))
    return math.fsum(w * value for w, value in zip(weight, minima))


def row_image_value(outcomes, routes, *, weights=None) -> float:
    """Average the row minima over an explicit set of routes.
    See docs/policies.md#reachability-and-worst-case-value.
    """
    paired = _row_outcomes(outcomes, weights)
    available = paired.routes
    if (not isinstance(routes, (list, tuple, set, frozenset)) or not routes
            or any(not isinstance(name, str) or name not in available for name in routes)):
        raise ValueError("image routes must be nonempty and present in outcomes")
    return math.fsum(w * min(row[name] for name in routes)
                     for w, row in zip(paired.weights, paired.values))


def estimate_confusion(true_types, predictions, *, weights=None, prediction_types=None):
    """Estimate conditional prediction frequencies from weighted rows.
    See docs/policies.md#confusion-and-regret.
    """
    true_types = _sequence(true_types, "true_types")
    weight = _row_weights(len(true_types), weights)
    true_types = _row_labels(true_types, len(weight), "true_types")
    predictions = _row_labels(predictions, len(weight), "predictions")
    cells = _prediction_types(predictions, prediction_types)
    result = {}
    for label in sorted(set(true_types)):
        indices = [i for i, true in enumerate(true_types) if true == label]
        mass = math.fsum(weight[i] for i in indices)
        if mass <= 0:
            raise ValueError("each observed true type must have positive total weight")
        result[label] = {pred: math.fsum(weight[i] for i in indices if predictions[i] == pred) / mass
                         for pred in cells}
    return result


def estimate_regret_matrix(table, outcomes, true_types, *, weights=None):
    """Estimate prior-weighted marginal regret from paired rows.
    See docs/policies.md#confusion-and-regret.
    """
    paired = _row_outcomes(outcomes, weights)
    values = paired.values
    weight = paired.weights
    routes = paired.routes
    true_types = _row_labels(true_types, len(values), "true_types")
    if not isinstance(table, Mapping) or not table or not set(table) <= INPUT_TYPES:
        raise ValueError("table must have nonempty supported prediction keys")
    _table(table, table, routes)
    result = {}
    for label in sorted(set(true_types)):
        indices = [i for i, true in enumerate(true_types) if true == label]
        mass = math.fsum(weight[i] for i in indices)
        if mass <= 0:
            raise ValueError("each observed true type must have positive total weight")
        totals = {route: math.fsum(weight[i] * values[i][route] for i in indices) for route in routes}
        best = max(totals.values())
        result[label] = {pred: best - totals[route] for pred, route in sorted(table.items())}
    return result


def regret_score(confusion, regret) -> float:
    """Score a conditional confusion matrix against weighted regret.
    See docs/policies.md#confusion-and-regret.
    """
    if (not isinstance(confusion, Mapping) or not confusion
            or not isinstance(regret, Mapping) or set(confusion) != set(regret)):
        raise ValueError("confusion and regret true-type rows must match and be nonempty")
    first = confusion[next(iter(confusion))]
    if not isinstance(first, Mapping) or not first or not set(first) <= INPUT_TYPES:
        raise ValueError("confusion must have nonempty supported prediction columns")
    cells = set(first)
    terms = []
    for label in confusion:
        if label not in INPUT_TYPES:
            raise ValueError("unsupported true type")
        row = _distribution(confusion[label], cells, "confusion row")
        if not isinstance(regret[label], Mapping) or set(regret[label]) != cells:
            raise ValueError("regret prediction columns must match confusion")
        for pred in cells:
            value = finite_number(regret[label][pred], "regret")
            if value < 0:
                raise ValueError("regret must be nonnegative")
            terms.append(row[pred] * value)
    return -math.fsum(terms)
