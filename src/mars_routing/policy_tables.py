"""Pure finite-table computations for one protected model; no generation or fit.

effects[true_type][route] is the value to maximize (e.g. measured utility).
confusion[true_type][predicted_type] is P(predicted_type | true_type), not
counts and not its transpose. priors[true_type] is P(true_type). Each matrix
is rectangular with explicit cells. Probabilities must sum to one; missing
effects, priors and costs are errors. Values are inputs, not safety guarantees.
The type-marginal model equals the policy value only under the mean-independence
condition E[Y(d)|T,c(X)] = E[Y(d)|T] (or the weaker criterion in theory 1.3).
The *_rows / row_* functions instead use the paired input-by-route matrix.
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
    values, prior = marginals.values, marginals.prior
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
    """Maximize the type-marginal model independently in each prediction cell.

    Return predicted_type -> route for one model, to be placed in the desired
    profile column of a saved configuration. Candidate routes are exactly the
    columns of effects, shared by all cells. Costs must cover these candidates;
    a budget is a per-route constraint, not an average-cost allowance. Tied
    floating-point scores choose the lowest factory ID (D0–D7).
    This is R_f, not the row-level R*: mean-independence as described in the
    module docstring suffices for equality to the actual policy objective.

    If P(prediction) is zero, Bayes' posterior is undefined: use the supplied
    prior explicitly for that unreachable cell. This completes the table
    without affecting its expected value. Such a completion can change an
    adversarial value; set unreachable cells explicitly before that analysis.
    No feasible route raises ValueError.
    """
    model = _joint(effects, confusion, priors)
    values, prior = model.marginals.values, model.marginals.prior
    joint = model.probabilities
    feasible = feasible_routes(model.marginals.routes, latency_budget, latency_costs)
    table = {}
    for pred in model.predictions:
        mass = math.fsum(joint[label][pred] for label in values)
        weights = ({label: joint[label][pred] / mass for label in values}
                   if mass > 0 else prior)
        # max preserves feasible's factory-ID order in exact ties.
        table[pred] = max(feasible, key=lambda name: math.fsum(
            weights[label] * values[label][name] for label in values
        ))
    return table


def expected_policy_value(
    table: dict[str, str], effects: dict[str, dict[str, float]],
    confusion: dict[str, dict[str, float]], priors: dict[str, float],
) -> float:
    """V_f = sum_a sum_b p[a] C[b|a] effects[a][T[b]].

    This model quantity equals the policy value under mean-independence, not
    for arbitrary dependence of predictions on row outcomes within a type.
    In general the difference is the covariance correction of theory 1.2.
    """
    model = _joint(effects, confusion, priors)
    values, joint = model.marginals.values, model.probabilities
    predictions, routes = model.predictions, model.marginals.routes
    _table(table, predictions, routes)
    return math.fsum(joint[label][pred] * values[label][table[pred]]
                     for label in values for pred in predictions)


def best_constant_route(
    effects: dict[str, dict[str, float]], priors: dict[str, float], *,
    latency_budget: float | None = None,
    latency_costs: dict[str, float] | None = None,
) -> dict[str, str | float]:
    """Return {route, value} for the best feasible input-independent route."""
    return best_constant_route_record(
        effects, priors, latency_budget=latency_budget, latency_costs=latency_costs,
    ).to_wire()


@dataclass(frozen=True, slots=True)
class BestConstantRoute:
    route: str
    value: float

    def to_wire(self) -> dict[str, str | float]:
        return {"route": self.route, "value": self.value}


def best_constant_route_record(
    effects: dict[str, dict[str, float]], priors: dict[str, float], *,
    latency_budget: float | None = None,
    latency_costs: dict[str, float] | None = None,
) -> BestConstantRoute:
    """Return the best feasible input-independent route and its expected value."""
    model = _effects_and_priors(effects, priors)
    values, prior = model.values, model.prior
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
    """Expected value of a feasible-route oracle observing the true input type."""
    model = _effects_and_priors(effects, priors)
    values, prior = model.values, model.prior
    feasible = feasible_routes(model.routes, latency_budget, latency_costs)
    return math.fsum(prior[label] * max(values[label][name] for name in feasible)
                     for label in values)


def worst_case_value(
    table: dict[str, str], effects: dict[str, dict[str, float]],
    priors: dict[str, float], reachable_predictions: dict[str, list[str]],
) -> float:
    """The weaker type-level model: sum_a p[a] min_b effects[a][T[b]].

    The attacker selects a reachable prediction separately for each true type;
    priors and effects remain fixed. Reachability is supplied, not inferred
    from a confusion matrix. Empty sets are errors even for zero-prior types.
    It omits row dependence. It is an upper bound on row_worst_case_value
    when each type's set is the intersection of its rows' reachable sets;
    for a union of those sets neither ordering holds in general (theory 6.1).
    """
    model = _effects_and_priors(effects, priors)
    values, prior, routes = model.values, model.prior, model.routes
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
    """Empirical R*: maximize paired-row utility in each prediction cell (4.1).

    outcomes[i][route] and predictions[i] refer to the same input. All route
    outcomes must be present, including on zero-weight rows; no imputation is
    performed. Weights are nonnegative and normalized by their positive sum.
    Utility may be any finite real number. Candidate routes are the outcome
    columns, filtered by the supplied per-route measured budget. Equal float
    scores choose the lowest factory ID.

    prediction_types optionally includes cells with no positive-weight rows.
    Complete these cells using the global row mean; this does not affect the
    empirical average but can affect the adversarial value. Neither fitting
    nor evaluating on these rows supplies an out-of-sample guarantee.
    """
    paired = _row_outcomes(outcomes, weights)
    values, weight = paired.values, paired.weights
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
    """Weighted paired-row mean Y_i(R(c_i)); exact on supplied rows under A1."""
    paired = _row_outcomes(outcomes, weights)
    values, weight, routes = paired.values, paired.weights, paired.routes
    predictions = _row_labels(predictions, len(values), "predictions")
    if not isinstance(table, Mapping) or not table or not set(table) <= INPUT_TYPES:
        raise ValueError("table must have nonempty supported prediction keys")
    _table(table, table, routes)
    if not set(predictions) <= set(table):
        raise ValueError("table lacks observed predictions")
    return math.fsum(weight[i] * row[table[predictions[i]]] for i, row in enumerate(values))


def row_worst_case_value(table, outcomes, reachable_predictions, *, weights=None) -> float:
    """V_wc^row = weighted mean_i min_{b in A_i} Y_i(R(b)) (6.1).

    Reachability is an aligned nonempty set per input, supplied by the caller.
    Interpreting it as the actual transformed-input worst case additionally
    requires outcome preservation under those transformations (A2). Neither
    reachability nor A2 is inferred from the data by this function.
    """
    paired = _row_outcomes(outcomes, weights)
    values, weight, routes = paired.values, paired.weights, paired.routes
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
    """F(S) = weighted mean_i min_{d in S} Y_i(d), for explicit nonempty S (6.2)."""
    paired = _row_outcomes(outcomes, weights)
    available = paired.routes
    if (not isinstance(routes, (list, tuple, set, frozenset)) or not routes
            or any(not isinstance(name, str) or name not in available for name in routes)):
        raise ValueError("image routes must be nonempty and present in outcomes")
    return math.fsum(w * min(row[name] for name in routes)
                     for w, row in zip(paired.weights, paired.values))


def estimate_confusion(true_types, predictions, *, weights=None, prediction_types=None):
    """Empirical C[true][pred] = weighted conditional prediction frequency.

    True-type rows are the observed types and must have positive total weight.
    prediction_types may include unobserved columns, which then contain zero.
    Undefined zero-mass conditional rows raise rather than being imputed.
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
    """Empirical K[t][b] = p(t)*(max_d u(d,t)-u(R(b),t)) (3.1).

    p and the type-marginal means u are estimated from aligned paired rows.
    This includes the empirical prior factor, not just conditional regret.
    Together with estimate_confusion it defines the factorized model criterion
    -<C,K>; it is not the exact empirical policy loss if predictions and route
    outcomes depend on each other within a true type (theory 1.2).
    """
    paired = _row_outcomes(outcomes, weights)
    values, weight, routes = paired.values, paired.weights, paired.routes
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
        # Compute p(t)*u directly to avoid unnecessary division/multiplication.
        totals = {route: math.fsum(weight[i] * values[i][route] for i in indices) for route in routes}
        best = max(totals.values())
        result[label] = {pred: best - totals[route] for pred, route in sorted(table.items())}
    return result


def regret_score(confusion, regret) -> float:
    """Return -<C,K> for compatible conditional C and nonnegative weighted K."""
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
