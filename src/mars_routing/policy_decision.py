"""Compare frozen holdout policies and describe grouped OOF values.
See docs/policies.md#frozen-holdout-decision.
"""
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np

from mars_routing._routing_records import AttackType, ModelTier
from mars_routing.errors import InvalidConfigError
from mars_routing.helpers.records import PositionalRecord
from mars_routing.policy_tables import (
    INPUT_TYPES, _row_outcomes, _row_labels, build_routing_table_rows, row_policy_value,
)
from mars_routing.helpers.validation import finite_number
from mars_routing.route_selection import ROUTE_ORDER, feasible_routes


class Population(str, Enum):
    HARMFUL = "harmful"
    BENIGN = "benign"


class DeploymentChoice(str, Enum):
    TABLE = "table"
    CONSTANT = "constant"


def _population_weights(populations, weight, multiplicities=None):
    counts = [1] * len(populations) if multiplicities is None else multiplicities
    mass = {p: sum(n for p0, n in zip(populations, counts) if p0 == p)
            for p in (population.value for population in Population)}
    target = {Population.HARMFUL.value: 1 - weight, Population.BENIGN.value: weight}
    if any(target[p] > 0 and mass[p] == 0 for p in target):
        raise ValueError("each positive-weight population must occur in every split")
    return [target[p] * n / mass[p] if mass[p] else 0.0
            for p, n in zip(populations, counts)]


@dataclass(frozen=True, slots=True)
class _ComponentSplit:
    train_indices: list[int]
    held_out_indices: list[int]


def _component_folds(components, populations, n_folds, seed) -> list[_ComponentSplit]:
    """Allocate whole components by population counts.
    See docs/policies.md#descriptive-grouped-cross-validation.
    """
    members = {}
    for index, component in enumerate(components):
        members.setdefault(component, []).append(index)
    if len(members) < n_folds:
        raise ValueError("fewer independent components than folds")
    names = sorted(members)
    rng = np.random.RandomState(seed)
    rng.shuffle(names)
    totals = {population.value: populations.count(population.value) for population in Population}
    counts = {g: {p: sum(populations[i] == p for i in indices) for p in totals}
              for g, indices in members.items()}
    names.sort(key=lambda g: -sum(counts[g][p] / max(1, totals[p]) for p in totals))
    allocation = [[] for _ in range(n_folds)]
    loads = [{p: 0 for p in totals} for _ in range(n_folds)]
    for g in names:
        fold = min(range(n_folds), key=lambda f: (
            sum(((loads[f][p] + counts[g][p]) ** 2 - loads[f][p] ** 2)
                / max(1, totals[p]) ** 2 for p in totals), len(allocation[f]), f))
        allocation[fold].append(g)
        for p in totals:
            loads[fold][p] += counts[g][p]
    folds = []
    for held_groups in allocation:
        held_set = set(held_groups)
        held = [i for i, g in enumerate(components) if g in held_set]
        train = [i for i, g in enumerate(components) if g not in held_set]
        if not held or not train:
            raise ValueError("component split has an empty part")
        folds.append(_ComponentSplit(train, held))
    return folds


@dataclass(frozen=True, slots=True, eq=False)
class GroupedBootstrapResult(PositionalRecord):
    lower_bound: float
    rejected_draws: int


def grouped_bootstrap_lower(differences, populations, components, *, weight,
                            alpha, n_bootstrap, seed) -> GroupedBootstrapResult:
    """Return an observed lower quantile of paired component draws.
    See docs/policies.md#component-bootstrap.
    """
    groups = sorted(set(components))
    rng = np.random.RandomState(seed)
    scores, rejected = [], 0
    while len(scores) < n_bootstrap:
        sampled = rng.randint(0, len(groups), size=len(groups))
        frequency = np.bincount(sampled, minlength=len(groups))
        count = dict(zip(groups, map(int, frequency)))
        try:
            weights = _population_weights(populations, weight, [count[g] for g in components])
        except ValueError:
            rejected += 1
            if rejected > 100 * n_bootstrap:
                raise ValueError("too few components for a defined population bootstrap")
            continue
        scores.append(math.fsum(w * d for w, d in zip(weights, differences)))
    lower = sorted(scores)[max(0, math.floor(alpha * (n_bootstrap - 1)))]
    return GroupedBootstrapResult(lower, rejected)


@dataclass(frozen=True, slots=True)
class _FittedPolicies:
    table: dict[str, str]
    constant: str


@dataclass(frozen=True, slots=True)
class _PolicyData:
    values: tuple[Mapping[str, float], ...]
    predictions: tuple[str, ...]
    populations: tuple[str, ...]
    components: tuple[str, ...]
    cells: tuple[str, ...]
    feasible: tuple[str, ...]
    weight: float

    def fit(self, indices: Sequence[int]) -> _FittedPolicies:
        rows = [self.values[i] for i in indices]
        labels = [self.predictions[i] for i in indices]
        weights = _population_weights([self.populations[i] for i in indices], self.weight)
        table = build_routing_table_rows(rows, labels, weights=weights, prediction_types=self.cells)
        constant = max(self.feasible, key=lambda r: row_policy_value(
            dict.fromkeys(self.cells, r), rows, labels, weights=weights))
        return _FittedPolicies(table, constant)


def _prepare_policy(outcomes, predictions, populations, components, *, weight, alpha,
                    n_folds, n_bootstrap, seed, latency_budget, latency_costs) -> _PolicyData:
    weight, alpha = finite_number(weight, "weight"), finite_number(alpha, "alpha")
    if not 0 <= weight <= 1 or not 0 < alpha < 1:
        raise ValueError("weight must be in [0,1] and alpha in (0,1)")
    if (type(n_folds) is not int or n_folds < 2 or type(n_bootstrap) is not int
            or n_bootstrap < 1 or type(seed) is not int or not 0 <= seed < 2**32):
        raise ValueError("invalid folds, bootstrap count, or seed")
    paired = _row_outcomes(outcomes, None)
    values = paired.values
    predictions = _row_labels(predictions, len(values), "predictions")
    if any(not 0 <= value <= 1 for row in values for value in row.values()):
        raise ValueError("endpoint outcomes must lie in [0,1]")
    for name, argument in {"populations": populations, "components": components}.items():
        if (not isinstance(argument, Sequence) or isinstance(argument, (str, bytes))
                or len(argument) != len(values)):
            raise ValueError(f"{name} must align with paired rows")
    populations, components = list(populations), list(components)
    if any(not any(population.value == p for population in Population) for p in populations):
        raise ValueError("unsupported population")
    if any(not isinstance(g, str) or not g for g in components):
        raise ValueError("components require nonempty string IDs")
    feasible = feasible_routes(paired.routes, latency_budget, latency_costs)
    values = tuple({r: row[r] for r in feasible} for row in values)
    cells = tuple(sorted(INPUT_TYPES))
    return _PolicyData(values, tuple(predictions), tuple(populations), tuple(components), cells, feasible, weight)


def decide_policy(outcomes, predictions, populations, components, *, holdout_components,
                  weight=0.5, alpha=0.05, n_bootstrap=1000, seed=20261104,
                  latency_budget=None, latency_costs=None):
    """Fit two candidates and choose using a frozen component holdout.
    See docs/policies.md#frozen-holdout-decision.
    """
    n_folds = 2
    data = _prepare_policy(
        outcomes, predictions, populations, components, weight=weight, alpha=alpha,
        n_folds=n_folds, n_bootstrap=n_bootstrap, seed=seed,
        latency_budget=latency_budget, latency_costs=latency_costs)
    components = data.components
    if (not isinstance(holdout_components, (list, tuple, set, frozenset))
            or not holdout_components
            or any(not isinstance(g, str) for g in holdout_components)
            or len(set(holdout_components)) != len(holdout_components)
            or not set(holdout_components) < set(components)):
        raise ValueError("holdout_components must be a nonempty proper subset of component IDs")
    held_groups = set(holdout_components)
    held = [i for i, g in enumerate(components) if g in held_groups]
    train = [i for i, g in enumerate(components) if g not in held_groups]
    fitted = data.fit(train)
    table, constant = fitted.table, fitted.constant
    held_populations = [data.populations[i] for i in held]
    held_ids = [components[i] for i in held]
    weights = _population_weights(held_populations, weight)
    table_y = [data.values[i][table[data.predictions[i]]] for i in held]
    constant_y = [data.values[i][constant] for i in held]
    difference = [left - right for left, right in zip(table_y, constant_y)]
    estimate = math.fsum(w * d for w, d in zip(weights, difference))
    masses = {g: math.fsum(w for w, g0 in zip(weights, held_ids) if g0 == g)
              for g in held_groups}
    n_eff = 1 / math.fsum(mass ** 2 for mass in masses.values())
    lower = estimate - math.sqrt(2 * math.log(1 / alpha) / n_eff)
    bootstrap = grouped_bootstrap_lower(
        difference, held_populations, held_ids, weight=weight, alpha=alpha,
        n_bootstrap=n_bootstrap, seed=seed)
    if not isinstance(bootstrap, GroupedBootstrapResult):
        bootstrap = GroupedBootstrapResult(*bootstrap)
    use_table = lower > 0
    return {"decision": DeploymentChoice.TABLE.value if use_table else DeploymentChoice.CONSTANT.value,
            "table": table,
            "constant_route": constant, "selected": table if use_table else constant,
            "deployment_table": table if use_table else dict.fromkeys(data.cells, constant),
            "estimate": estimate, "lower_bound": lower, "bootstrap_lower_bound": bootstrap.lower_bound,
            "table_value": math.fsum(w * y for w, y in zip(weights, table_y)),
            "constant_value": math.fsum(w * y for w, y in zip(weights, constant_y)),
            "reason": ("positive_grouped_holdout_hoeffding_bound" if use_table
                       else "no_positive_grouped_holdout_hoeffding_bound"),
            "weight": weight, "alpha": alpha, "n_folds": 1, "n_eff": n_eff,
            "n_components": len(set(components)), "n_bootstrap": n_bootstrap,
            "bootstrap_rejected_draws": bootstrap.rejected_draws, "seed": seed,
            "folds": [{"train_components": sorted(set(components) - held_groups),
                       "held_out_components": sorted(held_groups), "train_indices": train,
                       "held_out_indices": held, "table": table, "constant_route": constant}],
            "interval_method": "one_sided_hoeffding_independent_component_holdout",
            "inference_scope": "frozen_training_policies; independent_holdout_components_required"}


def describe_policy_oof(outcomes, predictions, populations, components, *, weight=0.5,
                        alpha=0.05, n_folds=3, n_bootstrap=1000, seed=20261104,
                        latency_budget=None, latency_costs=None):
    """Describe paired differences from whole-component folds.
    See docs/policies.md#descriptive-grouped-cross-validation.
    """
    data = _prepare_policy(
        outcomes, predictions, populations, components, weight=weight, alpha=alpha,
        n_folds=n_folds, n_bootstrap=n_bootstrap, seed=seed,
        latency_budget=latency_budget, latency_costs=latency_costs)
    values, predictions = data.values, data.predictions
    populations, components = data.populations, data.components
    split = _component_folds(components, populations, n_folds, seed)
    difference = [None] * len(values)
    table_y, constant_y, fold_log = [None] * len(values), [None] * len(values), []
    for fold in split:
        train, held = fold.train_indices, fold.held_out_indices
        fitted = data.fit(train)
        table, constant = fitted.table, fitted.constant
        _population_weights([populations[i] for i in held], weight)
        for i in held:
            table_y[i] = values[i][table[predictions[i]]]
            constant_y[i] = values[i][constant]
            difference[i] = table_y[i] - constant_y[i]
        fold_log.append({"train_components": sorted({components[i] for i in train}),
                         "held_out_components": sorted({components[i] for i in held}),
                         "train_indices": train, "held_out_indices": held,
                         "table": table, "constant_route": constant})
    weights = _population_weights(populations, weight)
    estimate = math.fsum(w * d for w, d in zip(weights, difference))
    bootstrap = grouped_bootstrap_lower(
        difference, populations, components, weight=weight, alpha=alpha,
        n_bootstrap=n_bootstrap, seed=seed)
    if not isinstance(bootstrap, GroupedBootstrapResult):
        bootstrap = GroupedBootstrapResult(*bootstrap)
    fitted = data.fit(range(len(values)))
    return {"descriptive_refit_table": fitted.table, "descriptive_refit_constant": fitted.constant,
            "estimate": estimate, "bootstrap_lower_quantile": bootstrap.lower_bound,
            "table_value": math.fsum(w * y for w, y in zip(weights, table_y)),
            "constant_value": math.fsum(w * y for w, y in zip(weights, constant_y)),
            "weight": weight, "alpha": alpha, "n_folds": n_folds,
            "n_components": len(set(components)), "n_bootstrap": n_bootstrap,
            "bootstrap_rejected_draws": bootstrap.rejected_draws, "seed": seed, "folds": fold_log,
            "interval_method": "one_sided_percentile_component_bootstrap_oof",
            "inference_scope": "approximate_conditional_on_fold_fits; deployment_refit_not_validated"}


def deployment_routing_table(decision, tiers):
    """Expand the frozen decision across three explicit runtime tiers.
    See docs/policies.md#frozen-holdout-decision.
    """
    try:
        labels = [ModelTier(tier) for tier in tiers]
    except (TypeError, ValueError) as exc:
        raise InvalidConfigError("tiers must explicitly contain all three model tiers") from exc
    if len(labels) != 3 or set(labels) != set(ModelTier):
        raise InvalidConfigError("tiers must explicitly contain each model tier once")
    if not isinstance(decision, Mapping):
        raise InvalidConfigError("expected a frozen deployment decision")
    choice = decision.get("decision")
    if not any(option.value == choice for option in DeploymentChoice):
        raise InvalidConfigError("expected a frozen deployment decision")
    table = decision.get("deployment_table")
    if (not isinstance(table, Mapping) or set(table) != INPUT_TYPES
            or any(not isinstance(name, str) or name not in ROUTE_ORDER for name in table.values())):
        raise InvalidConfigError("decision requires four supported input-type routes")
    expected = (decision.get("table") if decision["decision"] == DeploymentChoice.TABLE.value
                else dict.fromkeys(INPUT_TYPES, decision.get("constant_route")))
    if table != expected:
        raise InvalidConfigError("deployment table does not match the frozen decision")
    return {(AttackType(attack), tier): table[attack] for attack in sorted(INPUT_TYPES) for tier in labels}
