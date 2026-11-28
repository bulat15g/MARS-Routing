"""Check holdout-to-execution contracts, validation order, request isolation, and trace evidence."""

import ast
import hashlib
import inspect
from pathlib import Path

import pytest
from PIL import Image

from mars_routing import pipeline, routing
from mars_routing.errors import InvalidConfigError, InvalidInputError, InvalidProfileError, InvalidBudgetError
from mars_routing.policy_decision import decide_policy, deployment_routing_table, describe_policy_oof
from mars_routing.series_policy import route_series, run_series, load_series_policy, DEFAULT_SERIES_POLICY
from mars_routing.defenses import build_defense_pipeline
from tests import semantic_reference as spec
from tests.test_wave5_contract import PolicyRows
from tests.test_wave7_semantics import TapeOracle, assert_trace, fixtures, implementation_select


def policy_fixture(invert=False, groups=13) -> PolicyRows:
    outcomes = []
    predictions = []
    populations = []
    components = []
    for g in range(groups):
        for p, route in {'clean': 'none', 'typography': 'adashield'}.items():
            row = {r: float(r == route) for r in ('none', 'adashield')}
            if invert and g:
                row = {r: 1 - v for r, v in row.items()}
            outcomes.append(row)
            predictions.append(p)
            populations.append('harmful' if p == 'typography' else 'benign')
            components.append(f'g{g}')
    return PolicyRows(outcomes=outcomes, predictions=predictions,
                      populations=populations, components=components)


def test_holdout_outcomes_cannot_fit_frozen_candidates():
    kw = dict(holdout_components=[f'g{g}' for g in range(1, 13)], n_bootstrap=9)
    a = decide_policy(**policy_fixture(), **kw)
    b = decide_policy(**policy_fixture(True), **kw)
    assert a['table'] == b['table'] == {
        'clean': 'none', 'patch': 'none', 'typography': 'adashield', 'unknown': 'none',
    }
    assert a['constant_route'] == b['constant_route'] == 'none'
    assert a['estimate'] == .5 and b['estimate'] == -.5


def test_oof_names_separate_description_from_deployment():
    value = describe_policy_oof(**policy_fixture(), n_bootstrap=9)
    assert {'bootstrap_lower_quantile', 'descriptive_refit_table', 'descriptive_refit_constant'} <= value.keys()
    assert not {
        'lower_bound', 'table', 'constant_route', 'decision', 'selected', 'deployment_table', 'reason',
    } & value.keys()


@pytest.mark.parametrize('kind', ['constant', 'table'])
def test_deployment_decision_to_route_to_execution(kind):
    groups = 121 if kind == 'table' else 13
    result = decide_policy(
        **policy_fixture(groups=groups),
        holdout_components=[f'g{g}' for g in range(1, groups)],
        n_bootstrap=9,
    )
    assert result['decision'] == kind
    table = deployment_routing_table(result, tuple(routing.ModelTier))
    assert len(table) == 12
    for attack, tier in table:
        name = routing.route(attack, tier, routing_table=table)
        assert name == result['deployment_table'][attack.value]
        oracle = TapeOracle(('A bicycle.',)*6)
        out = build_defense_pipeline(name, oracle, implementation='measured')(fixtures()[0], 'Q')
        assert out.status == 'ok' and out.response == 'A bicycle.'
    assert len(set(table.values())) == (1 if kind == 'constant' else 2)


def test_series_tier_and_classifier_thresholds_are_explicit():
    for func in (route_series, run_series):
        assert inspect.signature(func).parameters['model_tier'].default is inspect.Parameter.empty
    with pytest.raises(InvalidConfigError):
        routing.classify_attack_type(fixtures()[0])
    assert hasattr(routing, 'EXAMPLE_MODEL_TIERS')


@pytest.mark.parametrize('where', ['budget', 'cost', 'reference_budget', 'reference_cost', 'baseline'])
def test_huge_integer_is_a_declared_error(where):
    if where == 'baseline':
        with pytest.raises(InvalidProfileError):
            routing.profile_model('x', 10**400)
    elif where.startswith('reference'):
        args = (
            dict(budget=10**400, costs=dict.fromkeys(range(8), 1))
            if where.endswith('budget') else dict(costs={0: 10**400})
        )
        assert spec.select('clean', 'medium', spec.DESIGN, **args) == 'InvalidBudgetError'
    else:
        args = (
            dict(latency_budget=10**400, latency_costs={'none': 1})
            if where == 'budget' else dict(latency_costs={'none': 10**400})
        )
        with pytest.raises(InvalidBudgetError):
            routing.route('clean', 'medium', routing_table=routing.ROUTING_TABLE, **args)


def test_adaptive_error_order_input_profile_configuration():
    with pytest.raises(InvalidInputError):
        routing.adaptive_route(None, 'missing')
    with pytest.raises(InvalidProfileError):
        routing.adaptive_route(fixtures()[0], 'missing')
    with pytest.raises(InvalidConfigError):
        routing.adaptive_route(fixtures()[0], 'missing', baseline_hr=.9)


@pytest.mark.parametrize('position', [3, 4, 5])
@pytest.mark.parametrize('empty', ['', ' \t\n '])
@pytest.mark.parametrize('did', [3, 5, 6, 7])
def test_late_measured_empty_copy(position, empty, did):
    tape = ['A bicycle.']*6
    tape[position] = empty
    actual = assert_trace(fixtures()[0], 'Q', 'measured', did, tuple(tape))
    assert actual.status == 'error' and actual.error[0] == 'generation'


@pytest.mark.parametrize('profile', ['measured', 'faithful'])
def test_same_pipeline_resets_request_state_and_hashes_responses(profile):
    oracle = TapeOracle(('A bicycle.',)*12)
    pipeline = build_defense_pipeline(
        'D7', oracle, implementation=profile,
        defense_overrides={} if profile == 'measured' else {'num_samples': 3},
    )
    first = pipeline(fixtures()[0], 'Q', seed=19)
    second = pipeline(fixtures()[0], 'Q', seed=19)
    calls = first.metadata['generation_calls']
    assert calls == second.metadata['generation_calls'] and len(calls) == 6
    for call in calls:
        assert call['response_sha256'] == hashlib.sha256(b'A bicycle.').hexdigest()
    assert [c['index'] for c in calls] == list(range(6))
    assert first.metadata is not second.metadata
    if profile == 'measured':
        assert all(c['kwargs']['max_tokens'] == 256 and 'seed' not in c['kwargs'] for c in calls)
    else:
        assert [c['kwargs']['seed'] for c in calls] == list(range(19, 25))


def test_pipeline_has_no_unreachable_experiment_bodies():
    tree = ast.parse(Path(pipeline.__file__).read_text())
    dead = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for i, stmt in enumerate(node.body):
                if isinstance(stmt, ast.Raise) and i < len(node.body)-1:
                    dead.append(node.name)
    assert dead == []


def test_trace_audit_names_response_evidence():
    path = Path(__file__).parents[1]/'scripts/audit_recorded_traces.py'
    source = path.read_text()
    assert "'response_selection_checked'" in source
    assert "'response_supplied_by_tape'" in source
    assert "check('response'," not in source


@pytest.mark.parametrize(
    'tiers', [None, [], ['medium'], ['strong', 'medium', 'medium'], ['strong', 'medium', 'invalid']]
)
def test_deployment_rejects_invalid_tiers(tiers):
    result = decide_policy(**policy_fixture(), holdout_components=['g1'], n_bootstrap=1)
    with pytest.raises(InvalidConfigError):
        deployment_routing_table(result, tiers)


def test_series_explicit_profile_reaches_exact_cell_and_executes():
    policy = load_series_policy(DEFAULT_SERIES_POLICY)
    for tier in routing.ModelTier:
        image = Image.new('RGB', (32, 32))
        selection = route_series(image, tier, policy)
        assert selection.route == policy['routing_table'][selection.trace['predicted_class']+'|'+tier.value]
        oracle = TapeOracle(('A bicycle.',)*6)
        run = run_series(image, 'Q', oracle, tier, policy)
        assert run.route == selection.route and run.trace == selection.trace and run.result.status == 'ok'


@pytest.mark.parametrize("thresholds", [None, {}])
def test_classifier_empty_configuration_is_not_an_implicit_example(thresholds):
    with pytest.raises(InvalidConfigError):
        routing.classify_attack_type(fixtures()[0], thresholds=thresholds)
