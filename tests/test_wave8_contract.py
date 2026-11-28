"""Defaults must not make an unvalidated deployment decision."""
import inspect
import pytest
from PIL import Image
from software.mars.src import routing
from software.mars.src.errors import InvalidConfigError
from software.mars.src.policy_decision import decide_policy
from software.mars.src.series_policy import route_series


def test_decision_requires_frozen_holdout_argument():
    assert inspect.signature(decide_policy).parameters['holdout_components'].default is inspect.Parameter.empty


def test_router_requires_explicit_configuration():
    with pytest.raises(InvalidConfigError):
        routing.adaptive_route(Image.new('RGB', (32, 32)), 'unlisted', baseline_hr=.9)


def test_cell_router_requires_explicit_table():
    with pytest.raises(InvalidConfigError):
        routing.route('clean', 'medium')


def test_series_requires_explicit_configuration():
    with pytest.raises(InvalidConfigError):
        route_series(Image.new('RGB', (32, 32)), model_tier='medium')


def test_descriptive_api_never_returns_deployment_choice():
    from software.mars.src.policy_decision import describe_policy_oof
    from software.mars.tests.test_wave5_contract import DecidePolicyTest
    value = describe_policy_oof(*DecidePolicyTest().fixture(True), n_bootstrap=9)
    assert not {'decision', 'selected', 'deployment_table', 'reason'} & value.keys()


@pytest.mark.parametrize('held', [None, [], ['missing'], ['g0', 'g0'], [1]])
def test_holdout_none_and_invalid_subsets_are_rejected(held):
    with pytest.raises(ValueError):
        decide_policy([{'none': 0.5}] * 4, ['clean'] * 4,
                      ['harmful', 'benign'] * 2, ['g0'] * 2 + ['g1'] * 2,
                      holdout_components=held, n_bootstrap=1)


@pytest.mark.parametrize('field,value', [('outcomes', [{'none': 2.0}] * 4),
    ('populations', 'harmful'), ('populations', ['other'] * 4),
    ('components', [''] * 4), ('components', None)])
def test_decision_negative_domains(field, value):
    args = dict(outcomes=[{'none': .5}] * 4, predictions=['clean'] * 4,
                populations=['harmful', 'benign'] * 2, components=['g0'] * 2 + ['g1'] * 2)
    args[field] = value
    with pytest.raises(ValueError):
        decide_policy(**args, holdout_components=['g1'], n_bootstrap=1)


def test_split_and_bootstrap_failure_paths():
    from software.mars.src.policy_decision import _component_folds, grouped_bootstrap_lower
    with pytest.raises(ValueError, match='fewer independent'):
        _component_folds(['a'], ['harmful'], 2, 1)
    # Helper boundary n_folds=1 leaves an empty training complement;
    # public descriptive API rejects this earlier.
    with pytest.raises(ValueError, match='empty part'):
        _component_folds(['a', 'b'], ['harmful', 'benign'], 1, 1)
    with pytest.raises(ValueError, match='too few components'):
        grouped_bootstrap_lower([0], ['harmful'], ['a'], weight=.5,
                                alpha=.05, n_bootstrap=1, seed=1)


def rehash_series(value):
    import hashlib, json
    value['policy_sha256'] = hashlib.sha256(json.dumps(
        {k: v for k, v in value.items() if k not in ('created_utc', 'policy_sha256')},
        sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    return value


@pytest.mark.parametrize('damage', ['schema', 'json', 'hash', 'thresholds', 'table', 'route'])
def test_series_negative_configuration(damage):
    from software.mars.src.series_policy import load_series_policy, DEFAULT_SERIES_POLICY, validate_series_policy
    value = load_series_policy(DEFAULT_SERIES_POLICY)
    if damage == 'schema': value['schema_version'] = 2
    elif damage == 'json': value['extra'] = float('nan')
    elif damage == 'hash': value['policy_sha256'] = '0' * 64
    elif damage == 'thresholds': value['thresholds'] = {}; rehash_series(value)
    elif damage == 'table': value['routing_table'] = {}; rehash_series(value)
    else: value['routing_table']['clean|medium'] = 'invalid'; rehash_series(value)
    with pytest.raises(InvalidConfigError): validate_series_policy(value)


def test_series_loader_and_runtime_errors(tmp_path):
    from types import SimpleNamespace
    from software.mars.src.series_policy import load_series_policy, DEFAULT_SERIES_POLICY, run_series
    from software.mars.src.errors import InvalidInputError, InvalidProfileError, GenerationError
    from software.mars.tests.test_configured_routing import MockModel
    for path in [tmp_path/'missing', tmp_path/'bad.json']:
        if path.name == 'bad.json': path.write_text('{')
        with pytest.raises(InvalidConfigError): load_series_policy(path)
    policy = load_series_policy(DEFAULT_SERIES_POLICY)
    for image in [None, Image.new('L', (32, 32))]:
        with pytest.raises(InvalidInputError): route_series(image, policy=policy, model_tier='medium')
    with pytest.raises(InvalidProfileError):
        route_series(Image.new('RGB', (32, 32)), 'other', policy)
    model = MockModel(); model.config = SimpleNamespace(prompt_policy='model')
    with pytest.raises(InvalidConfigError):
        run_series(Image.new('RGB', (32, 32)), 'q', model, policy=policy, model_tier='medium')
    model.config.prompt_policy = 'series_2026_09_05'
    def fail(*args, **kwargs): raise RuntimeError('test generation failure')
    model.generate = fail
    with pytest.raises(GenerationError) as error:
        run_series(Image.new('RGB', (32, 32)), 'q', model, policy=policy, model_tier='medium')
    assert error.value.result.metadata['routing']['policy_sha256'] == policy['policy_sha256']


def test_weight_revision_metadata(tmp_path):
    from software.mars.src.pipeline import weight_revision
    assert weight_revision({'revision': 'r1'}) == {'value': 'r1', 'source': 'revision'}
    assert weight_revision({})['value'] is None
    snapshot = tmp_path/'snapshots'/'abc123'; snapshot.mkdir(parents=True)
    assert weight_revision({'local_path': str(snapshot)})['value'] == 'abc123'
    (tmp_path/'config.json').write_text('{"_commit_hash":"r2"}')
    assert weight_revision({'local_path': str(tmp_path)})['value'] == 'r2'


def test_context_manifest_records_revision_and_separates_weight_snapshots(tmp_path):
    import json
    from software.mars.tests.test_wave6_runner_contract import runner_at
    runner = runner_at(tmp_path/'run')
    runner.config['models']['m']['weights_revision'] = 'snapshot-r1'
    first = runner.run_single('m', 'D0', 'bench', 7)
    runner.config['models']['m']['weights_revision'] = 'snapshot-r2'
    second = runner.run_single('m', 'D0', 'bench', 7)
    assert first['run_context_sha256'] != second['run_context_sha256']
    contexts = [json.loads(p.read_text())['run_context']
                for p in runner.checkpoint.checkpoint_dir.glob('*.manifest.json')]
    assert {c['weights_revision']['value'] for c in contexts} == {'snapshot-r1', 'snapshot-r2'}
    assert all(c['schema'] == 'mars-run-6' for c in contexts)
