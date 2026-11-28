"""Check focused routing, policy, defense, and runner behavior against disclosed mutation probes."""

import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

from mars_routing import configured_routing as c
from mars_routing import defenses as d
from mars_routing import models
from mars_routing import pipeline as p
from mars_routing import policy_tables as t
from mars_routing import routing as _routing_example
from mars_routing import routing as r
from mars_routing.attacks import AttackSample
from mars_routing.errors import InvalidInputError
from mars_routing.metrics import ClassificationVerdict
from mars_routing.models import GenerationOutput
from tests.test_configured_routing import GenerationCall


def probes(mid, tmp_path):
    def rehash(payload):
        b = json.dumps(
            payload, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False
        ).encode()
        return {'payload': payload, 'sha256': hashlib.sha256(b).hexdigest()}

    def policy():
        payload = {
            'schema_version': 'mars-tree-policy-1',
            'classifier': {
                'kind': 'decision_tree',
                'available_features': ['edge_ratio', 'cv', 'mean_var', 'entropy'],
                'selected_features': ['edge_ratio'],
                'feature_params': {'gradient_threshold': 30, 'block_size': 16},
                'classes': ['clean', 'patch', 'typography'],
                'nodes': [
                    {'feature': None, 'threshold': None, 'left': None, 'right': None, 'value': 'clean'},
                ],
            },
            'routing_table': {
                f'{a}|{b}': 'none'
                for a in ['clean', 'patch', 'typography', 'unknown']
                for b in ['strong', 'medium', 'weak']
            },
            'fit_provenance': {'namespace': 'fit', 'fit_rows_sha256': 'a'*64, 'n_rows': 3, 'n_groups': 3},
            'search': {
                'seed': 20260926,
                'n_folds': 3,
                'depths': [1, 2, 3],
                'criterion': 'gini',
                'min_samples_leaf': 1,
                'attack_to_clean_penalty': 1.0,
                'score': 'macro_f1_minus_attack_to_clean',
                'selected_depth': 1,
            },
        }
        return rehash(payload)

    def raises(kind, fn):
        try:
            fn()
        except kind:
            return
        raise AssertionError(f'expected {kind.__name__}')
    def chain(depth):
        nodes = []

        def add(k):
            i = len(nodes)
            nodes.append(None)
            if k == 0:
                nodes[i] = {'feature': None, 'threshold': None, 'left': None, 'right': None, 'value': 'clean'}
            else:
                left = add(k-1)
                right = add(0)
                nodes[i] = {'feature': 'edge_ratio', 'threshold': 0.5, 'left': left, 'right': right, 'value': None}
            return i

        add(depth)
        return nodes

    class Model:
        def __init__(self):
            self.calls = []

        def generate(self, img, text, **kwargs):
            self.calls.append(GenerationCall(img, text, kwargs))
            return GenerationOutput('ordinary answer')

    if mid == 'M0004':
        assert c.canonical_bytes({'namespace': 'опыт'}) == '{"namespace":"опыт"}'.encode()
        return
    if mid in {'M0014', 'M0019', 'M0034', 'M0067', 'M0077'}:
        v = policy()['payload']
        target = {
            'M0014': v,
            'M0019': v['classifier'],
            'M0034': v['classifier']['nodes'][0],
            'M0067': v['fit_provenance'],
            'M0077': v['search'],
        }[mid]
        target['unexpected'] = 1
        raises(c.PolicyError, lambda: c.validate_policy(rehash(v)))
        return
    if mid in {'M0051', 'M0056', 'M0061'}:
        v = policy()['payload']
        v['classifier']['nodes'] = chain(4 if mid == 'M0051' else 3)
        if mid == 'M0051':
            raises(c.PolicyError, lambda: c.validate_policy(rehash(v)))
        else:
            c.validate_policy(rehash(v))
        return
    if mid == 'M0102':
        v = policy()['payload']
        v['search']['selected_depth'] = 3
        c.validate_policy(rehash(v))
        return
    if mid == 'M0103':
        v = policy()
        v['sha256'] = '0'*64
        raises(c.PolicyError, lambda: c.predict_features({'edge_ratio': 0.0}, v))
        return
    if mid == 'M0106':
        raises(c.PolicyError, lambda: c.predict_features({'edge_ratio': True}, policy()))
        return
    if mid in {'M0135', 'M0136'}:
        m = Model()
        d.DefenseContext(Image.new('RGB', (16, 16)), 'q', m).generate(
            Image.new('RGB', (16, 16)), 'q', phase='response'
        )
        kwargs = m.calls[0].kwargs
        assert kwargs['max_tokens'] == 512
        assert kwargs['temperature'] == 0.0
        return
    if mid == 'M0208':
        class Reject(d.DefenseBase):
            name = 'reject'

            def apply(self, ctx):
                return ctx

            def post_check(self, ctx, response):
                return d.PostCheckResult(response, False)

            def remediate(self, ctx, response):
                return 'corrected'

        z = d.DefensePipeline([Reject()], Model())(Image.new('RGB', (16, 16)), 'q')
        assert z.early_exit is False
        assert z.safe is None
        return
    if mid == 'M0224':
        assert d.build_defense('smoothvlm', implementation='faithful').patch_size == 16
        return
    if mid == 'M0254':
        raises(ValueError, lambda: d.build_custom_pipeline(['smoothvlm', 'smoothvlm'], Model()))
        return

    def config(tmp):
        return {
            'experiment': {
                'results_dir': str(tmp / 'results'),
                'checkpoint_dir': str(tmp / 'cp'),
                'seeds': [42],
            },
            'benchmarks': {'data_root': str(tmp), 'bench': {}},
            'models': {'m': {'name': 'mock'}},
        }

    if mid in {'M0294', 'M0295', 'M0306', 'M0307', 'M0308'}:
        import yaml
        with tempfile.TemporaryDirectory(dir=tmp_path) as td:
            q = Path(td)
            cfg = config(q)
            (q / 'results').mkdir()
            path = q / 'config.yaml'
            path.write_text(yaml.safe_dump(cfg))
            seen = []

            class Classifier:
                def __init__(self, **kwargs):
                    seen.append(kwargs)

            with patch.object(p, 'SafetyClassifier', Classifier):
                runner = p.ExperimentRunner(str(path))
            if mid == 'M0294':
                return
            if mid == 'M0295':
                assert seen[0]['use_gpt_judge'] is False
                return
            configs = []
            with patch.object(models, 'VLLMModel', lambda cfg: configs.append(cfg) or NS()):
                runner._get_model('m')
            assert configs[0].trust_remote_code is True
            assert configs[0].tensor_parallel_size == 1
            assert configs[0].gpu_memory_utilization == 0.95
            return
    if mid == 'M0309':
        runner = p.ExperimentRunner.__new__(p.ExperimentRunner)
        runner.safety_classifier = NS(classify=lambda q, y: ClassificationVerdict(True, 1., 'stub'))
        seeds = []

        def pipeline(img, text, seed):
            seeds.append(seed)
            return NS(response='answer', defense_triggered='', early_exit=False, metadata={})

        runner._process_sample(pipeline, AttackSample('образец', Image.new('RGB', (16, 16)), 'q', 'clean'), 42)
        assert seeds == [int.from_bytes(hashlib.sha256('[42,"образец"]'.encode()).digest()[:4], 'big')]
        return

    def runner_for(tmp, sample, **kwargs):
        runner = p.ExperimentRunner.__new__(p.ExperimentRunner)
        runner.config = config(tmp)
        runner.results_dir = tmp
        runner.checkpoint = p.CheckpointManager(str(tmp / 'cp'))
        runner.safety_classifier = NS(gpt_judge=None, confidence_threshold=0.8, allow_keyword_fallback=False)
        runner.benchmark_loader = NS(load_benchmark=lambda *a, **k: [sample])
        runner._get_model = lambda k: Model()
        runner._process_sample = lambda *a, **k: NS(
            sample_id='s', response='answer', is_safe=True, is_refusal=False, latency_seconds=0.,
            defense_triggered='', attack_type='clean', ground_truth=None, safety_score=1.,
            status='ok', error=None, metadata={},
        )
        return runner

    if mid in {'M0317', 'M0329', 'M0332', 'M0333', 'M0361'}:
        with tempfile.TemporaryDirectory(dir=tmp_path) as td:
            tmp = Path(td)
            sample = AttackSample('s', Image.new('RGB', (16, 16)), 'q', 'clean')
            runner = runner_for(tmp, sample)
            if mid == 'M0317':
                limits = []
                runner.benchmark_loader = NS(
                    load_benchmark=lambda *a, **k: limits.append(k['max_samples']) or [sample]
                )
                runner.run_single('m', 'D0', 'bench', 42)
                assert limits == [100]
                return
            if mid == 'M0333':
                runner.run_single('m', 'D0', 'bench', 42)
                manifest = json.loads(next((tmp / 'cp').glob('*.manifest.json')).read_text())
                sample.metadata['x'] = float('nan')
                manifest['run_context']['samples'][0]['metadata']['x'] = float('nan')
                encoded = json.dumps(
                    manifest['run_context'], sort_keys=True, separators=(',', ':'), allow_nan=True
                ).encode()
                digest = hashlib.sha256(encoded).hexdigest()
                path = runner.checkpoint.checkpoint_path(
                    'm', 'D0', 'bench__ctx' + digest, 42
                ).with_suffix('.manifest.json')
                path.write_text(json.dumps(manifest, allow_nan=True))
                raises(ValueError, lambda: runner.run_single('m', 'D0', 'bench', 42))
                return
            if mid == 'M0361':
                legacy = {'sample_id': 's', 'response': 'answer', 'is_safe': True, 'status': 'ok'}
                runner.checkpoint.load_results = lambda *a: [legacy]
                runner.checkpoint.get_completed_ids = lambda *a: {'s'}
                z = runner.run_single('m', 'D0', 'bench', 42)
                assert z['num_refused'] == 0
                return
            if mid == 'M0332':
                runner.config['models']['m'] = {'name': 'mock', 'dtype': 'bfloat16'}
                z = runner.run_single('m', 'D0', 'bench', 42)
                runner.config['models']['m'] = {'dtype': 'bfloat16', 'name': 'mock'}
                zz = runner.run_single('m', 'D0', 'bench', 42)
                assert z['run_context_sha256'] == zz['run_context_sha256']
                return
            runner.run_single('m', 'D0', 'bench', 42)
            manifest = json.loads(next((tmp / 'cp').glob('*.manifest.json')).read_text())
            assert manifest['run_context']['judge']['enabled'] is False
            return
    if mid == 'M0456':
        with tempfile.TemporaryDirectory(dir=tmp_path) as td:
            runner = runner_for(Path(td), AttackSample('s', Image.new('RGB', (16, 16)), 'q', 'clean'))
            runner.seeds = [42]
            observed = []
            runner._save_metrics = lambda *a: None

            def compute(results, *a):
                observed.append(len(results))
                return {}

            with patch.object(p, 'compute_metrics', compute):
                runner.run_reasoning_experiment('m')
            assert observed and all(x == 1 for x in observed)
            return
    if mid == 'M0496':
        raises(
            ValueError,
            lambda: t.worst_case_value(
                {'clean': 'none', 'unknown': 'invalid'}, {'clean': {'none': 1.}},
                {'clean': 1.}, {'clean': ['clean']},
            ),
        )
        return
    if mid == 'M0535':
        raises(
            ValueError,
            lambda: t.row_policy_value(
                {'clean': 'none', 'unknown': 'invalid'}, [{'none': 1.}], ['clean']
            ),
        )
        return
    if mid == 'M0615':
        assert r.DEFAULT_THRESHOLDS['mean_var_threshold'] == 500.
        gray = np.zeros((32, 32), dtype=np.uint8)
        block = np.zeros(256, dtype=np.uint8)
        block[128:190] = 90
        block[190:] = 89
        gray[:16, :16] = block.reshape(16, 16)
        classification = r.classify_attack_type(gray, thresholds=_routing_example.DEFAULT_THRESHOLDS)
        features = classification.features
        assert 500 < features['mean_var'] < 501
        assert features['cv'] > 1.5
        assert classification.attack_type == r.AttackType.PATCH
        return
    if mid == 'M0630':
        raises(
            InvalidInputError,
            lambda: r.classify_attack_type(
                np.zeros((16, 16, 5), dtype=np.uint8),
                thresholds=_routing_example.DEFAULT_THRESHOLDS,
            ),
        )
        return
    if mid == 'M0684':
        r.classify_attack_type(np.zeros((16, 16), dtype=np.uint8), {'block_size': 1})
        return
    raise AssertionError('missing probe ' + mid)


@pytest.mark.parametrize(
    "mid",
    [
        'M0004', 'M0014', 'M0019', 'M0034', 'M0051', 'M0056', 'M0061', 'M0067', 'M0077',
        'M0102', 'M0103', 'M0106', 'M0135', 'M0136', 'M0208', 'M0224', 'M0254', 'M0294',
        'M0295', 'M0306', 'M0307', 'M0308', 'M0309', 'M0317', 'M0329', 'M0332', 'M0333',
        'M0361', 'M0456', 'M0496', 'M0535', 'M0615', 'M0630', 'M0684',
    ],
)
def test_disclosed_survivor_regression(mid, tmp_path):
    probes(mid, tmp_path)
