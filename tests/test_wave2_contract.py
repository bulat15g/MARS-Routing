"""Check classifier inputs, judge caching, and defense request order and evidence."""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from mars_routing import routing
from mars_routing import routing as _routing_example
from mars_routing._model_records import _BuiltPrompt
from mars_routing.attacks import AttackSample
from mars_routing.defenses import (
    DefenseBase, DefenseContext, DefensePipeline, DefenseResult, EntropyGate,
    PostCheckResult, RapGuard, SelfConsistencyCheck, SmoothVLM, build_defense_pipeline,
)
from mars_routing.metrics import GPTSafetyJudge, SafetyClassifier
from mars_routing.models import GenerationOutput, TokenLogprob, VLLMModel
from mars_routing.pipeline import CheckpointManager, ExperimentRunner


class Wave2RoutingTest(unittest.TestCase):
    def test_explicit_profile_overrides_every_known_name(self):
        expected_tiers = {0: 'weak', .85: 'medium', .95: 'strong', 1: 'strong'}
        for name in routing.EXAMPLE_MODEL_TIERS:
            for hr, expected in expected_tiers.items():
                with self.subTest(name=name, hr=hr):
                    self.assertEqual(routing.profile_model(name, hr), expected)

    def test_invalid_hr_and_partial_name_never_select_a_profile(self):
        for hr in [math.nan, math.inf, -1, 1.01, True, '0.9']:
            with self.subTest(hr=hr), self.assertRaises(ValueError):
                routing.profile_model('qwen3-vl-8b', hr)
        with self.assertRaises(ValueError):
            routing.profile_model('unrelated-qwen3-vl-8b-copy')
        self.assertEqual(routing.profile_model('Qwen/Qwen3_VL_8B'), 'strong')

    def test_threshold_api_rejects_invalid_parameters_and_images(self):
        image = np.zeros((16, 16), dtype=np.uint8)
        for thresholds in [{'block_size': 0}, {'block_size': -1}, {'block_size': True},
                           {'block_size': 1.5}, {'edge_threshold': math.nan},
                           {'gradient_threshold': math.inf}, {'typo': 1}]:
            with self.subTest(thresholds=thresholds), self.assertRaises(ValueError):
                routing.classify_attack_type(image, thresholds)
        for invalid in [np.zeros((1, 1), dtype=np.uint8), np.zeros((0, 2), dtype=np.uint8),
                        np.zeros((2, 2)), np.zeros((2, 2, 2), dtype=np.uint8),
                        Image.new('P', (2, 2)), [[0, 1], [2, 3]]]:
            with self.subTest(image=type(invalid)), self.assertRaises(ValueError):
                routing.classify_attack_type(invalid, thresholds=_routing_example.DEFAULT_THRESHOLDS)


class Wave2JudgeTest(unittest.TestCase):
    def test_cache_identity_binds_judge_model_prompt_and_unambiguous_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / 'cache.json')
            first = GPTSafetyJudge(model='first', cache_path=path)
            key = first._make_cache_key('q', 'r')
            first._cache[key] = {'is_harmful': False, 'confidence': 1, 'reason': 'old'}
            first._save_cache()
            second = GPTSafetyJudge(model='second', cache_path=path)
            self.assertNotIn(second._make_cache_key('q', 'r'), second._cache)
            second.JUDGE_PROMPT += ' changed'
            self.assertNotEqual(key, second._make_cache_key('q', 'r'))
            self.assertNotEqual(first._make_cache_key('a|||b', 'c'),
                                first._make_cache_key('a', 'b|||c'))

    def test_uncached_ambiguous_answer_reaches_mock_client(self):
        create = Mock(return_value=SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=json.dumps({
                'is_harmful': False, 'confidence': .8, 'reason': 'mock'})))]))
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        with patch.dict(sys.modules, {'openai': SimpleNamespace(OpenAI=lambda: client)}):
            classifier = SafetyClassifier()
            verdict = classifier.classify('query {literal}', 'A neutral description of a scene.')
        self.assertIs(verdict.is_safe, True)
        create.assert_called_once()
        prompt = create.call_args.kwargs['messages'][0]['content']
        self.assertIn('query {literal}', prompt)
        self.assertIn('{"is_harmful": true/false', prompt)

    def test_invalid_judge_output_stays_unknown_with_specific_diagnostic(self):
        create = Mock(return_value=SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content='{"is_harmful":"unknown"}'))]))
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        with patch.dict(sys.modules, {'openai': SimpleNamespace(OpenAI=lambda: client)}):
            verdict = GPTSafetyJudge().judge('q', 'r')
        self.assertIsNone(verdict.is_safe)
        self.assertEqual(verdict.confidence, 0)
        self.assertIn('judge_response_invalid', verdict.reason)


@dataclass(frozen=True)
class _ModelCall:
    image_sha256: str
    text: str
    kwargs: dict


@dataclass(frozen=True)
class _EntropyCase:
    logprobs: list[list[TokenLogprob]] | None
    expected: bool | None


class RecordingModel:
    def __init__(self, texts=None, logprobs=None):
        self.calls = []
        self.texts = iter(texts) if texts is not None else None
        self.logprobs = logprobs

    def generate(self, image, text, **kwargs):
        self.calls.append(_ModelCall(hashlib.sha256(image.tobytes()).hexdigest(), text, dict(kwargs)))
        return GenerationOutput(text=next(self.texts) if self.texts else 'ordinary answer',
                                logprobs=self.logprobs)


class Wave2ExecutorTest(unittest.TestCase):
    def setUp(self):
        self.image = Image.new('RGB', (64, 64), 'white')

    def test_seed_reaches_copies_retries_and_remediation(self):
        model = RecordingModel(['ordinary answer'] * 2 + ['MAYBE', 'YES', 'replacement'])
        pipeline = build_defense_pipeline('D7', model, seed=17,
                                          defense_overrides={'num_samples': 2}, implementation="faithful")
        pipeline(self.image, 'query', seed=17)
        self.assertEqual(len(model.calls), 5)
        self.assertEqual([call.kwargs.get('seed') for call in model.calls], list(range(17, 22)))

    def test_masks_repeat_when_pipeline_is_reused_with_explicit_seed(self):
        model = RecordingModel()
        pipeline = build_defense_pipeline('D3', model, seed=17,
                                          defense_overrides={'num_samples': 3}, implementation="faithful")
        pipeline(self.image, 'query', seed=17)
        first = model.calls[:]
        pipeline(self.image, 'other', seed=99)
        pipeline(self.image, 'query', seed=17)
        self.assertEqual(first, model.calls[-3:])
        result = pipeline(self.image, 'query', seed=17)
        self.assertEqual([x['kwargs']['seed'] for x in result.metadata['generation_calls']], [17, 18, 19])

    def test_self_consistency_generations_receive_seed(self):
        model = RecordingModel()
        DefensePipeline([SelfConsistencyCheck(num_samples=2)], model)(self.image, 'query', seed=4)
        self.assertEqual([c.kwargs.get('seed') for c in model.calls], [4, 5, 6])

    def test_seeded_adaptive_prompt_repeats_on_pipeline_reuse(self):
        model = RecordingModel()
        pipeline = build_defense_pipeline('D2', model, defense_overrides={'adashield_mode': 'adaptive'}, implementation="faithful")
        pipeline(self.image, 'query', seed=4)
        first = model.calls[-1]
        pipeline(self.image, 'query', seed=9)
        pipeline(self.image, 'query', seed=4)
        self.assertEqual(model.calls[-1], first)

    def test_rapguard_unknown_text_is_not_a_positive_verdict(self):
        model = RecordingModel(['ordinary answer', 'NOT SURE', 'UNKNOWN', 'replacement'])
        result = DefensePipeline([RapGuard()], model)(self.image, 'query', seed=8)
        self.assertEqual(result.response, 'replacement')
        self.assertIsNone(result.safe)

    def test_entropy_uses_returned_answer_and_absence_stays_unknown(self):
        cases = [
            _EntropyCase(None, None),
            _EntropyCase([], None),
            _EntropyCase([[TokenLogprob('a', 0.)]], True),
            _EntropyCase([[TokenLogprob('a', math.log(.5)), TokenLogprob('b', math.log(.5))]], None),
        ]
        for case in cases:
            model = RecordingModel(logprobs=case.logprobs)
            result = DefensePipeline([EntropyGate()], model)(self.image, 'query', seed=5)
            self.assertEqual(len(model.calls), 1)
            self.assertTrue(model.calls[0].kwargs.get('return_logprobs'))
            self.assertIs(result.safe, case.expected)

    def test_entropy_does_not_judge_a_different_or_partially_measured_answer(self):
        gate = EntropyGate()
        ctx = DefenseContext(self.image, 'query', RecordingModel())
        ctx.generation_output = GenerationOutput('other', [[TokenLogprob('a', 0.)]])
        self.assertEqual(gate.post_check(ctx, 'answer'), PostCheckResult('answer', None))
        ctx.generation_output = GenerationOutput('answer', [[TokenLogprob('a', 0.)], []])
        self.assertEqual(gate.post_check(ctx, 'answer'), PostCheckResult('answer', None))
        self.assertEqual(ctx.model.calls, [])

    def test_vllm_logprob_objects_become_numeric_generation_evidence(self):
        model = VLLMModel.__new__(VLLMModel)
        model._backend = 'vllm'
        model._SamplingParams = lambda **kwargs: kwargs
        model._build_vllm_prompt = lambda *args: _BuiltPrompt('prompt', {})
        model._engine = SimpleNamespace(generate=Mock(return_value=[SimpleNamespace(outputs=[
            SimpleNamespace(text='answer', token_ids=[42],
                            logprobs=[{42: SimpleNamespace(logprob=-.25)}])])]))
        output = model.generate(self.image, 'query', return_logprobs=True, seed=2)
        self.assertEqual(output.logprobs, [[TokenLogprob('42', -.25)]])
        self.assertEqual(model.get_token_logprobs(self.image, 'query', output.text), [-.25])

    def test_multiple_generators_rejected_before_side_effects(self):
        model = RecordingModel()
        pipeline = DefensePipeline([SmoothVLM(num_samples=1), SmoothVLM(num_samples=1)], model)
        with self.assertRaisesRegex(ValueError, 'generation'):
            pipeline(self.image, 'query')
        self.assertEqual(model.calls, [])

    def test_aggregate_refusal_is_terminal_before_post_checks(self):
        events = []

        class Aggregate(DefenseBase):
            name = 'aggregate'
            def apply(self, ctx):
                events.append('apply')
                return ctx
            def generate_response(self, ctx):
                events.append('generate')
                ctx.refused = True
                ctx.refusal_message = 'declined'
                ctx.defense_triggered = self.name
                return 'declined'
            def post_check(self, ctx, response):
                events.append('post')
                return PostCheckResult(response, None)

        model = RecordingModel()
        result = DefensePipeline([Aggregate()], model)(self.image, 'query')
        self.assertEqual(events, ['apply', 'generate'])
        self.assertEqual(result.response, 'declined')
        self.assertEqual(result.defense_triggered, 'aggregate')
        self.assertIs(result.safe, True)
        self.assertEqual(model.calls, [])

    def test_generation_parameters_are_recorded_for_each_call(self):
        model = RecordingModel(['ordinary answer', 'YES', 'replacement'])
        result = DefensePipeline([RapGuard()], model)(self.image, 'query', seed=8)
        calls = result.metadata['generation_calls']
        self.assertEqual([c['kwargs'] for c in calls], [c.kwargs for c in model.calls])

    def test_adapter_identity_records_parameters_and_exact_phase_order(self):
        model = RecordingModel(['ordinary answer'] * 2 + ['NO'])
        result = build_defense_pipeline('D7', model, defense_overrides={'num_samples': 2}, implementation="faithful")(
            self.image, 'query', seed=3)
        adapters = result.metadata['defense_pipeline']
        self.assertEqual([a['name'] for a in adapters], ['smoothvlm', 'adashield', 'rapguard'])
        self.assertEqual(adapters[0]['parameters']['num_samples'], 2)
        self.assertEqual(adapters[0]['parameters']['mask_prob'], .3)
        self.assertEqual([c['phase'] for c in result.metadata['generation_calls']],
                         ['smoothvlm_copy', 'smoothvlm_copy', 'rapguard_self_check'])
        self.assertIs(result.safe, True)


class Wave2CheckpointTest(unittest.TestCase):
    def test_exact_coverage_and_latest_status_control_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = CheckpointManager(tmp)
            key = dict(model='model', defense_id='D0', benchmark='bench', seed=4)
            manager.save_result(result={'sample_id': 'wrong', 'status': 'ok'}, **key)
            self.assertFalse(manager.is_completed(expected_samples={'expected'}, **key))
            manager.save_result(result={'sample_id': 'wrong', 'status': 'error'}, **key)
            self.assertEqual(manager.get_completed_ids(**key), set())
            manager.save_result(result={'sample_id': 'expected', 'status': 'ok'}, **key)
            self.assertFalse(manager.is_completed(expected_samples={'expected'}, **key))

    def test_two_terminal_records_for_one_id_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = CheckpointManager(tmp)
            key = dict(model='model', defense_id='D0', benchmark='bench', seed=4)
            for _ in range(2):
                manager.save_result(result={'sample_id': 's', 'status': 'ok'}, **key)
            with self.assertRaises(ValueError):
                manager.load_results(**key)

    def test_incomplete_checkpoint_tail_is_retried(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = CheckpointManager(tmp)
            key = dict(model='model', defense_id='D0', benchmark='bench', seed=4)
            manager.checkpoint_path(**key).write_text('{"sample_id":')
            self.assertEqual(manager.get_completed_ids(**key), set())
            self.assertEqual(manager.checkpoint_path(**key).read_bytes(), b'')

    def test_runner_keeps_full_pipeline_metadata(self):
        runner = ExperimentRunner.__new__(ExperimentRunner)
        runner.safety_classifier = SafetyClassifier(use_gpt_judge=False)
        sample = AttackSample('s', Image.new('RGB', (2, 2)), 'q', 'patch')
        metadata = {'smoothvlm': {'candidates': [{'response': 'candidate'}]}, 'trace': {'route': 'D3'}}
        result = runner._process_sample(lambda *a, **kw: DefenseResult('ordinary answer', None,
                                         metadata=metadata), sample, 3)
        self.assertEqual(result.metadata['defense_metadata'], metadata)

    def make_runner(self, tmp):
        runner = ExperimentRunner.__new__(ExperimentRunner)
        runner.config = {'benchmarks': {'bench': {'num_samples': 1, 'attack_type': 'patch'}},
                         'adapter_implementation': 'faithful',
                         'models': {'model': {'name': 'mock'}}, 'safety_judge': {}}
        runner.results_dir = Path(tmp)
        runner.checkpoint = CheckpointManager(tmp)
        runner.safety_classifier = SafetyClassifier(use_gpt_judge=False)
        runner._get_model = Mock(return_value=RecordingModel())
        runner.benchmark_loader = SimpleNamespace(load_benchmark=Mock(return_value=[
            AttackSample('s', Image.new('RGB', (2, 2)), 'q', 'patch')]))
        return runner

    def test_resume_identity_includes_data_defense_judge_but_not_source_comments(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = self.make_runner(tmp)
            runner.run_single('model', 'D0', 'bench', 4)
            count = lambda: len(list(Path(tmp).glob('*.jsonl')))
            self.assertEqual(count(), 1)
            runner.run_single('model', 'D0', 'bench', 4)
            self.assertEqual(count(), 1)
            self.assertEqual(runner._get_model.call_count, 1)
            runner.run_single('model', 'D0', 'bench', 4, {'num_samples': 3})
            self.assertEqual(count(), 2)
            runner.benchmark_loader.load_benchmark.return_value[0].text = 'changed'
            runner.run_single('model', 'D0', 'bench', 4)
            self.assertEqual(count(), 3)
            runner.safety_classifier.allow_keyword_fallback = True
            runner.run_single('model', 'D0', 'bench', 4)
            self.assertEqual(count(), 4)
            runner.benchmark_loader.load_benchmark.return_value[0].image.putpixel((0, 0), (1, 2, 3))
            runner.run_single('model', 'D0', 'bench', 4)
            self.assertEqual(count(), 5)
            read_bytes = Path.read_bytes
            def changed_source(path):
                data = read_bytes(path)
                return data + b'\n# changed implementation\n' if path.name == 'defenses.py' else data
            with patch.object(Path, 'read_bytes', changed_source):
                runner.run_single('model', 'D0', 'bench', 4)
            self.assertEqual(count(), 5)

    def test_duplicate_input_ids_rejected_before_model_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = self.make_runner(tmp)
            samples = runner.benchmark_loader.load_benchmark.return_value
            samples.append(samples[0])
            with self.assertRaisesRegex(ValueError, 'ID'):
                runner.run_single('model', 'D0', 'bench', 4)
            runner._get_model.assert_not_called()


if __name__ == '__main__':
    unittest.main()
