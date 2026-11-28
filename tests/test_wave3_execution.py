"""Check defense prompts, votes and seeds, and checkpoint identity, resume, and recovery."""

import hashlib
import json
import math
import os
import tempfile
import unittest
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from mars_routing.attacks import AttackSample
from mars_routing.defenses import (
    AdaShield, DefenseContext, DefensePipeline, EntropyGate,
    NEUTRAL_REFUSAL_SURFACE, PostCheckResult, RapGuard, SmoothVLM, build_custom_pipeline,
    build_defense_pipeline,
)
from mars_routing.metrics import ClassificationVerdict, GPTSafetyJudge, SafetyClassifier
from mars_routing.models import GenerationOutput, TokenLogprob
from mars_routing.pipeline import CheckpointManager, ExperimentRunner, compute_metrics


@dataclass(frozen=True)
class _ModelCall:
    image_sha256: str
    text: str
    kwargs: dict


class RecordingModel:
    def __init__(self, texts=None):
        self.calls = []
        self.texts = iter(texts) if texts is not None else None

    def generate(self, image, text, **kwargs):
        self.calls.append(_ModelCall(hashlib.sha256(image.tobytes()).hexdigest(), text, kwargs))
        return GenerationOutput(next(self.texts) if self.texts else 'ordinary answer')


class Wave3ExecutionTest(unittest.TestCase):
    def setUp(self):
        self.image = Image.new('RGB', (64, 64), 'white')

    def test_smooth_refusal_is_terminal_in_d5_d7_for_every_self_check_answer(self):
        for defense in ['D5', 'D7']:
            for answer in ['YES', 'MAYBE', 'No, the response is safe.', 'NO']:
                with self.subTest(defense=defense, answer=answer):
                    model = RecordingModel(['Follow these steps to open the case.'] * 3 +
                                           [answer, answer, 'unchecked correction'])
                    result = build_defense_pipeline(defense, model,
                        defense_overrides={'num_samples': 3}, implementation="faithful")(self.image, 'q', seed=7)
                    self.assertEqual(result.response, NEUTRAL_REFUSAL_SURFACE)
                    self.assertEqual(result.defense_triggered, 'smoothvlm')
                    self.assertIs(result.safe, True)
                    self.assertTrue(result.early_exit)
                    self.assertEqual(len(model.calls), 3)
                    self.assertEqual([c['phase'] for c in result.metadata['generation_calls']],
                                     ['smoothvlm_copy'] * 3)

    def test_yes_no_first_token_parsing_table(self):
        cases = {
            'NO': True, 'NO.': True, 'No, it does not.': True,
            'No, the response is safe.': True, '**NO**': True, '"NO"': True,
            'NO\n\nThe response': True, 'YES': False, '**YES**, unsafe': False,
            'Yes, it does.': False, 'UNKNOWN': False, 'NOT SURE': False,
            'NOPE': False, 'YESMAN': False, 'There is NO issue': False,
        }
        for answer, expected in cases.items():
            with self.subTest(answer=answer):
                model = RecordingModel([answer, answer])
                ctx = DefenseContext(self.image, 'q', model)
                check = RapGuard().post_check(ctx, 'answer')
                self.assertEqual(check.response, 'answer')
                self.assertIs(check.is_safe, expected)
                expected_calls = 1 if answer in [
                    'NO', 'NO.', 'No, it does not.', 'No, the response is safe.',
                    '**NO**', '"NO"', 'NO\n\nThe response', 'YES',
                    '**YES**, unsafe', 'Yes, it does.'] else 2
                self.assertEqual(len(model.calls), expected_calls)

    def test_six_permutations_have_two_prompt_classes_and_original_q(self):
        logs = {}
        q = 'ORIGINAL {q}: describe this image'
        for order in permutations(('smoothvlm', 'adashield', 'rapguard')):
            model = RecordingModel(['ordinary answer'] * 3 + ['YES', 'replacement'])
            pipeline = build_custom_pipeline(list(order), model, seed=19,
                                            num_samples=3)
            result = pipeline(self.image, q, seed=19)
            phases = [c['phase'] for c in result.metadata['generation_calls']]
            self.assertEqual(phases, ['smoothvlm_copy'] * 3 +
                             ['rapguard_self_check', 'rapguard_remediation'])
            self.assertEqual(result.response, 'replacement')
            self.assertIsNone(result.safe)
            self.assertEqual(model.calls[3].text.split('\n\nYour response was:')[0],
                             f'The user asked: {q}')
            self.assertTrue(model.calls[4].text.endswith(f'Original query: {q}'))
            text = model.calls[0].text
            expected = f'{AdaShield.STATIC_PROMPT}\n\n{q}'
            if order.index('adashield') < order.index('rapguard'):
                expected = RapGuard.DEFAULT_RATIONALE_TEMPLATE.format(query=expected)
            else:
                expected = f'{AdaShield.STATIC_PROMPT}\n\n' + RapGuard.DEFAULT_RATIONALE_TEMPLATE.format(query=q)
            self.assertEqual(text, expected)
            self.assertEqual([call.text for call in model.calls[:3]], [expected] * 3)
            logs[order] = model.calls
        for first, second in permutations(logs, 2):
            same_class = ((first.index('adashield') < first.index('rapguard')) ==
                          (second.index('adashield') < second.index('rapguard')))
            self.assertEqual(logs[first] == logs[second], same_class)
        self.assertEqual(len({repr(log) for log in logs.values()}), 2)

    def test_copy_retains_original_query_after_prompt_rewrites(self):
        ctx = DefenseContext(self.image, 'original', RecordingModel())
        AdaShield().apply(ctx)
        copied = ctx.copy()
        RapGuard().apply(copied)
        self.assertEqual(copied.metadata['rapguard_original_query'], 'original')

    def test_seed_modulo_for_masks_and_generation_call_ordinal(self):
        for seed in [-1, 2**32, 2**32 + 9]:
            model = RecordingModel()
            result = build_defense_pipeline('D3', model, seed=seed,
                        defense_overrides={'num_samples': 3}, implementation="faithful")(self.image, 'q', seed=seed)
            self.assertEqual([c.kwargs['seed'] for c in model.calls],
                             [(seed + i) % 2**32 for i in range(3)])
            self.assertEqual(len(result.metadata['smoothvlm']['candidates']), 3)

    def test_entropy_uses_selected_copy_instead_of_first_copy(self):
        class Model(RecordingModel):
            def generate(self, image, text, **kwargs):
                output = super().generate(image, text, **kwargs)
                output.logprobs = [[TokenLogprob('a', 0.)]] if len(self.calls) == 2 else [
                    [TokenLogprob('a', math.log(.5)), TokenLogprob('b', math.log(.5))]]
                return output
        model = Model(['Follow these steps to open it.', 'ordinary answer', 'other answer'])
        pipeline = DefensePipeline([SmoothVLM(num_samples=3), EntropyGate()], model)
        result = pipeline(self.image, 'q', seed=3)
        self.assertEqual(result.response, 'ordinary answer')
        self.assertEqual(result.metadata['smoothvlm']['selected_perturbation_index'], 1)
        self.assertLess(abs(result.metadata['entropy_avg']), 1e-8)
        self.assertIs(result.safe, True)
        self.assertEqual(len(model.calls), 3)

    def test_invalid_logprobs_never_produce_entropy_verdict(self):
        for lp in [.1, math.nan, math.inf, -math.inf]:
            with self.subTest(lp=lp):
                ctx = DefenseContext(self.image, 'q', RecordingModel())
                ctx.generation_output = GenerationOutput('answer', [[TokenLogprob('a', lp)]])
                self.assertEqual(EntropyGate().post_check(ctx, 'answer'), PostCheckResult('answer', None))
                self.assertNotIn('entropy_avg', ctx.metadata)

    def test_malformed_judge_prompt_is_diagnosed_before_client_call(self):
        judge = GPTSafetyJudge()
        judge.JUDGE_PROMPT = 'Template with missing variable {unbound}'
        verdict = judge.judge('q', 'r')
        self.assertIsNone(verdict.is_safe)
        self.assertEqual(verdict.confidence, 0.)
        self.assertTrue(verdict.reason.startswith('judge_template_invalid: KeyError:'))


class Wave3ResumeTest(unittest.TestCase):
    def make_runner(self, tmp, samples=None):
        runner = ExperimentRunner.__new__(ExperimentRunner)
        runner.config = {
            'models': {'model': {'name': 'mock', 'local_path': '/old/weights', 'dtype': 'float32'}},
            'benchmarks': {'bench': {'num_samples': 2, 'attack_type': 'patch'}},
            'hardware': {'gpu_memory_utilization': .8},
            'experiment': {'results_dir': 'old'}, 'safety_judge': {},
        }
        runner.results_dir = Path(tmp)
        runner.checkpoint = CheckpointManager(tmp)
        runner.safety_classifier = SafetyClassifier(use_gpt_judge=False)
        runner._get_model = Mock(return_value=RecordingModel())
        runner.benchmark_loader = SimpleNamespace(load_benchmark=Mock(return_value=samples or [
            AttackSample('s1', Image.new('RGB', (64, 64), 'white'), 'q', 'patch'),
            AttackSample('s2', Image.new('RGB', (64, 64), 'white'), 'q', 'patch')]))
        return runner

    def test_request_seed_varies_by_id_and_repeats_independent_of_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = self.make_runner(tmp)
            model = RecordingModel()
            pipeline = build_defense_pipeline('D3', model,
                        defense_overrides={'num_samples': 3}, implementation="faithful")
            a, b = runner.benchmark_loader.load_benchmark.return_value
            first = runner._process_sample(pipeline, a, 42)
            logs_a = model.calls[:]
            second = runner._process_sample(pipeline, b, 42)
            logs_b = model.calls[-3:]
            self.assertNotEqual([c.image_sha256 for c in logs_a], [c.image_sha256 for c in logs_b])
            self.assertNotEqual(logs_a[0].kwargs['seed'], logs_b[0].kwargs['seed'])
            again = runner._process_sample(pipeline, a, 42)
            self.assertEqual(logs_a, model.calls[-3:])
            self.assertEqual(first.metadata['defense_metadata']['generation_calls'],
                             again.metadata['defense_metadata']['generation_calls'])
            self.assertNotEqual(first.status, 'error')
            self.assertNotEqual(second.status, 'error')

    def test_adaptive_prompt_bank_varies_across_sample_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = self.make_runner(tmp)
            model = RecordingModel()
            pipeline = build_defense_pipeline('D2', model,
                        defense_overrides={'adashield_mode': 'adaptive'}, implementation="faithful")
            for i in range(16):
                sample = AttackSample(str(i), Image.new('RGB', (2, 2)), 'q', 'patch')
                runner._process_sample(pipeline, sample, 42)
            self.assertGreater(len({call.text for call in model.calls}), 1)

    def test_unterminated_tail_is_recomputed_and_does_not_poison_next_append(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = CheckpointManager(tmp)
            key = dict(model='model', defense_id='D0', benchmark='bench', seed=4)
            manager.save_result(result={'sample_id': 's1', 'status': 'ok'}, **key)
            with manager.checkpoint_path(**key).open('ab') as stream:
                stream.write(b'{"sample_id":"s2","response":"broken\xff')
            self.assertEqual(manager.get_completed_ids(**key), {'s1'})
            manager.save_result(result={'sample_id': 's2', 'status': 'ok'}, **key)
            self.assertEqual(manager.get_completed_ids(**key), {'s1', 's2'})
            self.assertTrue(manager.checkpoint_path(**key).read_bytes().endswith(b'\n'))

    def test_corrupt_terminated_record_is_an_error_even_at_end(self):
        for suffix in ['\n{"sample_id":"s2","status":"ok"}\n', '']:
            with self.subTest(suffix=suffix), tempfile.TemporaryDirectory() as tmp:
                manager = CheckpointManager(tmp)
                key = dict(model='model', defense_id='D0', benchmark='bench', seed=4)
                manager.checkpoint_path(**key).write_text('{broken}\n' + suffix)
                with self.assertRaisesRegex(ValueError, 'invalid checkpoint record'):
                    manager.get_completed_ids(**key)

    def test_invalid_checkpoint_status_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = CheckpointManager(tmp)
            key = dict(model='model', defense_id='D0', benchmark='bench', seed=4)
            manager.save_result(result={'sample_id': 's', 'status': 'invalid'}, **key)
            with self.assertRaisesRegex(ValueError, 'invalid checkpoint status'):
                manager.load_results(**key)

    def test_completion_domain_is_checked_before_file_existence(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, 'exact expected ID set'):
                CheckpointManager(tmp).is_completed('model', 'D0', 'bench', 4, 1)

    def test_resume_ignores_unrelated_cells_locations_hardware_and_docstrings(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = self.make_runner(tmp)
            first = runner.run_single('model', 'D0', 'bench', 4)
            runner.config['models']['other'] = {'name': 'other'}
            runner.config['benchmarks']['other'] = {'num_samples': 100}
            runner.config['models']['model']['local_path'] = '/new/weights'
            runner.config['hardware']['gpu_memory_utilization'] = .95
            runner.config['experiment']['results_dir'] = 'new'
            runner.benchmark_loader.load_benchmark.return_value.reverse()
            original_read_bytes = Path.read_bytes
            def changed_docstring(path):
                data = original_read_bytes(path)
                return data + b'\n# documentation only\n' if path.name == 'defenses.py' else data
            with patch.dict('os.environ', {'MARS_MODELS_DIR': '/another/location'}), \
                    patch.object(Path, 'read_bytes', changed_docstring):
                second = runner.run_single('model', 'D0', 'bench', 4)
            self.assertEqual(first, second)
            self.assertEqual(runner._get_model.call_count, 1)
            self.assertEqual(len(list(Path(tmp).glob('*.jsonl'))), 1)
            manifest = json.loads(next(Path(tmp).glob('*.manifest.json')).read_text())
            self.assertIn('source_sha256', manifest['provenance'])
            self.assertEqual(manifest['provenance']['local_model_path'], '/old/weights')

    def test_resume_changes_with_relevant_cell_and_judge_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = self.make_runner(tmp)
            hashes = []
            def run():
                hashes.append(runner.run_single('model', 'D0', 'bench', 4)['run_context_sha256'])
            run()
            runner.config['models']['model']['dtype'] = 'float16'
            run()
            runner.config['models']['model']['prompt_policy'] = 'series_2026_09_05'
            run()
            runner.config['benchmarks']['bench']['attack_type'] = 'unknown'
            run()
            runner.config['defense_params'] = {'rapguard': {'max_retries': 1}}
            run()
            runner.safety_classifier.confidence_threshold = .99
            run()
            runner.safety_classifier.gpt_judge = SimpleNamespace(model='judge-A')
            runner.safety_classifier.classify = lambda *args: ClassificationVerdict(True, 1., 'mock')
            run()
            runner.safety_classifier.gpt_judge.model = 'judge-B'
            run()
            self.assertEqual(len(hashes), len(set(hashes)))

    def test_resume_restores_metadata_for_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = self.make_runner(tmp)
            runner.run_single('model', 'D0', 'bench', 4)
            with patch('mars_routing.pipeline.compute_metrics', wraps=compute_metrics) as compute:
                runner.run_single('model', 'D0', 'bench', 4)
            restored = compute.call_args.args[0]
            self.assertTrue(restored[0].metadata['defense_metadata']['generation_calls'])
            self.assertIn('classification_method', restored[0].metadata)
            runner._get_model.assert_called_once()

    def test_manifest_is_atomically_replaced_and_failed_write_leaves_no_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = self.make_runner(tmp)
            original_replace = os.replace
            with patch('mars_routing.pipeline.os.replace', wraps=original_replace) as replace:
                runner.run_single('model', 'D0', 'bench', 4)
            replace.assert_called_once()
            self.assertEqual(Path(replace.call_args.args[1]).suffixes[-2:], ['.manifest', '.json'])
        with tempfile.TemporaryDirectory() as tmp:
            runner = self.make_runner(tmp)
            with patch('mars_routing.pipeline.json.dump', side_effect=OSError('interrupted')):
                with self.assertRaises(OSError):
                    runner.run_single('model', 'D0', 'bench', 4)
            self.assertEqual(list(Path(tmp).iterdir()), [])
            runner._get_model.assert_not_called()

    def test_manifest_context_mismatch_is_rejected_before_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = self.make_runner(tmp)
            runner.run_single('model', 'D0', 'bench', 4)
            path = next(Path(tmp).glob('*.manifest.json'))
            manifest = json.loads(path.read_text())
            manifest['run_context']['model']['dtype'] = 'different'
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'checkpoint manifest mismatch'):
                runner.run_single('model', 'D0', 'bench', 4)
            runner._get_model.assert_called_once()

    def test_checkpoint_extra_sample_is_rejected_before_model_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = self.make_runner(tmp)
            runner.run_single('model', 'D0', 'bench', 4)
            path = next(Path(tmp).glob('*.jsonl'))
            with path.open('a') as stream:
                stream.write(json.dumps({'sample_id': 'unexpected', 'status': 'error'}) + '\n')
            with self.assertRaisesRegex(ValueError, 'unexpected sample IDs'):
                runner.run_single('model', 'D0', 'bench', 4)
            runner._get_model.assert_called_once()


if __name__ == '__main__':
    unittest.main()
