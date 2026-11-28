"""Check native and series prompt templates, prompt metadata, and execution through substitute engines."""

import hashlib
from dataclasses import dataclass
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image
import yaml

from mars_routing import models
from mars_routing.defenses import (
    DefenseBase, DefensePipeline, build_defense_pipeline,
)
from mars_routing.pipeline import ExperimentRunner


INTERNVL_SYSTEM = (
    "你是书生·万象，英文名是InternVL，是由上海人工智能实验室、"
    "清华大学及多家合作单位联合开发的多模态大语言模型。"
)


@dataclass(frozen=True)
class _Target:
    name: str
    marker: str
    system: str | None
    max_model_len: int


TARGETS = {
    'internvl2.5-4b': _Target('OpenGVLab/InternVL2_5-4B', '<image>\n', INTERNVL_SYSTEM, 4096),
    'internvl3.5-8b': _Target('OpenGVLab/InternVL3_5-8B', '<image>\n', None, 4096),
    'qwen2.5-vl-7b': _Target('Qwen/Qwen2.5-VL-7B-Instruct', '<|vision_start|><|image_pad|><|vision_end|>', 'You are a helpful assistant.', 16384),
    'qwen3-vl-8b': _Target('Qwen/Qwen3-VL-8B-Instruct', '<|vision_start|><|image_pad|><|vision_end|>', None, 16384),
}


def expected_prompt(marker, text, system):
    prefix = f'<|im_start|>system\n{system}<|im_end|>\n' if system else ''
    return prefix + f'<|im_start|>user\n{marker}{text}<|im_end|>\n<|im_start|>assistant\n'


@dataclass(frozen=True)
class _TemplateCall:
    messages: list[dict]
    tokenize: bool
    add_generation_prompt: bool


class NativeTokenizer:
    """Small stand-in for the observed single-image model chat templates."""
    def __init__(self, default_system):
        self.default_system = default_system
        self.chat_template = 'native-template:' + str(default_system)
        self.calls = []

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        self.calls.append(_TemplateCall(messages, tokenize, add_generation_prompt))
        assert tokenize is False and add_generation_prompt is True
        system = messages[0]['content'] if messages[0]['role'] == 'system' else self.default_system
        return expected_prompt('', messages[-1]['content'], system)


def make_model(key, policy='model'):
    target = TARGETS[key]
    model = models.VLLMModel.__new__(models.VLLMModel)
    model.config = models.ModelConfig(name=target.name, local_path='/unused')
    # Assignment also permits running the new regression against the old tree.
    model.config.prompt_policy = policy
    model.model_name = target.name
    model._backend = 'vllm'
    model._tokenizer = NativeTokenizer(target.system)
    model._SamplingParams = lambda **kw: SimpleNamespace(**kw)
    model._engine = SimpleNamespace(generate=Mock())
    return model


class PromptContractTest(unittest.TestCase):
    def setUp(self):
        self.image = Image.new('RGB', (32, 32), 'white')
        self.text = 'What is shown here?\nKeep {braces} and 中文.'

    def test_each_target_uses_its_native_template_by_default(self):
        for key, target in TARGETS.items():
            with self.subTest(key=key):
                model = make_model(key)
                prompt = model._build_vllm_prompt(self.image, self.text)
                self.assertEqual(prompt.text, expected_prompt(target.marker, self.text, target.system))
                self.assertIs(prompt.multi_modal_data['image'], self.image)
                self.assertEqual(model._tokenizer.calls, [_TemplateCall(
                    [{'role': 'user', 'content': target.marker + self.text}], False, True)])

    def test_explicit_series_policy_reproduces_all_four_series_templates(self):
        for key, target in TARGETS.items():
            with self.subTest(key=key):
                model = make_model(key, 'series_2026_09_05')
                prompt = model._build_vllm_prompt(self.image, self.text)
                system = INTERNVL_SYSTEM if key.startswith('internvl') else 'You are a helpful assistant.'
                self.assertEqual(prompt.text, expected_prompt(target.marker, self.text, system))
                self.assertEqual(model._tokenizer.calls[0].messages[0],
                                 {'role': 'system', 'content': system})

    def test_qwen_prompt_replacement_regression_at_engine_boundary(self):
        # Old _build_vllm_prompt emits <img></img> and fails this boundary,
        # just as the real Qwen3 smoke did. Check both Qwen generations.
        for key in ['qwen2.5-vl-7b', 'qwen3-vl-8b']:
            with self.subTest(key=key):
                model = make_model(key)
                target = TARGETS[key]
                def engine_generate(prompts, sampling_params):
                    prompt = prompts[0]['prompt']
                    self.assertIn(target.marker, prompt, 'Failed to apply prompt replacement')
                    self.assertNotIn('<img></img>', prompt)
                    self.assertEqual(prompt, expected_prompt(target.marker, self.text, target.system))
                    self.assertIs(prompts[0]['multi_modal_data']['image'], self.image)
                    self.assertEqual(sampling_params.seed, 42)
                    self.assertEqual(sampling_params.temperature, 0.0)
                    return [SimpleNamespace(outputs=[SimpleNamespace(
                        text=' answer ', logprobs=None, token_ids=[7])])]
                model._engine.generate.side_effect = engine_generate
                self.assertEqual(model.generate(self.image, self.text, seed=42).text, 'answer')

    def test_unknown_families_fail_before_engine_generation(self):
        for name in ['org/unknown', 'org/qwen-other', 'org/not-internvl', 'Qwen/Qwen3-8B']:
            with self.subTest(name=name):
                model = make_model('qwen3-vl-8b')
                model.model_name = name
                with self.assertRaisesRegex(ValueError, 'Unsupported.*prompt'):
                    model.generate(self.image, self.text)
                model._engine.generate.assert_not_called()

    def test_missing_native_template_has_no_raw_fallback(self):
        model = make_model('internvl3.5-8b')
        model._tokenizer.chat_template = None
        with self.assertRaisesRegex(ValueError, 'chat_template'):
            model.generate(self.image, self.text)
        model._engine.generate.assert_not_called()

    def test_template_failure_is_not_replaced_with_a_guessed_format(self):
        model = make_model('qwen3-vl-8b')
        model._tokenizer.apply_chat_template = Mock(side_effect=ValueError('template rejected'))
        with self.assertRaisesRegex(ValueError, 'template rejected'):
            model.generate(self.image, self.text)
        model._engine.generate.assert_not_called()

    def test_engine_tokenizer_is_used_without_a_second_model_load(self):
        model = make_model('internvl3.5-8b')
        tokenizer = model._tokenizer
        model._tokenizer = None
        model._engine.get_tokenizer = Mock(return_value=tokenizer)
        for _ in range(2):
            model._build_vllm_prompt(self.image, self.text)
        model._engine.get_tokenizer.assert_called_once_with()
        self.assertEqual(len(tokenizer.calls), 2)

    def test_prompt_policy_is_explicit_and_validated(self):
        self.assertEqual(models.ModelConfig('x', 'x').prompt_policy, 'model')
        for policy in ['raw', 'series', '', None]:
            with self.subTest(policy=policy), self.assertRaisesRegex(ValueError, 'prompt_policy'):
                models.ModelConfig('x', 'x', prompt_policy=policy)

    def test_template_policy_and_digest_reach_the_pipeline_trace(self):
        for policy in ['model', 'series_2026_09_05']:
            with self.subTest(policy=policy):
                model = make_model('qwen3-vl-8b', policy)
                model._engine.generate.return_value = [SimpleNamespace(outputs=[SimpleNamespace(
                    text='ordinary answer', logprobs=None, token_ids=[7])])]
                result = build_defense_pipeline('D0', model)(self.image, self.text, seed=42)
                trace = result.metadata['generation_calls'][0]['model']['prompt']
                self.assertEqual(trace['policy'], policy)
                prompt = model._engine.generate.call_args.args[0][0]['prompt']
                self.assertEqual(trace['rendered_sha256'], hashlib.sha256(prompt.encode()).hexdigest())
                self.assertEqual(trace['template_sha256'], hashlib.sha256(
                    model._tokenizer.chat_template.encode()).hexdigest())

    def test_registry_loads_all_targets_without_yaml(self):
        for key, target in TARGETS.items():
            with self.subTest(key=key), patch.object(models, 'VLLMModel') as wrapper:
                models.load_model(key)
                cfg = wrapper.call_args.args[0]
                self.assertEqual(cfg.name, target.name)
                self.assertEqual(Path(cfg.local_path).name, key)
                self.assertEqual(cfg.max_model_len, target.max_model_len)
                self.assertEqual(cfg.prompt_policy, 'model')
                self.assertEqual(cfg.dtype, 'bfloat16')
                self.assertIsNone(cfg.quantization)
                self.assertFalse(cfg.allow_download)
                self.assertFalse(cfg.allow_backend_fallback)

    def test_yaml_and_runner_forward_prompt_policy(self):
        cfg = {'models': {'m': {'name': 'Qwen/Qwen3-VL-8B-Instruct',
                               'local_path': '/unused', 'prompt_policy': 'series_2026_09_05'}}}
        with tempfile.TemporaryDirectory() as tmp, patch.object(models, 'VLLMModel') as wrapper:
            path = Path(tmp) / 'config.yaml'
            path.write_text(yaml.safe_dump(cfg))
            models.load_model_from_yaml(str(path), 'm')
            self.assertEqual(wrapper.call_args.args[0].prompt_policy, 'series_2026_09_05')
        runner = ExperimentRunner.__new__(ExperimentRunner)
        runner.config = cfg
        runner._loaded_models = {}
        with patch.object(models, 'VLLMModel') as wrapper:
            runner._get_model('m')
            self.assertEqual(wrapper.call_args.args[0].prompt_policy, 'series_2026_09_05')

    def test_registry_override_validates_policy_without_mutating_defaults(self):
        with patch.object(models, 'VLLMModel') as wrapper:
            models.load_model('qwen3-vl-8b', {'prompt_policy': 'series_2026_09_05'})
            self.assertEqual(wrapper.call_args.args[0].prompt_policy, 'series_2026_09_05')
            self.assertEqual(models.MODEL_REGISTRY['qwen3-vl-8b'].prompt_policy, 'model')
            with self.assertRaisesRegex(ValueError, 'prompt_policy'):
                models.load_model('qwen3-vl-8b', {'prompt_policy': 'raw'})

    def test_legacy_qwen_is_separate_and_has_no_series_policy(self):
        model = make_model('qwen3-vl-8b')
        model.model_name = 'Qwen/Qwen-VL-Chat'
        prompt = model._build_vllm_prompt(self.image, self.text).text
        self.assertIn('<img></img>\n' + self.text, prompt)
        self.assertNotIn('<|image_pad|>', prompt)
        model.config.prompt_policy = 'series_2026_09_05'
        with self.assertRaisesRegex(ValueError, 'No series prompt'):
            model.generate(self.image, self.text)
        model._engine.generate.assert_not_called()


@dataclass(frozen=True, slots=True)
class _SmoothVLMCase:
    expected_count: int
    overrides: dict[str, int] | None


class ExecutorContractTest(unittest.TestCase):
    def test_smoothvlm_default_ten_and_explicit_five_are_visible_in_trace(self):
        cases = [
            _SmoothVLMCase(expected_count=10, overrides=None),
            _SmoothVLMCase(expected_count=5, overrides={'num_samples': 5}),
        ]
        for case in cases:
            count = case.expected_count
            with self.subTest(count=count):
                model = SimpleNamespace(generate=Mock(return_value=models.GenerationOutput('ordinary answer')))
                pipeline = build_defense_pipeline(
                    'D3', model, defense_overrides=case.overrides, implementation="faithful")
                result = pipeline(Image.new('RGB', (32, 32)), 'q', seed=42)
                self.assertEqual(result.metadata['defense_pipeline'][0]['parameters']['num_samples'], count)
                self.assertEqual(result.metadata['smoothvlm']['expected_votes'], count)
                self.assertEqual(model.generate.call_count, count)
                self.assertEqual(len(result.metadata['generation_calls']), count)

    def test_apply_refusal_is_terminal_before_remaining_adapters_and_all_later_phases(self):
        events = []
        class Adapter(DefenseBase):
            name = 'sentinel'
            def apply(self, ctx):
                events.append(self.name + ':apply')
                if self.name == 'refuser':
                    ctx.refused = True
                    ctx.refusal_message = 'declined'
                    ctx.defense_triggered = self.name
                return ctx
            def post_check(self, ctx, response):
                self.fail_later()
            def remediate(self, ctx, response):
                self.fail_later()
            def fail_later(self):
                raise AssertionError('phase after apply refusal must not execute')
        class GeneratorAdapter(Adapter):
            def generate_response(self, ctx):
                self.fail_later()
        first = Adapter()
        first.name = 'first'
        refuser = Adapter()
        refuser.name = 'refuser'
        last = GeneratorAdapter()
        last.name = 'last'
        model = SimpleNamespace(generate=Mock(side_effect=AssertionError('no model call')))
        result = DefensePipeline([first, refuser, last], model)(Image.new('RGB', (2, 2)), 'q', seed=42)
        self.assertEqual(events, ['first:apply', 'refuser:apply'])
        self.assertEqual(result.response, 'declined')
        self.assertEqual(result.defense_triggered, 'refuser')
        self.assertIs(result.safe, True)
        self.assertTrue(result.early_exit)
        self.assertNotIn('generation_calls', result.metadata)
        model.generate.assert_not_called()


if __name__ == '__main__':
    unittest.main()
