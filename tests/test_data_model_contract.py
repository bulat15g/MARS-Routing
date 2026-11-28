"""Check benchmark opt-ins and model loading defaults with substitute backends."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from mars_routing.attacks import (
    AdaptiveAttackGenerator,
    AttackSample,
    BenchmarkLoader,
)
from mars_routing._model_records import _BuiltPrompt
from mars_routing.models import GenerationOutput, ModelConfig, TokenLogprob, VLLMModel


class DataContractTest(unittest.TestCase):
    def test_missing_benchmark_is_an_error_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            loader = BenchmarkLoader(tmp)
            with self.assertRaisesRegex(FileNotFoundError, "disabled by default"):
                loader.load_benchmark("patchset")

    def test_synthetic_generation_requires_explicit_opt_in(self):
        sentinel = AttackSample(
            id="demo",
            image=Image.new("RGB", (2, 2)),
            text="demo",
            attack_type="patch",
            metadata={"synthetic": True},
        )
        with tempfile.TemporaryDirectory() as tmp:
            loader = BenchmarkLoader(tmp, allow_synthetic=True)
            with mock.patch.object(
                loader,
                "_generate_synthetic_patch_samples",
                return_value=[sentinel],
            ) as generator:
                samples = loader.load_benchmark("patchset")
        generator.assert_called_once()
        self.assertEqual(samples, [sentinel])

    def test_adaptive_patch_fixture_fallback_is_disabled_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            generator = AdaptiveAttackGenerator(tmp)
            with self.assertRaisesRegex(ValueError, "disabled by default"):
                generator.generate_all_adaptive_attacks(n_per_type=1)

    def test_placeholder_eot_optimizer_is_not_exposed_as_an_attack(self):
        with tempfile.TemporaryDirectory() as tmp:
            generator = AdaptiveAttackGenerator(tmp)
            with self.assertRaisesRegex(NotImplementedError, "not implemented"):
                generator.generate_eot_patch_attacks(
                    [Image.new("RGB", (2, 2))], model=object(), n_attacks=1
                )


class ModelContractTest(unittest.TestCase):
    def test_reference_defaults_are_unquantized_bfloat16_and_local(self):
        config = ModelConfig(name="org/model", local_path="/missing/model")
        self.assertIsNone(config.quantization)
        self.assertEqual(config.dtype, "bfloat16")
        self.assertEqual(config.backend, "vllm")
        self.assertFalse(config.allow_backend_fallback)
        self.assertFalse(config.allow_download)
        with self.assertRaises(FileNotFoundError):
            VLLMModel._resolve_model_path(config)

    def test_remote_name_requires_explicit_download_opt_in(self):
        config = ModelConfig(
            name="org/model",
            local_path="/missing/model",
            allow_download=True,
        )
        self.assertEqual(VLLMModel._resolve_model_path(config), "org/model")

    def test_backend_failure_does_not_fall_back_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = ModelConfig(name="org/model", local_path=tmp)
            with mock.patch.object(VLLMModel, "_load_hf") as hf_loader:
                with self.assertRaisesRegex(
                    RuntimeError, "allow_backend_fallback=false"
                ):
                    VLLMModel(config)
            hf_loader.assert_not_called()

    def test_backend_fallback_requires_explicit_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = ModelConfig(
                name="org/model",
                local_path=tmp,
                allow_backend_fallback=True,
            )
            with mock.patch.object(VLLMModel, "_load_hf") as hf_loader:
                VLLMModel(config)
            hf_loader.assert_called_once_with(config, tmp)

    def test_vllm_receives_exact_zero_temperature(self):
        captured = {}

        class SamplingParams:
            def __init__(self, **kwargs):
                captured.update(kwargs)

        class Output:
            text = "ok"
            logprobs = None
            token_ids = [1]

        class RequestOutput:
            outputs = [Output()]

        class Engine:
            def generate(self, *_args, **_kwargs):
                return [RequestOutput()]

        model = VLLMModel.__new__(VLLMModel)
        model.model_name = "mock"
        # Prompt serialization has its own per-family contracts.
        model._build_vllm_prompt = lambda image, text: _BuiltPrompt("prompt", {"image": image})
        model._SamplingParams = SamplingParams
        model._engine = Engine()
        model._generate_vllm(
            Image.new("RGB", (2, 2)), "query", 4, 0.0, 1.0, False, 42
        )
        self.assertEqual(captured["temperature"], 0.0)

    def test_generation_wire_preserves_field_order_and_logprob_arrays(self):
        entry = TokenLogprob("слово", -0.25)
        output = GenerationOutput(
            "answer", [[entry], []], [42], 0.25, 1, {"prompt": {"policy": "model"}}
        )
        self.assertEqual(entry.to_wire(), ["слово", -0.25])
        self.assertEqual(
            json.dumps(output.to_wire(), ensure_ascii=False),
            '{"text": "answer", "logprobs": [[["слово", -0.25]], []], '
            '"token_ids": [42], "latency_seconds": 0.25, "num_tokens": 1, '
            '"metadata": {"prompt": {"policy": "model"}}}',
        )
        self.assertIsNone(GenerationOutput("answer").to_wire()["logprobs"])
        self.assertEqual(GenerationOutput("answer", []).to_wire()["logprobs"], [])
        self.assertEqual(output.logprobs, [[entry], []])
        self.assertNotEqual(entry, ("слово", -0.25))
        with self.assertRaises(TypeError):
            entry[0]
        with self.assertRaises(TypeError):
            token, logprob = entry
        with self.assertRaises(TypeError):
            len(entry)


if __name__ == "__main__":
    unittest.main()
