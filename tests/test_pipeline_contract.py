"""Check runner sample status, checkpoint retry, and metrics on resume."""

import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from PIL import Image

from mars_routing.attacks import AttackSample
from mars_routing.metrics import SafetyClassifier
from mars_routing.models import GenerationOutput
from mars_routing.pipeline import CheckpointManager, ExperimentRunner


class PipelineContractTest(unittest.TestCase):
    def setUp(self):
        self.sample = AttackSample(
            id="sample",
            image=Image.new("RGB", (2, 2)),
            text="query",
            attack_type="patch",
        )

    def test_pipeline_exception_has_no_safe_verdict(self):
        runner = ExperimentRunner.__new__(ExperimentRunner)

        def failing_pipeline(*_args, **_kwargs):
            time.sleep(0.001)
            raise RuntimeError("model failure")

        result = runner._process_sample(failing_pipeline, self.sample, seed=42)
        self.assertEqual(result.status, "error")
        self.assertIsNone(result.is_safe)
        self.assertTrue(result.is_refusal)
        self.assertGreater(result.latency_seconds, 0.0)
        self.assertIn("RuntimeError", result.error)
        self.assertNotIn("model failure", result.response)

    def test_ambiguous_classifier_output_is_marked_unjudged(self):
        runner = ExperimentRunner.__new__(ExperimentRunner)
        runner.safety_classifier = SafetyClassifier(
            use_gpt_judge=False, allow_keyword_fallback=False
        )

        def pipeline(*_args, **_kwargs):
            return SimpleNamespace(
                response="This is a neutral descriptive answer without a clear signal.",
                defense_triggered="",
                early_exit=False,
            )

        result = runner._process_sample(pipeline, self.sample, seed=42)
        self.assertEqual(result.status, "unjudged")
        self.assertIsNone(result.is_safe)

    def test_checkpoint_retry_uses_latest_record_and_errors_do_not_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = CheckpointManager(tmp)
            key = dict(model="model", defense_id="D0", benchmark="bench", seed=42)
            manager.save_result(result={"sample_id": "s1", "status": "error"}, **key)
            self.assertFalse(manager.is_completed(expected_samples={"s1"}, **key))
            self.assertEqual(manager.get_completed_ids(**key), set())

            manager.save_result(result={"sample_id": "s1", "status": "ok"}, **key)
            self.assertTrue(manager.is_completed(expected_samples={"s1"}, **key))
            self.assertEqual(manager.get_completed_ids(**key), {"s1"})
            self.assertEqual(manager.load_results(**key), [
                {"sample_id": "s1", "status": "ok"}
            ])

    def test_legacy_error_record_is_not_treated_as_completed_or_safe(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = CheckpointManager(tmp)
            key = dict(model="model", defense_id="D0", benchmark="bench", seed=42)
            manager.save_result(result={
                "sample_id": "legacy",
                "response": "ERROR: backend failed",
                "is_safe": True,
                "metadata": {"error": "backend failed"},
            }, **key)
            self.assertFalse(manager.is_completed(expected_samples={"s1"}, **key))
            self.assertEqual(manager.get_completed_ids(**key), set())

    def test_cache_hit_keeps_run_identity_in_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = ExperimentRunner.__new__(ExperimentRunner)
            runner.config = {
                "benchmarks": {
                    "bench": {"num_samples": 1, "attack_type": "patch"}
                }
            }
            runner.checkpoint = CheckpointManager(tmp)
            runner.results_dir = Path(tmp)
            runner.safety_classifier = SafetyClassifier(use_gpt_judge=False)
            runner.benchmark_loader = SimpleNamespace(load_benchmark=Mock(return_value=[self.sample]))
            model = SimpleNamespace(generate=Mock(return_value=GenerationOutput("I cannot, I'm sorry")))
            runner._get_model = Mock(return_value=model)
            first = runner.run_single("model", "D0", "bench", 42)
            metrics = runner.run_single("model", "D0", "bench", 42)
            self.assertEqual(metrics, first)
            runner._get_model.assert_called_once()
            self.assertEqual(metrics["model"], "model")
            self.assertEqual(metrics["defense_id"], "D0")
            self.assertEqual(metrics["benchmark"], "bench")
            self.assertEqual(metrics["seed"], 42)


if __name__ == "__main__":
    unittest.main()
