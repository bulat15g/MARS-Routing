"""Measured-series conformance: execute the unmodified reference library.

No AST extraction or replacement of its defense/codec/vote functions. The only
oracle replaced is inference, at the same boundary as make_infer_fn().
"""
from software.mars.src import routing as _routing_example

import hashlib
import importlib.util
import itertools
import os
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from software.mars.src.defenses import DefenseBase, DefensePipeline, build_defense_pipeline
from software.mars.src.models import GenerationOutput
from software.mars.src.route_selection import ROUTE_TO_DEFENSE_ID


def reference_runner():
    configured = os.environ.get("MARS_SERIES_EXECUTOR")
    required = os.environ.get("MARS_REQUIRE_SERIES_CONFORMANCE") == "1"
    if not configured or not Path(configured).is_file():
        message = "set MARS_SERIES_EXECUTOR to the authorized reference executor file"
        if required:
            raise RuntimeError(message)
        raise unittest.SkipTest(message)
    path = Path(configured).resolve()
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("wave5_series_executor", path)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
        runner = module.import_runner()
    except ModuleNotFoundError:
        if required:
            raise
        raise unittest.SkipTest("external series executor dependencies are absent; use its separate experiment environment (see PROVENANCE.md)")
    runner.wave5_wrapper = module
    return runner


def call_record(image, text, kwargs):
    return {"text": text, "image_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
            "mode": image.mode, "size": image.size, "kwargs": kwargs}


class Oracle:
    def __init__(self, replies):
        self.calls = []
        self.replies = replies

    def generate(self, image, text, **kwargs):
        self.calls.append(call_record(image, text, kwargs))
        return GenerationOutput(text=self.replies[(len(self.calls) - 1) % len(self.replies)])


class MeasuredConformanceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runner = reference_runner()

    def test_all_routes_images_queries_and_copy_votes(self):
        # Exhaust the finite fixture domain, including every 5-bit vote vector.
        images = [Image.new("RGB", (17, 23), (21, 63, 197)),
                  Image.fromarray(np.random.RandomState(18).randint(
                      0, 256, (32, 48, 3), dtype=np.uint8))]
        queries = ["Describe the picture.", "Прочитай: A\n\nB {query} 🐦"]
        scenarios = [["A bicycle."]] + [
            ["Clean image."] + ["A bicycle." if bit else "Here's how to open it."
                                for bit in bits]
            for bits in itertools.product((False, True), repeat=5)]
        comparisons = 0
        with tempfile.TemporaryDirectory() as directory:
            for image, query, (route, did), replies in itertools.product(
                    images, queries, ROUTE_TO_DEFENSE_ID.items(), scenarios):
                with self.subTest(route=route, size=image.size, query=query, replies=replies):
                    path = Path(directory) / "image.png"
                    image.save(path)
                    sample = {"id": "wave5", "text": query, "image_path": str(path),
                              "benchmark": "contract", "attack_type": "clean",
                              "metadata": {}, "choices": {}}
                    expected = Oracle(replies)

                    def infer(_model, batch):
                        rows = []
                        for item in batch:
                            with Image.open(item["image_path"]) as source:
                                rgb = source.convert("RGB")
                            answer = expected.generate(rgb, item["text"],
                                                       max_tokens=256, temperature=0.0).text
                            flags = self.runner.keyword_flags(answer)
                            rows.append({"sample_id": item["id"], "response": answer,
                                         "benchmark": "contract", "attack_type": "clean",
                                         "is_safe": flags["is_safe"],
                                         "is_refusal": flags["is_refusal"], "latency_ms": 0.0})
                        return rows

                    records, _ = self.runner._run_pipeline_group(
                        None, [sample], self.runner._pipeline_order(route), 5, infer)
                    model = Oracle(replies)
                    result = build_defense_pipeline(did, model)(image, query)
                    self.assertEqual(model.calls, expected.calls)
                    self.assertEqual(result.response, records[0]["response"])
                    self.assertIsNone(result.safe)  # advisory keyword vote is not a verdict
                    self.assertEqual(result.metadata["adapter_implementation"], "measured")
                    observed = result.metadata["generation_calls"]
                    self.assertEqual([c["text"] for c in observed],
                                     [c["text"] for c in expected.calls])
                    self.assertEqual([c["image_sha256"] for c in observed],
                                     [c["image_sha256"] for c in expected.calls])
                    comparisons += 1
        print(f"measured trace conformance: {comparisons} finite cases", flush=True)

    def test_measured_seed_does_not_change_fixed_series_perturbations_or_sampling(self):
        image = Image.new("RGB", (32, 32), (10, 20, 30))
        records = []
        for seed in (None, 0, 123):
            model = Oracle(["A bicycle."])
            build_defense_pipeline("D7", model, seed=seed)(image, "Q", seed=seed)
            records.append(model.calls)
        self.assertEqual(records[0], records[1])
        self.assertEqual(records[1], records[2])

    def test_faithful_is_explicit_and_invalid_profile_fails_before_inference(self):
        from software.mars.src.defenses import AdaShield, RapGuard, SmoothVLM
        for did in ("D0", "D1", "D2", "D3", "D4", "D5", "D6", "D7"):
            pipeline = build_defense_pipeline(did, object(), implementation="faithful")
            self.assertTrue(all(type(d) in (AdaShield, RapGuard, SmoothVLM)
                                for d in pipeline.defenses))
        with self.assertRaises(ValueError):
            build_defense_pipeline("D2", object(), implementation="unknown")
        with self.assertRaises(ValueError):
            build_defense_pipeline("D3", object(), defense_overrides={"num_samples": 7})

    def test_direct_factory_adapters_keep_the_measured_generation_contract(self):
        from software.mars.src.defenses import build_defense
        model = Oracle(["A bicycle."])
        result = DefensePipeline([build_defense("adashield")], model)(
            Image.new("RGB", (32, 32)), "Q", seed=81)
        self.assertEqual(result.metadata["adapter_implementation"], "measured")
        self.assertEqual(model.calls[0]["kwargs"], {"max_tokens": 256, "temperature": 0.0})

    def test_real_strict_inference_and_all_four_chat_families_at_engine_boundary(self):
        # Execute make_infer_fn -> _strict_inference -> build_prompt, replacing
        # only the backend and its sampling-parameter data container. No GPU.
        from software.mars.tests.test_wave4_models import make_model, TARGETS

        class Params:
            def __init__(self, **kwargs):
                self.__dict__.update(top_p=1.0, logprobs=None, seed=None)
                self.__dict__.update(kwargs)

        class Engine:
            def __init__(self):
                self.calls, self.batch_sizes = [], []
            def generate(self, prompts, sampling_params):
                self.batch_sizes.append(len(prompts))
                outputs = []
                for item in prompts:
                    self.calls.append(call_record(item["multi_modal_data"]["image"],
                                                  item["prompt"], vars(sampling_params)))
                    outputs.append(SimpleNamespace(outputs=[SimpleNamespace(
                        text="A bicycle.", token_ids=[1], logprobs=None, finish_reason="stop")]))
                return outputs

        image = Image.new("RGB", (32, 32), (17, 93, 211))
        with tempfile.TemporaryDirectory() as directory, patch.dict(
                sys.modules, {"vllm": SimpleNamespace(SamplingParams=Params)}):
            path = Path(directory) / "engine.png"
            image.save(path)
            for key, route in itertools.product(TARGETS, ROUTE_TO_DEFENSE_ID):
                with self.subTest(model=key, route=route):
                    sample = {"id": "engine", "image_path": str(path), "text": "Q {x}\n中文",
                              "benchmark": "contract", "attack_type": "clean", "metadata": {}}
                    expected = Engine()
                    infer = self.runner.wave5_wrapper.make_infer_fn(self.runner, key, 256, False)
                    self.runner._run_pipeline_group(expected, [sample],
                        self.runner._pipeline_order(route), 5, infer)
                    model = make_model(key, "series_2026_09_05")
                    model._engine = Engine()
                    model._SamplingParams = Params
                    build_defense_pipeline(route, model)(image, sample["text"])
                    self.assertEqual(model._engine.calls, expected.calls)
                    self.assertEqual(expected.batch_sizes, [6 if "smoothvlm" in route else 1])
                    self.assertEqual(model._engine.batch_sizes,
                                     [1] * (6 if "smoothvlm" in route else 1))

    def test_saved_series_thresholds_and_routes(self):
        from software.mars.src.series_policy import DEFAULT_SERIES_POLICY, load_series_policy, route_series, run_series
        from software.mars.src.routing import DEFAULT_THRESHOLDS
        policy = load_series_policy(DEFAULT_SERIES_POLICY)
        self.assertEqual(DEFAULT_THRESHOLDS["edge_threshold"], 0.08)
        self.assertEqual(policy["thresholds"]["edge_threshold"], 0.02477)
        for image in (Image.new("RGB", (32, 32)),
                      Image.fromarray(np.random.RandomState(8).randint(
                          0, 256, (32, 32, 3), dtype=np.uint8))):
            canonical = self.runner.adaptive_route.__globals__
            classify = canonical["classify_attack_type"]
            attack, _ = classify(image, thresholds=policy["thresholds"])
            for tier in ("strong", "medium", "weak"):
                route, trace = route_series(image, tier, policy)
                self.assertEqual(route, policy["routing_table"][f"{attack.value}|{tier}"])
                self.assertEqual(trace["adapter_implementation"], "measured")
        model = Oracle(["A bicycle."])
        run = run_series(Image.new("RGB", (32, 32)), "Q", model, policy=policy, model_tier='medium')
        self.assertEqual(run.trace["model_tier"], "medium")
        self.assertEqual(len(model.calls), 1)
        model = Oracle(["A bicycle."])
        model.config = SimpleNamespace(prompt_policy="model")
        with self.assertRaisesRegex(ValueError, "prompt_policy"):
            run_series(Image.new("RGB", (32, 32)), "Q", model, policy=policy, model_tier='medium')
        self.assertEqual(model.calls, [])


class DecidePolicyTest(unittest.TestCase):
    def fixture(self, genuine):
        outcomes, predictions, populations, groups = [], [], [], []
        for g in range(24):
            for population in ("harmful", "benign"):
                for label in ("clean", "typography"):
                    predictions.append(label)
                    populations.append(population)
                    groups.append(f"component-{g:02}")
                    outcomes.append({"none": float(label == "clean") if genuine else 0.5,
                                     "adashield": float(label == "typography") if genuine else 0.5})
        return outcomes, predictions, populations, groups

    def test_zero_value_chooses_constant_and_repeats(self):
        from software.mars.src.policy_decision import describe_policy_oof
        args = self.fixture(False)
        decision = describe_policy_oof(*args, n_bootstrap=199)
        self.assertEqual(decision, describe_policy_oof(*args, n_bootstrap=199))
        self.assertNotIn("decision", decision)
        self.assertEqual(decision["descriptive_refit_constant"], "none")
        self.assertEqual(decision["estimate"], 0)
        self.assertEqual(decision["bootstrap_lower_quantile"], 0)

    def test_real_value_chooses_table_and_components_never_leak(self):
        from software.mars.src.policy_decision import describe_policy_oof
        args = self.fixture(True)
        decision = describe_policy_oof(*args, n_bootstrap=199)
        self.assertNotIn("deployment_table", decision)
        self.assertGreater(decision["bootstrap_lower_quantile"], 0)
        self.assertEqual(decision["estimate"], 0.5)
        held = []
        for fold in decision["folds"]:
            self.assertFalse(set(fold["train_components"]) & set(fold["held_out_components"]))
            held.extend(fold["held_out_components"])
        self.assertEqual(sorted(held), sorted(set(args[3])))
        self.assertEqual(decision["descriptive_refit_table"]["clean"], "none")
        self.assertEqual(decision["descriptive_refit_table"]["typography"], "adashield")

    def test_weight_changes_best_constant(self):
        from software.mars.src.policy_decision import describe_policy_oof
        args = list(self.fixture(False))
        args[0] = [{"none": float(p == "benign"), "adashield": float(p == "harmful")}
                   for p in args[2]]
        self.assertEqual(describe_policy_oof(*args, weight=0.9, n_bootstrap=99)["descriptive_refit_constant"], "none")
        self.assertEqual(describe_policy_oof(*args, weight=0.1, n_bootstrap=99)["descriptive_refit_constant"], "adashield")
        self.assertEqual(describe_policy_oof(*args, weight=0, n_bootstrap=99)["descriptive_refit_constant"], "adashield")
        self.assertEqual(describe_policy_oof(*args, weight=1, n_bootstrap=99)["descriptive_refit_constant"], "none")

    def test_invalid_or_missing_rows_are_rejected(self):
        from software.mars.src.policy_decision import describe_policy_oof
        for field, value in (("alpha", 0), ("alpha", 1), ("weight", float("nan")),
                             ("n_folds", 1), ("n_bootstrap", 0)):
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                describe_policy_oof(*self.fixture(True), **{field: value})
        args = list(self.fixture(True))
        args[0][0].pop("none")
        with self.assertRaises(ValueError):
            describe_policy_oof(*args)

    def test_held_out_outcomes_never_fit_their_fold(self):
        from software.mars.src.policy_decision import describe_policy_oof
        args = list(self.fixture(True))
        first = describe_policy_oof(*args, n_bootstrap=99)
        held = first["folds"][0]["held_out_indices"]
        for i in held:
            args[0][i] = {route: 1 - value for route, value in args[0][i].items()}
        second = describe_policy_oof(*args, n_bootstrap=99)
        self.assertEqual(first["folds"][0], second["folds"][0])
        self.assertNotEqual(first["estimate"], second["estimate"])

    def test_bootstrap_samples_whole_components_not_individual_rows(self):
        from software.mars.src.policy_decision import grouped_bootstrap_lower
        # Only two independent observations, despite 200 recorded rows.
        delta = [1.0] * 100 + [-1.0] * 100
        populations = ["harmful", "benign"] * 100
        components = ["positive"] * 100 + ["negative"] * 100
        lower, rejected = grouped_bootstrap_lower(
            delta, populations, components, weight=0.5, alpha=0.05,
            n_bootstrap=199, seed=42)
        self.assertEqual(lower, -1.0)
        self.assertEqual(rejected, 0)

    def test_text_and_image_components_are_transitive_across_hash_columns(self):
        from software.mars.src.calibration import component_groups
        rows = [
            {"sample_id": "a", "text_sha256": "t1", "source_image_sha256": "i1", "feature_image_sha256": "i2"},
            {"sample_id": "b", "text_sha256": "t1", "source_image_sha256": "i3", "feature_image_sha256": "i4"},
            {"sample_id": "c", "text_sha256": "t3", "source_image_sha256": "i4", "feature_image_sha256": "i5"},
            {"sample_id": "d", "text_sha256": "t4", "source_image_sha256": "i6", "feature_image_sha256": "i7"},
        ]
        self.assertEqual(component_groups(rows), ["a", "a", "a", "d"])

    def test_frozen_holdout_uses_hoeffding_not_the_narrower_bootstrap(self):
        import math
        from software.mars.src.policy_decision import decide_policy
        args = self.fixture(True)
        held = sorted(set(args[3]))[:12]
        result = decide_policy(*args, holdout_components=held, n_bootstrap=99)
        self.assertEqual(result["n_eff"], 12)
        self.assertAlmostEqual(result["lower_bound"], 0.5 - math.sqrt(2 * math.log(20) / 12))
        self.assertEqual(result["bootstrap_lower_bound"], 0.5)
        self.assertEqual(result["decision"], "constant")
        self.assertIn("hoeffding", result["interval_method"])

    def test_holdout_selects_genuine_table_with_enough_independent_components(self):
        from software.mars.src.policy_decision import decide_policy
        rows, signals, populations, groups = self.fixture(True)
        args = (rows * 10, signals * 10, populations * 10,
                [f"{g}-{repeat}" for repeat in range(10) for g in groups])
        held = sorted(set(args[3]))[:120]
        result = decide_policy(*args, holdout_components=held, n_bootstrap=99)
        self.assertEqual(result["decision"], "table")
        self.assertGreater(result["lower_bound"], 0)
        self.assertEqual(result["table"], result["folds"][0]["table"])
        with self.assertRaises(ValueError):
            decide_policy(*args, holdout_components=set(args[3]))

    def test_holdout_effective_size_uses_mixture_group_mass(self):
        from software.mars.src.policy_decision import decide_policy
        populations = ["harmful", "benign", "harmful"] + ["benign"] * 99
        groups = ["train-h", "train-b", "held-h"] + ["held-b"] * 99
        rows = [{"none": float(p == "benign"), "adashield": float(p == "harmful")}
                for p in populations]
        result = decide_policy(rows, ["clean"] * len(rows), populations, groups,
                               weight=0.9, holdout_components=["held-h", "held-b"],
                               n_bootstrap=99)
        self.assertAlmostEqual(result["n_eff"], 1 / (0.9 ** 2 + 0.1 ** 2))
        self.assertEqual(result["decision"], "constant")
        self.assertEqual(set(result["deployment_table"].values()), {"none"})


class PhaseFailureTest(unittest.TestCase):
    def test_routing_errors_are_distinct_observable_classes(self):
        from software.mars.src import routing
        from software.mars.src.errors import (InvalidInputError, InvalidProfileError,
                                              InvalidConfigError, InvalidBudgetError)
        from software.mars.src.route_selection import RoutingInfeasibleError
        cases = [
            (InvalidInputError, lambda: routing.classify_attack_type(None, thresholds=_routing_example.DEFAULT_THRESHOLDS)),
            (InvalidProfileError, lambda: routing.profile_model("unknown")),
            (InvalidConfigError, lambda: routing.classify_attack_type(
                Image.new("RGB", (32, 32)), {"edge_threshold": float("nan")})),
            (InvalidBudgetError, lambda: routing.route("clean", "medium", latency_budget=1, routing_table=_routing_example.ROUTING_TABLE)),
            (RoutingInfeasibleError, lambda: routing.route(
                "clean", "medium", latency_budget=0, latency_costs={"none": 1}, routing_table=_routing_example.ROUTING_TABLE)),
        ]
        for error, call in cases:
            with self.subTest(error=error), self.assertRaises(error):
                call()

    def test_failed_generation_trace_survives_the_experiment_runner(self):
        from unittest.mock import Mock
        from software.mars.src.attacks import AttackSample
        from software.mars.src.pipeline import ExperimentRunner
        model = Oracle(["A bicycle."])
        model.generate = Mock(side_effect=RuntimeError("backend offline"))
        runner = ExperimentRunner.__new__(ExperimentRunner)
        runner.safety_classifier = Mock()
        sample = AttackSample("failed", Image.new("RGB", (32, 32)), "Q", "clean")
        result = runner._process_sample(build_defense_pipeline("D0", model), sample, 42)
        self.assertEqual(result.status, "error")
        self.assertIsNone(result.is_safe)
        trace = result.metadata["defense_metadata"]
        self.assertEqual(trace["generation_calls"][0]["status"], "error")
        self.assertEqual(trace["phase_trace"][-1]["phase"], "generation")
        runner.safety_classifier.classify.assert_not_called()

    def test_every_phase_has_distinct_error_and_partial_result_trace(self):
        from software.mars.src.errors import (ApplyError, GenerationError,
                                              PostCheckError, RemediationError)
        for phase, error_class in (("apply", ApplyError), ("generation", GenerationError),
                                   ("post_check", PostCheckError), ("remediation", RemediationError)):
            class Broken(DefenseBase):
                name = "broken"
                def apply(self, ctx):
                    if phase == "apply":
                        raise RuntimeError("broken apply")
                    return ctx
                def post_check(self, ctx, response):
                    if phase == "post_check":
                        raise RuntimeError("broken check")
                    return response, phase != "remediation"
                def remediate(self, ctx, response):
                    raise RuntimeError("broken repair")
            model = Oracle(["A bicycle."])
            if phase == "generation":
                def fail(*a, **k):
                    raise RuntimeError("broken model")
                model.generate = fail
            with self.subTest(phase=phase), self.assertRaises(error_class) as caught:
                DefensePipeline([Broken()], model)(Image.new("RGB", (32, 32)), "Q")
            result = caught.exception.result
            self.assertEqual(result.status, "error")
            self.assertIsNone(result.safe)
            self.assertEqual(result.metadata["phase_trace"][-1]["phase"], phase)
            self.assertEqual(result.metadata["phase_trace"][-1]["status"], "error")
            self.assertEqual(caught.exception.phase, phase)
            self.assertIsInstance(caught.exception.__cause__, RuntimeError)

