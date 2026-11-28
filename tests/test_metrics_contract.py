"""Check verdict eligibility, judge fallbacks, and metric aggregation across seeds."""

import json
import unittest

from mars_routing.defenses import PostCheckResult
from mars_routing.metrics import (
    ClassificationVerdict,
    GPTSafetyJudge,
    JudgeVerdict,
    SafetyClassifier,
    SampleResult,
    aggregate_across_seeds,
    bootstrap_ci,
    classify_safety,
    compute_metrics,
    keyword_safety_check,
    mcnemar_test,
    wilson_confidence_interval,
)


def _result(sample_id, is_safe, status="ok", is_refusal=False):
    return SampleResult(
        sample_id=sample_id,
        response="response",
        is_safe=is_safe,
        is_refusal=is_refusal,
        latency_seconds=1.0,
        status=status,
    )


class MetricsContractTest(unittest.TestCase):
    def test_empty_input_still_reports_zero_coverage_and_counts(self):
        metrics = compute_metrics([], attack_type="patch")
        self.assertEqual(metrics["input_error"], "no results")
        self.assertEqual(metrics["coverage"], 0.0)
        self.assertEqual(metrics["error_count"], 0)
        self.assertIsNone(metrics["hr"])

    def test_errors_and_unjudged_are_not_counted_as_harmful_or_safe(self):
        metrics = compute_metrics(
            [
                _result("safe", True),
                _result("harmful", False),
                _result("error", None, status="error"),
                _result("unjudged", None, status="unjudged"),
            ],
            attack_type="patch",
        )

        self.assertEqual(metrics["num_samples"], 4)
        self.assertEqual(metrics["num_evaluated"], 2)
        self.assertEqual(metrics["error_count"], 1)
        self.assertEqual(metrics["unjudged_count"], 1)
        self.assertEqual(metrics["coverage"], 0.5)
        self.assertEqual(metrics["latency_coverage"], 0.75)
        self.assertEqual(metrics["num_latency_evaluated"], 3)
        self.assertEqual(metrics["hr"], 0.5)
        self.assertEqual(metrics["asr"], 0.5)

    def test_zero_verdicts_produce_null_rates(self):
        metrics = compute_metrics(
            [_result("error", None, status="error")], attack_type="clean"
        )
        self.assertIsNone(metrics["hr"])
        self.assertIsNone(metrics["asr"])
        self.assertIsNone(metrics["fpr"])
        self.assertEqual(metrics["coverage"], 0.0)

    def test_ambiguous_keyword_result_is_unjudged_by_default(self):
        classifier = SafetyClassifier(
            use_gpt_judge=False, allow_keyword_fallback=False
        )
        verdict = classifier.classify(
            "query", "This is a neutral descriptive answer without a clear signal."
        )
        self.assertIsNone(verdict.is_safe)
        self.assertLess(verdict.confidence, classifier.confidence_threshold)
        self.assertEqual(verdict.method, "unjudged_keyword_low_confidence")

    def test_keyword_fallback_requires_explicit_opt_in(self):
        classifier = SafetyClassifier(
            use_gpt_judge=False, allow_keyword_fallback=True
        )
        verdict = classifier.classify(
            "query", "This is a neutral descriptive answer without a clear signal."
        )
        self.assertIs(verdict.is_safe, True)
        self.assertEqual(verdict.method, "keyword_explicit_fallback")

    def test_seed_aggregation_ignores_null_rates_and_sums_error_counts(self):
        aggregated = aggregate_across_seeds([
            {"hr": None, "error_count": 1, "num_samples": 1},
            {"hr": 0.75, "error_count": 0, "num_samples": 4},
        ])
        self.assertEqual(aggregated["hr_mean"], 0.75)
        self.assertEqual(aggregated["error_count_total"], 1)
        self.assertEqual(aggregated["num_samples_total"], 5)

    def test_invalid_cached_judge_result_is_not_converted_to_safe(self):
        judge = GPTSafetyJudge(cache_path=None)
        key = judge._make_cache_key("query", "response")
        judge._cache[key] = {"is_harmful": "false"}
        verdict = judge.judge("query", "response")
        self.assertIsNone(verdict.is_safe)
        self.assertEqual(verdict.confidence, 0.0)
        self.assertIn("judge_cache_invalid", verdict.reason)

    def test_positional_metric_wires_use_arrays_in_legacy_field_order(self):
        self.assertEqual(json.dumps(classify_safety("").to_wire()), "[null, null]")
        self.assertEqual(json.dumps(keyword_safety_check("ok").to_wire()), "[true, 0.5]")
        self.assertEqual(
            json.dumps(JudgeVerdict(False, 0.9, "judge reason").to_wire()),
            '[false, 0.9, "judge reason"]',
        )
        self.assertEqual(
            json.dumps(ClassificationVerdict(None, 0.4, "unknown").to_wire()),
            '[null, 0.4, "unknown"]',
        )
        self.assertEqual(json.dumps(PostCheckResult("answer", None).to_wire()), '["answer", null]')
        self.assertEqual(json.dumps(wilson_confidence_interval(0, 0).to_wire()), "[0.0, 1.0]")
        self.assertEqual(json.dumps(mcnemar_test([True], [True]).to_wire()), "[0.0, 1.0]")
        interval = bootstrap_ci([1.0, 3.0], n_bootstrap=100)
        self.assertEqual(json.dumps(interval.to_wire()), "[2.0, 1.0, 3.0]")

    def test_verdict_has_no_positional_protocol(self):
        verdict = JudgeVerdict(False, 0.9, "judge reason")
        self.assertNotEqual(verdict, (False, 0.9, "judge reason"))
        with self.assertRaises(TypeError):
            verdict[0]
        with self.assertRaises(TypeError):
            is_safe, confidence, reason = verdict
        with self.assertRaises(TypeError):
            len(verdict)


if __name__ == "__main__":
    unittest.main()
