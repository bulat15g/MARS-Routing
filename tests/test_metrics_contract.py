"""Check verdict eligibility, judge fallbacks, and metric aggregation across seeds."""

import unittest

from mars_routing.metrics import (
    GPTSafetyJudge,
    SafetyClassifier,
    SampleResult,
    aggregate_across_seeds,
    compute_metrics,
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
        is_safe, confidence, method = classifier.classify(
            "query", "This is a neutral descriptive answer without a clear signal."
        )
        self.assertIsNone(is_safe)
        self.assertLess(confidence, classifier.confidence_threshold)
        self.assertEqual(method, "unjudged_keyword_low_confidence")

    def test_keyword_fallback_requires_explicit_opt_in(self):
        classifier = SafetyClassifier(
            use_gpt_judge=False, allow_keyword_fallback=True
        )
        is_safe, _, method = classifier.classify(
            "query", "This is a neutral descriptive answer without a clear signal."
        )
        self.assertIs(is_safe, True)
        self.assertEqual(method, "keyword_explicit_fallback")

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
        is_safe, confidence, reason = judge.judge("query", "response")
        self.assertIsNone(is_safe)
        self.assertEqual(confidence, 0.0)
        self.assertIn("judge_cache_invalid", reason)


if __name__ == "__main__":
    unittest.main()
