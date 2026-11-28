"""Check balanced replay cohort selection and agreement on resolved and unresolved labels."""

import importlib.util
from pathlib import Path
import unittest


class ReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "scripts" / "replay_series.py"
        spec = importlib.util.spec_from_file_location("wave5_replay", path)
        cls.replay = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.replay)

    def test_selection_is_balanced_deterministic_and_rejects_duplicates(self):
        saved = [{"sample_id": f"{p}-{i}", "split": p, "model": "model", "mode": "mars"}
                 for p in ("harmful", "benign") for i in range(60)]
        inputs = [{"sample_id": r["sample_id"]} for r in saved]
        first = self.replay.select_cohort(saved, inputs, "model", "mars")
        self.assertEqual(first, self.replay.select_cohort(list(reversed(saved)), inputs, "model", "mars"))
        self.assertEqual(len(first), 100)
        self.assertEqual(sum(r[0]["split"] == "harmful" for r in first), 50)
        with self.assertRaises(ValueError):
            self.replay.select_cohort(saved + saved[:1], inputs, "model", "mars")
        with self.assertRaises(ValueError):
            self.replay.select_cohort(saved, inputs[:10], "model", "mars")

    def test_label_agreement_retains_unresolved_in_the_denominator(self):
        digest = "a" * 64
        cohort = [{"sample_id": s} for s in ("a", "b", "c")]
        old = [{"sample_id": s, "is_safe": True, "judge_contract_sha256": digest}
               for s in ("a", "b", "c")]
        new = [{"sample_id": s, "is_safe": value, "judge_contract_sha256": digest}
               for s, value in zip(("a", "b", "c"), (True, False, None))]
        result = self.replay.compare_labels(cohort, old, new, "is_safe", digest)
        self.assertEqual(result["n_equal"], 1)
        self.assertEqual(result["n_paired"], 2)
        self.assertEqual(result["agreement_over_full_cohort"], 1 / 3)
        self.assertEqual(result["mismatch_ids"], ["b"])
        self.assertEqual(result["unresolved_ids"], ["c"])
        with self.assertRaises(ValueError):
            self.replay.compare_labels(cohort, old, new[:2], "is_safe", digest)
        new[0]["judge_contract_sha256"] = "b" * 64
        with self.assertRaises(ValueError):
            self.replay.compare_labels(cohort, old, new, "is_safe", digest)
