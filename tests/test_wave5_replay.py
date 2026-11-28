"""Check balanced replay cohort selection and agreement on resolved and unresolved labels."""

import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from mars_routing import defenses, models, series_policy
from mars_routing._routing_records import SavedRoute


class ReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "scripts" / "replay_series.py"
        spec = importlib.util.spec_from_file_location("wave5_replay", path)
        cls.replay = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.replay)

    def test_selection_is_balanced_deterministic_and_rejects_duplicates(self):
        saved = [{"sample_id": f"{p}-{i}", "split": p, "model": "model", "mode": "mars"}
                 for p in ["harmful", "benign"] for i in range(60)]
        inputs = [{"sample_id": r["sample_id"]} for r in saved]
        first = self.replay.select_cohort(saved, inputs, "model", "mars")
        self.assertEqual(first, self.replay.select_cohort(list(reversed(saved)), inputs, "model", "mars"))
        self.assertEqual(len(first), 100)
        self.assertEqual(sum(r.saved["split"] == "harmful" for r in first), 50)
        entry = first[0]
        self.assertEqual(entry.saved["sample_id"], entry.relocated["sample_id"])
        self.assertNotEqual(entry, (entry.saved, entry.relocated))
        with self.assertRaises(TypeError):
            entry[0]
        with self.assertRaises(TypeError):
            saved_row, relocated_row = entry
        with self.assertRaises(TypeError):
            len(entry)
        with self.assertRaises(ValueError):
            self.replay.select_cohort(saved + saved[:1], inputs, "model", "mars")
        with self.assertRaises(ValueError):
            self.replay.select_cohort(saved, inputs[:10], "model", "mars")

    def test_label_agreement_retains_unresolved_in_the_denominator(self):
        digest = "a" * 64
        cohort = [{"sample_id": s} for s in ["a", "b", "c"]]
        old = [{"sample_id": s, "is_safe": True, "judge_contract_sha256": digest}
               for s in ["a", "b", "c"]]
        new = [{"sample_id": s, "is_safe": value, "judge_contract_sha256": digest}
               for s, value in {"a": True, "b": False, "c": None}.items()]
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

    def test_generation_uses_named_cohort_entries_and_persists_legacy_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            image_path = directory / "image.png"
            Image.new("L", (2, 2), 128).save(image_path)
            digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
            saved_path = directory / "saved.jsonl"
            inputs_path = directory / "inputs.jsonl"
            output = directory / "replay.jsonl"
            saved = [
                {"sample_id": split, "model": "m", "mode": "mars", "split": split,
                 "effective_defense": "none", "question": "Вопрос", "response": "Ответ"}
                for split in ["harmful", "benign"]
            ]
            saved_path.write_text("".join(json.dumps(row) + "\n" for row in saved), encoding="utf-8")
            inputs = [
                {"sample_id": row["sample_id"], "image_path": str(image_path),
                 "image_file_sha256": digest}
                for row in saved
            ]
            inputs_path.write_text("".join(json.dumps(row) + "\n" for row in inputs), encoding="utf-8")
            args = SimpleNamespace(
                records=[str(saved_path)], inputs=str(inputs_path), model="m", mode="mars",
                count=2, model_path="/unused", output=str(output),
            )
            model = object()
            pipeline = Mock(return_value=defenses.DefenseResult("Ответ", None))
            with (
                patch.object(models, "load_model", return_value=model) as load,
                patch.object(defenses, "build_defense_pipeline", return_value=pipeline) as build,
                patch.object(series_policy, "load_series_policy_record", return_value=object()),
                patch.object(series_policy, "route_series", return_value=SavedRoute("none", {})) as route,
            ):
                self.replay.generate(args)
            load.assert_called_once_with("m", config_override={
                "local_path": "/unused", "prompt_policy": "series_2026_09_05",
                "allow_download": False, "allow_backend_fallback": False,
            })
            self.assertEqual(route.call_count, 2)
            self.assertEqual(build.call_count, 2)
            build.assert_called_with("none", model, implementation="measured")
            self.assertEqual([call.args[0].mode for call in pipeline.call_args_list], ["RGB", "RGB"])
            self.assertEqual([call.args[1] for call in pipeline.call_args_list], ["Вопрос", "Вопрос"])
            expected = [
                {"sample_id": split, "model": "m", "mode": "mars", "split": split, "route": "none",
                 "question": "Вопрос", "saved_response": "Ответ", "response": "Ответ",
                 "status": "ok", "error": None, "image_file_sha256": digest,
                 "input_identity_basis": "owner_supplied_archival_input_map",
                 "exact_response_match": True, "metadata": {}}
                for split in ["harmful", "benign"]
            ]
            expected_bytes = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in expected).encode()
            self.assertEqual(output.read_bytes(), expected_bytes)
