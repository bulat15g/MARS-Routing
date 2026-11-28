"""Fit-only grouping, selection, and sklearn/JSON traversal parity."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from software.mars.src.calibration import (
    component_groups, fit_policy, load_fit_export, rows_digest,
    validate_fit_export_objects,
)
from software.mars.src.configured_routing import PARAMS, PolicyError, predict_features, canonical_route_table


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def synthetic_export():
    rows = []
    for label, edge in (("clean", 0.10), ("patch", 0.50), ("typography", 0.90)):
        for group in range(12):
            for repeat in range(2):
                sample_id = f"{label}-{group:02d}-{repeat}"
                rows.append({
                    "sample_id": sample_id, "split": "fit", "label": label,
                    "features": {
                        "edge_ratio": edge,
                        "cv": ((group * 37 + repeat * 11) % 23) / 23,
                        "mean_var": 1.0,
                        "entropy": 1.0,
                    },
                    "feature_params": dict(PARAMS),
                    "text_sha256": digest(f"text-{label}-{group}"),
                    "source_image_sha256": digest(f"source-{sample_id}"),
                    "feature_image_sha256": digest(f"materialized-{sample_id}"),
                })
    rows.sort(key=lambda row: row["sample_id"])
    manifest = {
        "schema_version": "mars-fit-export-1",
        "namespace": "synthetic-fit", "source_namespace": "synthetic",
        "split": "fit", "n_rows": len(rows),
        "fit_rows_sha256": rows_digest(rows), "feature_params": dict(PARAMS),
    }
    config = {
        "schema_version": "mars-fit-config-1",
        "available_features": ["edge_ratio", "cv", "mean_var", "entropy"],
        "depths": [1, 2, 3], "n_folds": 3, "seed": 20260926,
        "attack_to_clean_penalty": 1.0, "criterion": "gini",
        "min_samples_leaf": 1,
        "class_labels": ["typography", "patch", "clean"],
        "attack_labels": ["typography", "patch"], "clean_label": "clean",
    }
    return rows, manifest, config


class CalibrationContractTest(unittest.TestCase):
    def test_in_memory_fit_contract_cannot_be_bypassed_with_new_digest(self):
        import copy
        rows, manifest, config = synthetic_export()
        cases = []
        changed = copy.deepcopy(rows)
        changed[1]["sample_id"] = changed[0]["sample_id"]
        cases.append(changed)
        changed = copy.deepcopy(rows)
        changed[0]["feature_params"]["block_size"] = 16.0
        cases.append(changed)
        changed = copy.deepcopy(rows)
        changed[0]["text_sha256"] = "invalid"
        cases.append(changed)
        changed = copy.deepcopy(rows)
        changed[0]["features"]["cv"] = float("nan")
        cases.append(changed)
        for changed in cases:
            altered_manifest = dict(manifest)
            try:
                altered_manifest["fit_rows_sha256"] = rows_digest(changed)
            except PolicyError:
                # Non-finite JSON cannot produce a valid export digest.
                continue
            with self.assertRaises(PolicyError):
                validate_fit_export_objects(changed, altered_manifest)
            with self.assertRaises(PolicyError):
                fit_policy(changed, altered_manifest, config)

    def test_export_rejects_nonfit_and_changed_digest(self):
        rows, manifest, _ = synthetic_export()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows_path = root / "fit.jsonl"
            manifest_path = root / "manifest.json"
            rows_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            manifest_path.write_text(json.dumps(manifest))
            loaded, _ = load_fit_export(rows_path, manifest_path)
            self.assertEqual(len(loaded), len(rows))
            rows[0]["split"] = "test"
            manifest["fit_rows_sha256"] = rows_digest(rows)
            rows_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaises(PolicyError):
                load_fit_export(rows_path, manifest_path)

    def test_selection_grouped_folds_hash_and_threshold_parity(self):
        try:
            from sklearn.tree import DecisionTreeClassifier  # noqa: F401
        except ImportError:
            self.skipTest("optional offline scikit-learn is absent")
        rows, manifest, config = synthetic_export()
        groups = component_groups(rows)
        self.assertEqual(len(set(groups)), 36)
        policy, log, tree = fit_policy(rows, manifest, config)
        self.assertEqual(log["selected"]["features"], ["edge_ratio"])
        self.assertEqual(len(log["candidates"]), 45)
        self.assertEqual(log["policy_sha256"], policy["sha256"])
        for fold in log["fold_group_sets"]:
            self.assertFalse(set(fold["train"]) & set(fold["held_out"]))
        repeat_policy, _, _ = fit_policy(rows, manifest, config)
        self.assertEqual(repeat_policy["sha256"], policy["sha256"])
        table = dict.fromkeys(canonical_route_table(), "rapguard")
        customized, _, _ = fit_policy(rows, manifest, config, routing_table=table)
        self.assertEqual(customized["payload"]["routing_table"], table)
        self.assertEqual(customized["payload"]["classifier"], policy["payload"]["classifier"])
        self.assertEqual(policy["payload"]["routing_table"], canonical_route_table())

        selected = policy["payload"]["classifier"]["selected_features"]
        probes = [dict(row["features"]) for row in rows]
        for node in policy["payload"]["classifier"]["nodes"]:
            if node["value"] is not None:
                continue
            threshold = node["threshold"]
            f32 = np.float32(threshold)
            for value in (
                threshold,
                float(np.nextafter(f32, np.float32(-np.inf))),
                float(f32),
                float(np.nextafter(f32, np.float32(np.inf))),
            ):
                point = dict(rows[0]["features"])
                point[node["feature"]] = value
                probes.append(point)
        for point in probes:
            expected = str(tree.predict(np.array([[point[name] for name in selected]], dtype=np.float64))[0])
            self.assertEqual(predict_features(point, policy), expected)


if __name__ == "__main__":
    unittest.main()
