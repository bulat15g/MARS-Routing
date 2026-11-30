"""Check fit export validation, grouped selection, and fitted-tree traversal parity."""

import copy
import hashlib
import json
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mars_routing.calibration import (
    LegacyFitResult, component_groups, fit_policy, fit_policy_records, load_fit_export,
    load_fit_export_record, parse_fit_config, parse_fit_export, rows_digest, validate_fit_export_objects,
)
from mars_routing.configured_routing import PARAMS, PolicyError, predict_features, canonical_route_table
from mars_routing.routing import ModelTier, RoutingTable
from tests.test_configured_routing import assert_named_result


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class SyntheticExport:
    rows: list[dict]
    manifest: dict
    config: dict


def synthetic_export() -> SyntheticExport:
    rows = []
    for label, edge in {"clean": 0.10, "patch": 0.50, "typography": 0.90}.items():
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
    return SyntheticExport(rows, manifest, config)


class CalibrationContractTest(unittest.TestCase):
    def test_fit_records_require_all_fit_labels_in_declared_table(self):
        data = synthetic_export()
        export = parse_fit_export(data.rows, data.manifest)
        config = parse_fit_config(data.config)
        input_types = ["typography", "clean", "unknown", "text_payload"]
        table = RoutingTable(
            {(label, tier): "none" for label in input_types for tier in ModelTier},
            input_types=input_types,
        )
        with self.assertRaisesRegex(PolicyError, "^invalid routing table$"):
            fit_policy_records(export, config, routing_table=table)

    def test_in_memory_fit_contract_cannot_be_bypassed_with_new_digest(self):
        export = synthetic_export()
        cases = []
        changed = copy.deepcopy(export.rows)
        changed[1]["sample_id"] = changed[0]["sample_id"]
        cases.append(changed)
        changed = copy.deepcopy(export.rows)
        changed[0]["feature_params"]["block_size"] = 16.0
        cases.append(changed)
        changed = copy.deepcopy(export.rows)
        changed[0]["text_sha256"] = "invalid"
        cases.append(changed)
        changed = copy.deepcopy(export.rows)
        changed[0]["features"]["cv"] = float("nan")
        cases.append(changed)
        for changed in cases:
            altered_manifest = dict(export.manifest)
            try:
                altered_manifest["fit_rows_sha256"] = rows_digest(changed)
            except PolicyError:
                # Non-finite JSON cannot produce a valid export digest.
                continue
            with self.assertRaises(PolicyError):
                validate_fit_export_objects(changed, altered_manifest)
            with self.assertRaises(PolicyError):
                fit_policy(changed, altered_manifest, export.config)

    def test_export_rejects_nonfit_and_changed_digest(self):
        export = synthetic_export()
        rows = export.rows
        manifest = export.manifest
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows_path = root / "fit.jsonl"
            manifest_path = root / "manifest.json"
            rows_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            manifest_path.write_text(json.dumps(manifest))
            loaded = load_fit_export(rows_path, manifest_path)
            self.assertEqual(len(loaded.rows), len(rows))
            expected = [rows, manifest]
            assert_named_result(self, loaded, tuple(expected))
            self.assertEqual(loaded.to_wire(), expected)
            self.assertEqual(json.dumps(loaded.to_wire()), json.dumps(expected))
            snapshot = load_fit_export_record(rows_path, manifest_path)
            self.assertEqual(snapshot.to_wire(), expected)
            self.assertEqual(json.dumps(snapshot.to_wire()), json.dumps(expected))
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
        export = synthetic_export()
        rows = export.rows
        groups = component_groups(rows)
        self.assertEqual(len(set(groups)), 36)
        fitted = fit_policy(rows, export.manifest, export.config)
        policy = fitted.policy
        log = fitted.candidate_log
        self.assertEqual(log["selected"]["features"], ["edge_ratio"])
        self.assertEqual(len(log["candidates"]), 45)
        self.assertEqual(log["policy_sha256"], policy["sha256"])
        for fold in log["fold_group_sets"]:
            self.assertFalse(set(fold["train"]) & set(fold["held_out"]))
        repeat_policy = fit_policy(rows, export.manifest, export.config).policy
        self.assertEqual(repeat_policy["sha256"], policy["sha256"])
        table = dict.fromkeys(canonical_route_table(), "rapguard")
        customized = fit_policy(rows, export.manifest, export.config, routing_table=table).policy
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
            for value in [
                threshold,
                float(np.nextafter(f32, np.float32(-np.inf))),
                float(f32),
                float(np.nextafter(f32, np.float32(np.inf))),
            ]:
                point = dict(rows[0]["features"])
                point[node["feature"]] = value
                probes.append(point)
        for point in probes:
            matrix = np.array([[point[name] for name in selected]], dtype=np.float64)
            expected = str(fitted.tree.predict(matrix)[0])
            self.assertEqual(predict_features(point, policy), expected)

    def test_fit_result_with_tree_is_named(self):
        tree = object()
        policy = {"sha256": "a" * 64}
        log = {"selected": {"depth": 1}}
        fitted = LegacyFitResult(policy=policy, candidate_log=log, tree=tree)
        assert_named_result(self, fitted, (policy, log, tree))


if __name__ == "__main__":
    unittest.main()
