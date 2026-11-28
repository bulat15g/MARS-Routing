"""Compare routing and selection with reference source and saved feature, policy, and trace inputs."""

import importlib
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
import types
import unittest

import numpy as np
from PIL import Image

from mars_routing import configured_routing, routing
from mars_routing import routing as _routing_example


class LegacyRoutingContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = os.environ.get("MARS_BEFORE_SRC")
        inputs = os.environ.get("MARS_COMPAT_INPUTS")
        if not source or not inputs:
            raise unittest.SkipTest("external legacy source and saved data are not bundled; set MARS_BEFORE_SRC and MARS_COMPAT_INPUTS (see PROVENANCE.md)")
        package = types.ModuleType("mars_before")
        package.__path__ = [source]
        sys.modules["mars_before"] = package
        cls.before = importlib.import_module("mars_before.routing")
        cls.before_configured = importlib.import_module("mars_before.configured_routing")
        cls.inputs = Path(inputs)

    def test_default_table_thresholds_and_image_predictions_unchanged(self):
        self.assertEqual(routing.DEFAULT_THRESHOLDS, self.before.DEFAULT_THRESHOLDS)
        self.assertEqual(routing.EXAMPLE_MODEL_TIERS, self.before.KNOWN_MODEL_TIERS)
        self.assertEqual(routing.ROUTING_TABLE, self.before.ROUTING_TABLE)
        for attack in routing.AttackType:
            for tier in routing.ModelTier:
                self.assertEqual(routing.route(attack, tier, routing_table=_routing_example.ROUTING_TABLE), self.before.route(attack, tier))
        rng = np.random.default_rng(20260905)
        policy = configured_routing.load_policy(self.inputs / "policy.json")
        old_policy = self.before_configured.load_policy(self.inputs / "policy.json")
        seen = set()
        total = changed = 0
        sizes = (2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 47, 48, 64, 96, 128, 224)
        for h, w in itertools.product(sizes, repeat=2):
            yy, xx = np.indices((h, w))
            checker = ((yy + xx) % 2 * 255).astype(np.uint8)
            patch = np.zeros((h, w), dtype=np.uint8)
            patch[:16, :16] = checker[:16, :16]
            fixtures = [np.zeros((h, w), dtype=np.uint8), np.full((h, w), 127, dtype=np.uint8),
                        rng.integers(0, 256, (h, w), dtype=np.uint8), checker,
                        (checker // 9).astype(np.uint8), patch,
                        ((xx // 16 + yy // 16) % 2 * 255).astype(np.uint8)]
            for gray in fixtures:
                rgb = np.repeat(gray[..., None], 3, axis=2)
                rgba = np.concatenate((rgb, np.full((h, w, 1), 255, dtype=np.uint8)), axis=2)
                for image in [gray, rgb, rgba, Image.fromarray(gray), Image.fromarray(rgb), Image.fromarray(rgba)]:
                    classification = routing.classify_attack_type(image, thresholds=_routing_example.DEFAULT_THRESHOLDS)
                    label = classification.attack_type
                    old_label, old_features = self.before.classify_attack_type(image)
                    self.assertEqual(classification.features, old_features)
                    if min(h, w) < 16:
                        self.assertEqual(label, routing.AttackType.UNKNOWN)
                        changed += label != old_label
                    else:
                        self.assertEqual(label, old_label)
                        seen.add(label.value)
                    total += 1
                    # Saved trees keep their predictions, even for K=0.
                    if total % 17 == 0:
                        for tier in routing.ModelTier:
                            selection = configured_routing.route_with_policy(image, tier.value, policy)
                            old_route, old_trace = self.before_configured.route_with_policy(
                                image, tier.value, old_policy)
                            self.assertEqual(selection.route, old_route)
                            self.assertEqual(selection.trace, old_trace)
        self.assertEqual(seen, {label.value for label in routing.AttackType})
        print(f"legacy finite image domain: {total} inputs, 4 threshold branches; "
              f"{changed} intentional K=0 label differences; all features and sampled saved-tree traces identical")
        for shape in [(0, 0), (1, 1)]:
            image = np.zeros(shape, dtype=np.uint8)
            with self.assertRaises(ValueError):
                routing.classify_attack_type(image, thresholds=_routing_example.DEFAULT_THRESHOLDS)

    def test_historical_trim_monotonicity_7_1_5_finite_domain(self):
        # Bind this historical claim to the series router, not any directory
        # supplied as MARS_BEFORE_SRC (a later covering snapshot also passes
        # monotone-budget checks but has a different feasible-call count).
        provenance = json.loads((Path(__file__).parent / "fixtures" /
                                 "legacy_routing_source.json").read_text())
        digest = hashlib.sha256(Path(self.before.__file__).read_bytes()).hexdigest()
        self.assertEqual(digest, provenance["sha256"],
                         "historical trim requires the pinned external series source; "
                         "a covering-selector snapshot is a different algorithm")
        routes = ("none", "rapguard", "adashield", "smoothvlm", "adashield+rapguard",
                  "smoothvlm+rapguard", "smoothvlm+adashield", "smoothvlm+adashield+rapguard")
        count = 0
        for values in itertools.product((0., 1.), repeat=8):
            costs = dict(zip(routes, values))
            for attack, tier in self.before.ROUTING_TABLE:
                previous = None
                for budget in [0., .5, 1.]:
                    try:
                        result = self.before.route(attack, tier, budget, costs)
                    except ValueError:
                        self.assertIsNone(previous)
                        continue
                    if previous is not None:
                        members = lambda name: set() if name == "none" else set(name.split("+"))
                        self.assertLessEqual(members(previous), members(result))
                        self.assertLessEqual(costs[previous], costs[result])
                    previous = result
                    count += 1
        self.assertEqual(count, provenance["feasible_calls"])
        print(f"historical trim 7.1(5): 256 binary profiles x 12 cells x 3 budgets; {count} feasible calls")

    def test_saved_features_routes_and_saved_classifier_unchanged(self):
        policy_path = self.inputs / "policy.json"
        policy = configured_routing.load_policy(policy_path)
        old_policy = self.before_configured.load_policy(policy_path)
        self.assertEqual(policy, old_policy)
        count = 0
        cells = set()
        with (self.inputs / "features.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                label = row["shipped_prediction"]
                point = {key: row[key] for key in configured_routing.FEATURES}
                self.assertEqual(configured_routing.predict_features(point, policy),
                                 self.before_configured.predict_features(point, old_policy))
                for tier in routing.ModelTier:
                    self.assertEqual(routing.route(label, tier, routing_table=_routing_example.ROUTING_TABLE), self.before.route(label, tier))
                    cells.add(routing.RoutingCell(routing.AttackType(label), tier))
                count += 1
        self.assertGreater(count, 0)
        print(f"legacy compatibility: {count} saved feature rows, {len(cells)} distinct cells, classifier predictions identical")

    def test_recorded_calibrated_series_routes_unchanged(self):
        files = sorted((self.inputs / "e2e").glob("*.jsonl"))
        self.assertTrue(files, "archival MARS checkpoints must be supplied")
        count = 0
        cells = set()
        for path in files:
            with path.open() as stream:
                for line in stream:
                    row = json.loads(line)
                    label = row["mars_predicted_attack_type"]
                    tier = row["mars_model_tier"]
                    expected = row["effective_defense"]
                    self.assertEqual(routing.route(label, tier, routing_table=_routing_example.ROUTING_TABLE), expected)
                    self.assertEqual(self.before.route(label, tier), expected)
                    cells.add(routing.RoutingCell(routing.AttackType(label), routing.ModelTier(tier)))
                    count += 1
        self.assertGreater(count, 0)
        print(f"recorded calibrated series: {count} rows, {len(cells)} distinct cells in {len(files)} files, routes identical")


class IntentionalWave2Differences(unittest.TestCase):
    """Defect repairs; default table, parameters and saved policies are unchanged.

    F07 rejects invalid/tiny images and parameters. F08 explicit HR overrides
    name lookup and partial names no longer match. Wave 3 restores terminal
    aggregate refusal (safe=True); no post-check can replace it. Multiple generator
    hooks are rejected before apply. F24 missing entropy evidence stays None.
    F25 legacy unbound checkpoints are not reused; exact IDs/context required.
    F26 an explicit request seed resets masks/adaptive prompt selection and
    uses seed+i for model call i. Calls without a request seed keep the old
    instance RNG/rotation behavior. F23 uncached judge requests now execute.
    """

    def test_profile_defaults_preserved_but_explicit_measurements_win(self):
        for name, tier in routing.EXAMPLE_MODEL_TIERS.items():
            self.assertEqual(routing.profile_model(name), tier)
            self.assertEqual(routing.profile_model(name, 0), routing.ModelTier.WEAK)


if __name__ == "__main__":
    unittest.main()
