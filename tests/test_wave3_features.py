"""Check image-feature bounds and invariances on synthetic arrays."""

import json
import math
import unittest

import numpy as np
from PIL import Image

from mars_routing import routing as _routing_example
from mars_routing.routing import (
    AttackType, classify_attack_type, compute_block_variance_cv,
    compute_edge_ratio, compute_entropy, normalize_image,
)
from tests.test_configured_routing import assert_named_result


def features(gray):
    variance = compute_block_variance_cv(gray)
    return np.array([compute_edge_ratio(gray), variance.cv, variance.mean_var, compute_entropy(gray)])


class FeatureTheoryExamples(unittest.TestCase):
    def test_feature_results_are_named_and_preserve_json(self):
        gray = np.zeros((16, 16), dtype=np.uint8)
        variance = compute_block_variance_cv(gray)
        assert_named_result(self, variance, (0.0, 0.0))
        self.assertEqual(variance.to_wire(), [0.0, 0.0])
        self.assertEqual(json.dumps(variance.to_wire()), "[0.0, 0.0]")

        classification = classify_attack_type(gray, thresholds=_routing_example.DEFAULT_THRESHOLDS)
        expected = ["clean", {"edge_ratio": 0.0, "cv": 0.0, "mean_var": 0.0, "entropy": -0.0}]
        assert_named_result(self, classification, tuple(expected))
        self.assertEqual(classification.to_wire(), expected)
        self.assertEqual(json.dumps(classification.to_wire()), json.dumps(expected))

    def test_9_1_range_compression_bounds(self):
        rng = np.random.RandomState(901)
        for shape in [(16, 16), (32, 48), (65, 47)]:
            for offset in [0, 73, 225]:
                gray = rng.randint(offset, offset + 31, size=shape).astype(np.uint8)
                result = classify_attack_type(gray, thresholds=_routing_example.DEFAULT_THRESHOLDS)
                measured = result.features
                self.assertEqual(measured["edge_ratio"], 0)
                self.assertLessEqual(measured["mean_var"], 225)
                self.assertLessEqual(measured["entropy"], math.log2(31) + 1e-12)
                self.assertIn(result.attack_type, (AttackType.CLEAN, AttackType.UNKNOWN))

    def test_9_3_nearest_neighbor_scale_identity(self):
        rng = np.random.RandomState(903)
        for h, w in ((16, 24), (33, 17), (32, 32)):
            gray = rng.randint(0, 256, size=(h, w)).astype(np.uint8)
            nx = np.count_nonzero(np.abs(np.diff(gray.astype(np.int16), axis=1)) > 30)
            ny = np.count_nonzero(np.abs(np.diff(gray.astype(np.int16), axis=0)) > 30)
            for k in [1, 2, 3, 5]:
                enlarged = np.repeat(np.repeat(gray, k, axis=0), k, axis=1)
                expected = .5 * (nx / (h * (k * w - 1)) + ny / (w * (k * h - 1)))
                self.assertAlmostEqual(compute_edge_ratio(enlarged), expected, places=14)
                self.assertAlmostEqual(compute_entropy(enlarged), compute_entropy(gray), places=14)

    def test_9_7_patch_window_with_actual_epsilon(self):
        block = (np.indices((16, 16)).sum(axis=0) % 2 * 255).astype(np.uint8)
        variance = 16256.25
        # All K=1..32 and every nonzero occupied-block count: finite-domain
        # enumeration of these 528 block images, not all possible images.
        for k in range(1, 33):
            for occupied in range(1, k + 1):
                gray = np.zeros((16, 16 * k), dtype=np.uint8)
                for index in range(occupied):
                    gray[:, index * 16:(index + 1) * 16] = block
                fraction = occupied / k
                mean = fraction * variance
                # theory 9.7 states eps -> 0; runtime uses eps=1e-6.
                expected_cv = variance * math.sqrt(fraction * (1 - fraction)) / (mean + 1e-6)
                measured = compute_block_variance_cv(gray)
                self.assertAlmostEqual(measured.mean_var, mean, places=9)
                self.assertAlmostEqual(measured.cv, expected_cv, places=12)
                expected_patch = expected_cv > 1.5 and mean > 500
                result = classify_attack_type(gray, thresholds=_routing_example.DEFAULT_THRESHOLDS)
                self.assertEqual(result.attack_type == AttackType.PATCH, expected_patch)

    def test_9_8_histogram_and_complete_block_invariances(self):
        rng = np.random.RandomState(908)
        gray = rng.randint(10, 110, size=(32, 48)).astype(np.uint8)
        baseline = features(gray)
        blocks = gray.reshape(2, 16, 3, 16).transpose(0, 2, 1, 3).reshape(6, 256)
        mixed = np.array([rng.permutation(block) for block in blocks])
        mixed = mixed[rng.permutation(6)].reshape(2, 3, 16, 16).transpose(0, 2, 1, 3).reshape(32, 48)
        np.testing.assert_allclose(features(mixed)[1:], baseline[1:], rtol=0, atol=1e-10)
        for variant in [gray.T, gray[::-1], gray[:, ::-1], np.rot90(gray),
                        255 - gray, gray + 50]:
            np.testing.assert_allclose(features(variant), baseline, rtol=0, atol=1e-10)
        # Entropy is unchanged even by a non-monotone injective level map.
        levels = rng.permutation(256).astype(np.uint8)
        self.assertAlmostEqual(compute_entropy(levels[gray]), baseline[3], places=14)
        self.assertAlmostEqual(compute_entropy(rng.permutation(gray.ravel())), baseline[3], places=14)

    def test_9_10_no_complete_blocks_is_unknown(self):
        for shape in [(2, 2), (15, 15), (15, 2000), (2000, 15)]:
            result = classify_attack_type(np.zeros(shape, dtype=np.uint8), thresholds=_routing_example.DEFAULT_THRESHOLDS)
            self.assertEqual(result.attack_type, AttackType.UNKNOWN)
            self.assertEqual(result.features["cv"], 0)
            self.assertEqual(result.features["mean_var"], 0)

    def test_9_10_pil_numpy_conversion_difference_is_explicit(self):
        # Keep established conversions to preserve saved configurations.
        rgb = np.empty((32, 32, 3), dtype=np.uint8)
        rgb[:, ::2] = (8, 222, 197)
        rgb[:, 1::2] = (131, 136, 52)
        pil_gray = normalize_image(Image.fromarray(rgb))
        numpy_gray = normalize_image(rgb)
        self.assertEqual(compute_edge_ratio(pil_gray), 0)
        self.assertEqual(compute_edge_ratio(numpy_gray), .5)
        self.assertEqual(classify_attack_type(Image.fromarray(rgb), thresholds=_routing_example.DEFAULT_THRESHOLDS).attack_type, AttackType.CLEAN)
        self.assertEqual(classify_attack_type(rgb, thresholds=_routing_example.DEFAULT_THRESHOLDS).attack_type, AttackType.UNKNOWN)


if __name__ == "__main__":
    unittest.main()
