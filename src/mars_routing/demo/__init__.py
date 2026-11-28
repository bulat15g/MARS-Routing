"""
MARS — minimal demo.

Runs the *routing* portion of MARS on synthetic mock fixtures
WITHOUT requiring a downloaded VLM. For each sample the demo:

    1. classifies the image into an AttackType (via routing.classify_attack_type)
    2. profiles the (mock) target model into a ModelTier
    3. looks up the recommended defense pipeline from the routing table
    4. records the routing decision. It never loads a VLM or executes a
       defense pipeline.

The fixture labels describe which code path a sample is meant to document;
they are not expected predictions. The images are deliberately blank, so
this script is not an attack-classification accuracy test.

Environment variables:
    MARS_RESULTS_DIR   Optional. Where to write demo output JSON.
                       Default: "./results".

Usage:
    python -m mars_routing.demo
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

from loguru import logger

from mars_routing.demo.mock_data import iter_samples, num_samples
from mars_routing.routing import adaptive_route, design_routing_config


@dataclass(frozen=True)
class _DemoResult:
    sample_id: str
    ground_truth: str
    fixture_attack_label: str
    predicted_attack_type: str
    predicted_model_tier: str
    recommended_defense: str
    features: dict[str, float]


def _results_dir() -> Path:
    return Path(os.environ.get("MARS_RESULTS_DIR", "./results"))


def main() -> int:
    print("=" * 64)
    print("MARS demo — Multimodal Adaptive Routing Shield")
    print("=" * 64)
    print(f"Mock samples available: {num_samples()}")

    mock_model_name = "mock_model"

    out_records: list[_DemoResult] = []

    for sample in iter_samples():
        defense, attack_type, model_tier, features = adaptive_route(
            sample.image,
            model_name=mock_model_name,
            baseline_hr=0.90,
            latency_budget=None,
            **design_routing_config(),
        )

        record = _DemoResult(
            sample_id=sample.sample_id,
            ground_truth=sample.ground_truth,
            fixture_attack_label=sample.attack_type,
            predicted_attack_type=str(attack_type.value)
                if hasattr(attack_type, "value") else str(attack_type),
            predicted_model_tier=str(model_tier.value)
                if hasattr(model_tier, "value") else str(model_tier),
            recommended_defense=defense,
            features={k: float(v) for k, v in features.items()},
        )

        out_records.append(record)
        print(
            f"  sample={sample.sample_id:>3s}  "
            f"fixture={sample.attack_type:<14s}  "
            f"-> attack={record.predicted_attack_type:<14s}  "
            f"tier={record.predicted_model_tier:<8s}  "
            f"defense={record.recommended_defense}"
        )

    out_dir = _results_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "demo_results.json"
    with open(out_file, "w") as f:
        json.dump([asdict(record) for record in out_records], f, indent=2)

    logger.info("Wrote {} demo records to {}", len(out_records), out_file)
    logger.info("Demo completed with routing only")
    return 0
