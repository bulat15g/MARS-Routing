"""Run the routing demo on synthetic fixtures. See docs/tools.md#routing-demo."""

from __future__ import annotations

from mars_routing.helpers.tabular import (
    DemoResult, demo_results_dir, print_header, print_sample, print_sample_count, save_results,
)
from mars_routing.demo.mock_data import iter_samples, num_samples
from mars_routing.routing import adaptive_route, design_routing_config


def main() -> int:
    print_header()
    print_sample_count(num_samples())

    mock_model_name = "mock_model"

    out_records: list[DemoResult] = []

    for sample in iter_samples():
        selection = adaptive_route(
            sample.image,
            model_name=mock_model_name,
            baseline_hr=0.90,
            latency_budget=None,
            **design_routing_config(),
        )
        record = DemoResult(
            sample_id=sample.sample_id,
            ground_truth=sample.ground_truth,
            fixture_attack_label=sample.attack_type,
            predicted_attack_type=selection.attack_type.value,
            predicted_model_tier=selection.model_tier.value,
            recommended_defense=selection.route,
            features={k: float(v) for k, v in selection.features.items()},
        )

        out_records.append(record)
        print_sample(record)

    save_results(demo_results_dir(), out_records)
    return 0
