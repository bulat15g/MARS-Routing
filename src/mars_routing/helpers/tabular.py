"""Read CSV rows and render demo routing results. See docs/architecture.md#helper-map."""

import csv
import os
from dataclasses import asdict, dataclass
from pathlib import Path

from loguru import logger

from mars_routing.helpers.json_io import write_json
from mars_routing.helpers.paths import ensure_directory


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open() as stream:
        return list(csv.DictReader(stream))


@dataclass(frozen=True)
class DemoResult:
    sample_id: str
    ground_truth: str
    fixture_attack_label: str
    predicted_attack_type: str
    predicted_model_tier: str
    recommended_defense: str
    features: dict[str, float]


def demo_results_dir() -> Path:
    return Path(os.environ.get("MARS_RESULTS_DIR", "./results"))


def print_header() -> None:
    print("=" * 64)
    print("MARS demo — Multimodal Adaptive Routing Shield")
    print("=" * 64)


def print_sample_count(count: int) -> None:
    print(f"Mock samples available: {count}")


def print_sample(record: DemoResult) -> None:
    print(
        f"  sample={record.sample_id:>3s}  "
        f"fixture={record.fixture_attack_label:<14s}  "
        f"-> attack={record.predicted_attack_type:<14s}  "
        f"tier={record.predicted_model_tier:<8s}  "
        f"defense={record.recommended_defense}"
    )


def save_results(directory: Path, out_records: list[DemoResult]) -> None:
    out_dir = ensure_directory(directory)
    out_file = out_dir / "demo_results.json"
    write_json(out_file, [asdict(record) for record in out_records], indent=2)

    logger.info("Wrote {} demo records to {}", len(out_records), out_file)
    logger.info("Demo completed with routing only")
