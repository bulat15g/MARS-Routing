"""Fit a classifier from exported rows and write its policy. See docs/tools.md#offline-classifier-tools."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


from mars_routing.calibration import (
    FIT_SCORES, FitScore, ModelTier, fit_policy_records, load_fit_config, load_fit_export_record,
)


_CLI_DESCRIPTION = """Tune the input-type classifier on exported rows and save it with a route table."""


def main() -> None:
    parser = argparse.ArgumentParser(description=_CLI_DESCRIPTION)
    parser.add_argument("--fit-rows", type=Path, required=True)
    parser.add_argument("--fit-manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--routing-table", type=Path, help="Complete JSON route table; design default if omitted")
    parser.add_argument("--score", choices=FIT_SCORES, default=FitScore.MACRO_F1_MINUS_ATTACK_TO_CLEAN.value)
    parser.add_argument("--outcomes", type=Path,
                        help="JSON sample_id -> route -> utility on fit rows only")
    parser.add_argument("--model-tier", choices=[tier.value for tier in ModelTier], default=ModelTier.MEDIUM.value)
    args = parser.parse_args()
    export = load_fit_export_record(args.fit_rows, args.fit_manifest)
    config = load_fit_config(args.config)
    table = None
    if args.routing_table is not None:
        with args.routing_table.open(encoding="utf-8") as stream:
            table = json.load(stream)
    outcomes = None
    if args.outcomes is not None:
        with args.outcomes.open(encoding="utf-8") as stream:
            outcomes = json.load(stream)
    result = fit_policy_records(
        export, config, routing_table=table, score=args.score,
        outcomes=outcomes, model_tier=args.model_tier,
    )
    policy = result.policy
    args.out_dir.mkdir(parents=True, exist_ok=False)
    documents = {"policy.json": policy.to_wire(), "candidate-log.json": result.candidate_log()}
    for name, value in documents.items():
        (args.out_dir / name).write_text(
            json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    provenance = {
        "policy_sha256": policy.sha256,
        "fit_rows_sha256": export.manifest.fit_rows_sha256,
        "source_namespace": export.manifest.source_namespace,
        "selected_features": list(policy.classifier.selected_features),
        "selected_depth": policy.search.selected_depth,
        "n_rows": policy.fit_provenance.n_rows,
        "n_groups": policy.fit_provenance.n_groups,
        "scope": "input-type classifier tuned on exported rows; route table supplied or design default; end-to-end safety not evaluated",
    }
    (args.out_dir / "provenance.json").write_text(
        json.dumps(provenance, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(provenance, sort_keys=True))


if __name__ == "__main__":
    main()
