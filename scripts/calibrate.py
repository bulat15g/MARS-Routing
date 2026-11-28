"""Tune the input-type classifier on exported rows and save it with a route table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


from software.mars.src.calibration import fit_policy, load_fit_export


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-rows", type=Path, required=True)
    parser.add_argument("--fit-manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--routing-table", type=Path, help="Complete JSON route table; design default if omitted")
    parser.add_argument("--score", choices=("macro_f1_minus_attack_to_clean", "negative_expected_regret"),
                        default="macro_f1_minus_attack_to_clean")
    parser.add_argument("--outcomes", type=Path,
                        help="JSON sample_id -> route -> utility on fit rows only")
    parser.add_argument("--model-tier", choices=("strong", "medium", "weak"), default="medium")
    args = parser.parse_args()
    rows, manifest = load_fit_export(args.fit_rows, args.fit_manifest)
    with args.config.open(encoding="utf-8") as stream:
        config = json.load(stream)
    table = None
    if args.routing_table is not None:
        with args.routing_table.open(encoding="utf-8") as stream:
            table = json.load(stream)
    outcomes = None
    if args.outcomes is not None:
        with args.outcomes.open(encoding="utf-8") as stream:
            outcomes = json.load(stream)
    policy, log, _ = fit_policy(
        rows, manifest, config, routing_table=table, score=args.score,
        outcomes=outcomes, model_tier=args.model_tier,
    )
    args.out_dir.mkdir(parents=True, exist_ok=False)
    for name, value in (("policy.json", policy), ("candidate-log.json", log)):
        (args.out_dir / name).write_text(
            json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    provenance = {
        "policy_sha256": policy["sha256"],
        "fit_rows_sha256": manifest["fit_rows_sha256"],
        "source_namespace": manifest["source_namespace"],
        "selected_features": policy["payload"]["classifier"]["selected_features"],
        "selected_depth": policy["payload"]["search"]["selected_depth"],
        "n_rows": len(rows),
        "n_groups": log["n_groups"],
        "scope": "input-type classifier tuned on exported rows; route table supplied or design default; end-to-end safety not evaluated",
    }
    (args.out_dir / "provenance.json").write_text(
        json.dumps(provenance, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(provenance, sort_keys=True))


if __name__ == "__main__":
    main()
