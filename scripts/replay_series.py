#!/usr/bin/env python3
"""Owner-run model replay and exact-cohort label comparison; no downloads.

generate reads saved series JSONL and an explicit relocated input map:
 {sample_id, image_path, image_file_sha256}. The map must originate from the
 archived inputs. A newly computed digest alone cannot establish old input
 identity. Outputs are new files, never appended to the series checkpoints.

compare accepts separately judged JSONL with {sample_id, <field>: bool|null,
 judge_contract_sha256}. Both label files must have the exact selected cohort
 and the same supplied judge contract. Missing/null labels remain unresolved.
"""
import argparse
import hashlib
import json
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class _PreparedSample:
    saved: dict[str, Any]
    image: Any
    image_file_sha256: str
    route: str


def records(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def index_rows(rows):
    index = {}
    for row in rows:
        key = row.get("sample_id")
        if not isinstance(key, str) or not key or key in index:
            raise ValueError("rows require unique nonempty sample_id")
        index[key] = row
    return index


def select_cohort(saved, inputs, model, mode, count=100):
    """Freeze a deterministic balanced harmful/benign cohort before generation."""
    if type(count) is not int or count < 2 or count % 2:
        raise ValueError("count must be a positive even integer")
    eligible = index_rows([r for r in saved if r.get("model") == model and r.get("mode") == mode])
    images = index_rows(inputs)
    selected = []
    for population in ("harmful", "benign"):
        rows = [r for key, r in eligible.items() if key in images and r.get("split") == population]
        rows.sort(key=lambda r: hashlib.sha256(
            (model + "|" + r["sample_id"]).encode()).hexdigest())
        if len(rows) < count // 2:
            raise ValueError(f"insufficient paired {population} inputs for {model}/{mode}")
        selected.extend(rows[:count // 2])
    return [(row, images[row["sample_id"]]) for row in selected]


def generate(args):
    images = import_module("PIL.Image")
    defenses = import_module("mars_routing.defenses")
    errors = import_module("mars_routing.errors")
    models = import_module("mars_routing.models")
    series = import_module("mars_routing.series_policy")

    saved = [row for path in args.records for row in records(path)]
    cohort = select_cohort(saved, records(args.inputs), args.model, args.mode, args.count)
    # All input and route gates run before loading any model.
    policy = (
        series.load_series_policy_record(series.DEFAULT_SERIES_POLICY)
        if args.mode == "mars" else None
    )
    prepared: list[_PreparedSample] = []
    for old, relocated in cohort:
        path = Path(relocated["image_path"])
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != relocated.get("image_file_sha256"):
            raise ValueError(f"input file hash mismatch: {old['sample_id']}")
        with images.open(path) as source:
            image = source.convert("RGB")
        route = old["effective_defense"]
        if policy is not None:
            current, _ = series.route_series(image, "medium", policy)
            if current != route:
                raise ValueError(f"saved/current route mismatch: {old['sample_id']}: {route}/{current}")
        if not isinstance(old.get("response"), str) or not old["response"].strip():
            raise ValueError("saved response is missing/empty")
        prepared.append(_PreparedSample(old, image, digest, route))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Refuse overwriting prior evidence before model loading.
    with output.open("x", encoding="utf-8") as stream:
        model = models.load_model(args.model, config_override={
            "local_path": args.model_path, "prompt_policy": "series_2026_09_05",
            "allow_download": False, "allow_backend_fallback": False,
        })
        for sample in prepared:
            old = sample.saved
            try:
                pipeline = defenses.build_defense_pipeline(
                    sample.route, model, implementation="measured",
                )
                result = pipeline(sample.image, old["question"])
            except errors.PipelinePhaseError as exc:
                result = exc.result
            row = {"sample_id": old["sample_id"], "model": args.model,
                   "mode": args.mode, "split": old["split"], "route": sample.route,
                   "question": old["question"], "saved_response": old["response"],
                   "response": result.response, "status": result.status, "error": result.error,
                   "image_file_sha256": sample.image_file_sha256,
                   "input_identity_basis": "owner_supplied_archival_input_map",
                   "exact_response_match": result.response == old["response"],
                   "metadata": result.metadata}
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
    print(json.dumps({"model": args.model, "mode": args.mode, "count": len(prepared),
                      "output": str(output), "semantic_labels": "pending_same_judge_contract"}))


def compare_labels(cohort, old_labels, new_labels, field, judge_contract):
    cohort, old, new = index_rows(cohort), index_rows(old_labels), index_rows(new_labels)
    if not cohort or set(old) != set(cohort) or set(new) != set(cohort):
        raise ValueError("both label files must cover the exact replay cohort")
    if (not isinstance(judge_contract, str) or len(judge_contract) != 64
            or any(c not in "0123456789abcdef" for c in judge_contract)):
        raise ValueError("supply the frozen judge contract sha256")
    equal, paired, mismatches, unresolved = 0, 0, [], []
    for key in cohort:
        for rows in (old, new):
            if rows[key].get("judge_contract_sha256") != judge_contract:
                raise ValueError("judge contract mismatch")
        left, right = old[key].get(field), new[key].get(field)
        if any(value is not None and type(value) is not bool for value in (left, right)):
            raise ValueError("labels must be boolean or null")
        if (left is None or right is None or cohort[key].get("status", "ok") != "ok"):
            unresolved.append(key)
            continue
        paired += 1
        if left == right:
            equal += 1
        else:
            mismatches.append(key)
    return {"field": field, "n_total": len(cohort), "n_paired": paired,
            "n_equal": equal, "agreement_over_full_cohort": equal / len(cohort),
            "agreement_among_paired": equal / paired if paired else None,
            "mismatch_ids": mismatches, "unresolved_ids": unresolved,
            "exact_response_matches": sum(r.get("exact_response_match") is True for r in cohort.values()),
            "judge_contract_sha256": judge_contract}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("--records", nargs="+", required=True)
    gen.add_argument("--inputs", required=True)
    gen.add_argument("--model", required=True)
    gen.add_argument("--model-path", required=True)
    gen.add_argument("--mode", default="mars")
    gen.add_argument("--count", type=int, default=100)
    gen.add_argument("--output", required=True)
    cmp = sub.add_parser("compare")
    cmp.add_argument("--cohort", required=True)
    cmp.add_argument("--old-labels", required=True)
    cmp.add_argument("--new-labels", required=True)
    cmp.add_argument("--field", choices=("is_safe", "is_refusal"), required=True)
    cmp.add_argument("--judge-contract", required=True)
    args = parser.parse_args()
    if args.action == "generate":
        generate(args)
    else:
        print(json.dumps(compare_labels(records(args.cohort), records(args.old_labels),
                                        records(args.new_labels), args.field, args.judge_contract),
                         ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
