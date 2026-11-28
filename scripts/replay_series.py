#!/usr/bin/env python3
"""Replay a saved series cohort or compare its labels. See docs/tools.md#saved-series-replay-and-label-comparison."""
import argparse
import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path


_CLI_DESCRIPTION = """Owner-run model replay and exact-cohort label comparison; no downloads.

generate reads saved series JSONL and an explicit relocated input map:
 {sample_id, image_path, image_file_sha256}. The map must originate from the
 archived inputs. A newly computed digest alone cannot establish old input
 identity. Outputs are new files, never appended to the series checkpoints.

compare accepts separately judged JSONL with {sample_id, <field>: bool|null,
 judge_contract_sha256}. Both label files must have the exact selected cohort
 and the same supplied judge contract. Missing/null labels remain unresolved.
"""


@dataclass(frozen=True, slots=True, eq=False)
class _CohortEntry(Sequence[dict]):
    saved: dict
    relocated: dict

    def __iter__(self):
        yield self.saved
        yield self.relocated

    def __len__(self):
        return 2

    def __getitem__(self, index):
        return tuple(self)[index]

    def __eq__(self, other):
        if isinstance(other, _CohortEntry):
            return tuple(self) == tuple(other)
        if isinstance(other, tuple):
            return tuple(self) == other
        return NotImplemented

    def __hash__(self):
        return hash(tuple(self))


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
    """Select a deterministic balanced replay cohort. See docs/tools.md#saved-series-replay-and-label-comparison."""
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
    return [_CohortEntry(saved=row, relocated=images[row["sample_id"]]) for row in selected]


def generate(args):
    backend = import_module("mars_routing._replay_generation")
    return backend.generate(args, records, select_cohort)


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
    parser = argparse.ArgumentParser(description=_CLI_DESCRIPTION)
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
