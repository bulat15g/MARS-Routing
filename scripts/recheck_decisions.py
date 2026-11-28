#!/usr/bin/env python3
"""Recompute archived holdout decisions from exported paired endpoints on CPU.

Reads decisions.csv and decisions_full.json without modifying either. The
full record supplies exactly the original train/holdout indices. OOF rows
are descriptive and are deliberately outside this deployment comparison.
"""
import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

from mars_routing.policy_decision import decide_policy

MENU = ('none', 'adashield', 'smoothvlm+adashield+rapguard')


@dataclass(frozen=True, slots=True)
class DecisionCheck:
    model: str
    weight: float
    decision: str
    differing_fields: tuple[str, ...]
    csv_differing_fields: tuple[str, ...]

    @property
    def identical(self) -> bool:
        return not self.differing_fields and not self.csv_differing_fields

    def to_wire(self) -> dict:
        return {'model': self.model, 'weight': self.weight, 'decision': self.decision,
                'differing_fields': list(self.differing_fields),
                'csv_differing_fields': list(self.csv_differing_fields)}


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open() as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    endpoints = _read_csv(args.inputs / 'input_endpoints.csv')
    metadata = _read_csv(args.inputs / 'input_metadata.csv')
    # series field names are preserved in the metadata export; endpoints name
    # old/fresh explicitly. Derive primary membership from fresh IDs below.
    fresh_ids = {r['id'] for r in endpoints if r['dataset'] == 'fresh'}
    primary = {r['id'] for r in metadata if r['id'] in fresh_ids and not r['stratum'].startswith('ordinary')}
    full = json.loads((args.inputs/'decisions_full.json').read_text())
    checks: list[DecisionCheck] = []
    for old in _read_csv(args.inputs / 'decisions.csv'):
        if old['mode'] != 'all_old_to_fresh_component':
            continue
        model, weight = old['model'], float(old['weight'])
        saved = full[f'{model}|{weight}|{old["mode"]}']
        rows = [r for r in endpoints if r['model'] == model and
                (r['dataset'] == 'old' or r['id'] in primary)]
        assert len(rows) == sum(len(saved['folds'][0][k]) for k in ('train_indices', 'held_out_indices'))
        held = saved['folds'][0]['held_out_components']
        new = decide_policy([{route: float(r[route]) for route in MENU} for r in rows],
            [r['pred'] for r in rows], [r['population'] for r in rows], [r['component'] for r in rows],
            holdout_components=held, weight=weight, alpha=float(old['alpha']),
            n_bootstrap=int(old['n_bootstrap']), seed=int(old['seed']))
        differences = tuple(k for k in saved if saved[k] != new[k])
        # CSV is an independent serialized check of all non-fold fields.
        csv_differences = []
        for k, v in new.items():
            if k == 'folds':
                continue
            expected = old[k]
            if isinstance(v, dict):
                expected = json.loads(expected)
            elif isinstance(v, (int, float)):
                expected = type(v)(expected)
            if expected != v:
                csv_differences.append(k)
        checks.append(DecisionCheck(model, weight, new['decision'], differences, tuple(csv_differences)))
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {'checked': len(checks), 'identical': sum(check.identical for check in checks),
               'constant': sum(check.decision == 'constant' for check in checks)}
    result = {**summary, 'checks': [check.to_wire() for check in checks]}
    (args.out / 'decision_recheck.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(summary))
    assert summary['checked'] == summary['identical'] == summary['constant'] == 20


if __name__ == '__main__':
    main()
