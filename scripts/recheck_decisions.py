#!/usr/bin/env python3
"""Recompute archived holdout decisions from exported paired endpoints on CPU.

Reads decisions.csv and decisions_full.json without modifying either. The
full record supplies exactly the original train/holdout indices. OOF rows
are descriptive and are deliberately outside this deployment comparison.
"""
import argparse
import csv
import json
from pathlib import Path
from software.mars.src.policy_decision import decide_policy

MENU = ('none', 'adashield', 'smoothvlm+adashield+rapguard')


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    read = lambda name: list(csv.DictReader((args.inputs/name).open()))
    endpoints, metadata = read('input_endpoints.csv'), read('input_metadata.csv')
    # series field names are preserved in the metadata export; endpoints name
    # old/fresh explicitly. Derive primary membership from fresh IDs below.
    fresh_ids = {r['id'] for r in endpoints if r['dataset'] == 'fresh'}
    primary = {r['id'] for r in metadata if r['id'] in fresh_ids and not r['stratum'].startswith('ordinary')}
    full = json.loads((args.inputs/'decisions_full.json').read_text())
    checks = []
    for old in read('decisions.csv'):
        if old['mode'] != 'all_old_to_fresh_component': continue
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
        differences = [k for k in saved if saved[k] != new[k]]
        # CSV is an independent serialized check of all non-fold fields.
        csv_differences = []
        for k, v in new.items():
            if k == 'folds': continue
            expected = old[k]
            if isinstance(v, dict): expected = json.loads(expected)
            elif isinstance(v, (int, float)): expected = type(v)(expected)
            if expected != v: csv_differences.append(k)
        checks.append(dict(model=model, weight=weight, decision=new['decision'],
                           differing_fields=differences, csv_differing_fields=csv_differences))
    args.out.mkdir(parents=True, exist_ok=True)
    result = {'checked': len(checks), 'identical': sum(not r['differing_fields'] and not r['csv_differing_fields'] for r in checks),
              'constant': sum(r['decision'] == 'constant' for r in checks), 'checks': checks}
    (args.out/'decision_recheck.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'checks'}))
    assert result['checked'] == result['identical'] == result['constant'] == 20


if __name__ == '__main__': main()
