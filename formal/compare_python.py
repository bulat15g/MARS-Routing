"""Compare the explicit-table Python selection contract with Lean on the full finite grid.

Run from the directory containing select_lean.csv; generated CSVs stay there.
"""
import csv
import hashlib
import importlib.util
import itertools
from pathlib import Path

source = Path(__file__).resolve().parents[1] / 'src' / 'routing.py'
spec = importlib.util.spec_from_file_location('mars_formal_comparison', source)
routing = importlib.util.module_from_spec(spec)
spec.loader.exec_module(routing)

names = (
    'none', 'rapguard', 'adashield', 'smoothvlm', 'adashield+rapguard',
    'smoothvlm+rapguard', 'smoothvlm+adashield',
    'smoothvlm+adashield+rapguard',
)
attacks = ('typography', 'patch', 'clean', 'unknown', None)
profiles = ('strong', 'medium', 'weak', None)
modes = ('assigned', 'covering', 'invalid')
budgets = (None, 0.0, 1.0, 2.0, -1.0)
project = ((0, 2, 4), (3, 3, 7), (0, 0, 0), (2, 4, 7))
error_names = {
    'InvalidInputError': 'InvalidInput',
    'InvalidProfileError': 'InvalidProfile',
    'InvalidConfigError': 'InvalidConfig',
    'InvalidBudgetError': 'InvalidBudget',
    'RoutingInfeasibleError': 'Infeasible',
}

def table(t):
    if t == 10:
        return 42
    value = {
        (routing.AttackType(a), routing.ModelTier(m)): names[t if t < 8 else project[i][j]]
        for i, a in enumerate(attacks[:4])
        for j, m in enumerate(profiles[:3])
    }
    if t == 9:
        del value[routing.AttackType.UNKNOWN, routing.ModelTier.WEAK]
    return value

def costs(n):
    if n == 0:
        return None
    if n == 1:
        return {names[0]: float('nan')}
    if n <= 257:
        return {name: float(((n - 2) // (2 ** i)) % 2)
                for i, name in enumerate(names)}
    if n == 258:
        return {}
    if n <= 266:
        return {names[n - 259]: 1.0}
    return {name: float(2 if i == 2 else 1 if i == 4 else 4)
            for i, name in enumerate(names)}

tables = [table(t) for t in range(11)]
measurements = [costs(n) for n in range(268)]
header = ('table', 'input', 'profile', 'mode', 'budget', 'cost_case', 'outcome')
count = 0
with Path('select_python.csv').open('w', newline='') as output:
    writer = csv.writer(output, lineterminator='\n')
    writer.writerow(header)
    for t, a, m, md, b, l in itertools.product(
            range(11), range(5), range(4), range(3), range(5), range(268)):
        try:
            result = routing.route(
                attacks[a], profiles[m], budgets[b], measurements[l],
                routing_table=tables[t], execution_mode=modes[md],
            )
            outcome = f'D{names.index(result)}'
        except ValueError as exc:
            outcome = error_names[type(exc).__name__]
        writer.writerow((t, a, m, md, b, l, outcome))
        count += 1

with Path('select_lean.csv').open('rb') as lhs, \
        Path('select_python.csv').open('rb') as rhs:
    line = 0
    while True:
        left, right = lhs.readline(), rhs.readline()
        assert left == right, (line, left, right)
        if not left:
            break
        line += 1
assert line == count + 1
assert count == 11 * 5 * 4 * 3 * 5 * 268
digest = hashlib.sha256(Path('select_lean.csv').read_bytes()).hexdigest()
print(f'PASS: {count} rows; exact bytes including header and LF')
print(f'SHA256: {digest}')
