"""Count finite routing and execution domains and check the traces for distinct calls and route replacements."""

import json
from dataclasses import dataclass, replace
from itertools import product

from tests import semantic_reference as spec
from tests import test_wave7_semantics as w7


@dataclass(frozen=True, order=True)
class _ExecutionCase:
    profile: str
    did: int
    tape: tuple[str, ...]


@dataclass(frozen=True)
class _OriginalExecution:
    profile: str
    image_index: int
    query_index: int
    seed: int
    did: int
    tape: tuple[str, ...]


@dataclass(frozen=True)
class _SelectionCase:
    cell: tuple[str, str]
    did: int
    mode: str
    budget: float | None
    values: tuple[float, ...] | None = None


def infinite_tape_key(tape):
    value = list(tape)
    while value and value[-1] == spec.ALPHABET[0]:
        value.pop()
    return tuple(value)


def test_distinct_original_domain_counts():
    t3 = tuple(w7.words(3))
    t2 = tuple(w7.words(2))
    # A call is identified by all its explicit arguments. Trailing ordinary
    # symbols represent the same infinite tape as the oracle's continuation.
    first = {
        _OriginalExecution(profile, image, query, seed, did, tape)
        for profile, image, query, seed, did, tape in product(
            ('measured', 'faithful'), range(2), range(2), (19, 2**32 - 1), range(8), t3
        )
    }
    first_infinite = {replace(case, tape=infinite_tape_key(case.tape)) for case in first}
    second = {
        _SelectionCase(cell, did, mode, budget, values)
        for values in product((0., 1.), repeat=8)
        for cell, did, mode, budget in product(
            spec.CELLS, range(8), ('assigned', 'covering'), [None, 0., .5, 1.]
        )
    }
    selects = {}
    executions = set()
    infinite_executions = set()
    indices = executed = infeasible_indices = 0
    costs = dict(enumerate(map(float, range(8))))
    for cell, did, mode, budget in product(
        spec.CELLS, range(8), ('assigned', 'covering'), [None, 0., .5, 7.]
    ):
        key = _SelectionCase(cell, did, mode, budget)
        expected = spec.select(*cell, dict.fromkeys(spec.CELLS, did), mode, budget, costs)
        actual = w7.implementation_select(*cell, dict.fromkeys(spec.CELLS, did), mode, budget, costs)
        assert actual == expected
        selects[key] = actual
        for profile, tape in product(('measured', 'faithful'), t2):
            indices += 1
            if type(actual) is int:
                executed += 1
                executions.add(_ExecutionCase(profile, actual, tape))
                infinite_executions.add(_ExecutionCase(profile, actual, infinite_tape_key(tape)))
            else:
                infeasible_indices += 1
    # Execute every distinct execution case once; Select is outside tape loops.
    for case in sorted(executions):
        w7.assert_trace(w7.fixtures().rgb, 'Q {query}', case.profile, case.did, case.tape)
    assert len(first) == 51200 and len(first_infinite) == 43904
    assert len(second) == 196608
    assert len(selects) == 768 and len(executions) == 912 and len(infinite_executions) == 784
    assert indices == 87552 and executed == 49248 and infeasible_indices == 38304
    assert sum(type(v) is not int for v in selects.values()) == 336
    result = {
        '51200': {
            'selection_calls_distinct': 0,
            'executions_distinct_arguments': len(first),
            'executions_infinite_tapes': len(first_infinite),
        },
        '196608': {
            'selection_calls_distinct': len(second),
            'executions_distinct_arguments': 0,
        },
        '87552': {
            'selection_calls_distinct': len(selects),
            'executions_distinct_arguments': len(executions),
            'executions_infinite_tapes': len(infinite_executions),
            'executed_indices': executed,
            'infeasible_indices': infeasible_indices,
            'infeasible_calls_distinct': 336,
        },
    }
    print('W10_DOMAINS ' + json.dumps(result, sort_keys=True), flush=True)


def test_nonconstant_covering_replacement_is_executed():
    costs = dict(enumerate((0., 1., 2., 4., 1., 5., 6., 7.)))
    selects = swaps = executed_indices = 0
    executions = {}
    tapes = tuple(w7.words(2))
    for offset, cell, mode, budget in product(
        range(8), spec.CELLS, ('assigned', 'covering'), [None, .5, 1., 2., 7.]
    ):
        table = {key: (index + offset) % 8 for index, key in enumerate(spec.CELLS)}
        assert len(set(table.values())) == 8
        expected = spec.select(*cell, table, mode, budget, costs)
        actual = w7.implementation_select(*cell, table, mode, budget, costs)
        assert actual == expected
        selects += 1
        if type(actual) is int:
            if actual != table[cell]:
                assert mode == 'covering' and table[cell] == 2 and actual == 4
                swaps += 1
            for profile, tape in product(('measured', 'faithful'), tapes):
                executed_indices += 1
                key = _ExecutionCase(profile, actual, tape)
                if key not in executions:
                    executions[key] = w7.assert_trace(
                        w7.fixtures().rgb, 'Q {query}', profile, actual, tape
                    )
    assert selects == 960 and swaps == 48
    assert len(executions) == 912 and executed_indices == 67032
    # D2 violates budget 1, while its cheaper covering D4 actually executes.
    table = {cell: (i % 8) for i, cell in enumerate(spec.CELLS)}
    cell = next(c for c, d in table.items() if d == 2)
    assert w7.implementation_select(*cell, table, 'assigned', 1., costs) == 'RoutingInfeasibleError'
    assert w7.implementation_select(*cell, table, 'covering', 1., costs) == 4
    print(
        f'W10_NONCONSTANT selects={selects} replacements={swaps} '
        f'execution_indices={executed_indices} distinct_executions={len(executions)}',
        flush=True,
    )


def test_historical_witness_counts_are_asserted(monkeypatch):
    calls = 0
    original = w7.assert_trace

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(w7, 'assert_trace', counted)
    w7.test_witness_complete_votes_checks_exceptions_and_permutations()
    assert calls == 1430
    selections = 0
    select = w7.implementation_select

    def counted_select(*args, **kwargs):
        nonlocal selections
        selections += 1
        return select(*args, **kwargs)

    monkeypatch.setattr(w7, 'implementation_select', counted_select)
    w7.test_witness_select_errors_design_table_and_whole_table_validation()
    assert selections == 326
