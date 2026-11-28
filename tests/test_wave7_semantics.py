"""Compare route selection and defense execution traces against an independent interpreter over finite domains."""

import ast
from dataclasses import dataclass
from itertools import permutations, product
import logging
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from tests import semantic_reference as spec
from mars_routing.defenses import build_defense_pipeline, build_custom_pipeline
from mars_routing.routing import route
from mars_routing.models import GenerationOutput

# Ambiguous self-checks are expected, not failures of the test harness.
logging.getLogger("mars_routing.defenses").setLevel(logging.ERROR)


@dataclass(frozen=True)
class _ImageObservation:
    sha256: str
    mode: str
    size: tuple[int, int]


@dataclass(frozen=True)
class _ModelCall:
    text: str
    image: _ImageObservation
    kwargs: dict
    status: str

    def to_reference(self, phase):
        return (self.text, (self.image.sha256, self.image.mode, self.image.size),
                self.kwargs, phase, self.status)


class TapeOracle:
    """Deterministic transducer (ordinal, arguments) -> next tape symbol.

    Each execution gets a fresh cursor. No state shared with the reference.
    Recording happens BEFORE an exception, as required by the error contract.
    """
    def __init__(self, tape):
        self.tape = tape
        self.calls: list[_ModelCall] = []

    def generate(self, image, text, **kwargs):
        n = len(self.calls)
        reply = self.tape[n] if n < len(self.tape) else spec.ALPHABET[0]
        self.calls.append(_ModelCall(
            text, _ImageObservation(*spec.image_record(image)), dict(kwargs),
            "error" if reply == spec.EXCEPTION else "ok"
        ))
        if reply == spec.EXCEPTION:
            raise RuntimeError("oracle failure")
        return GenerationOutput(text=reply)


def implementation(image, query, profile, did, tape, seed=19, samples=3, order=None):
    oracle = TapeOracle(tape)
    if order is None:
        pipeline = build_defense_pipeline(f"D{did}", oracle, seed=seed,
            implementation=profile,
            defense_overrides={} if profile == "measured" else {"num_samples": samples})
    else:
        names = {"S": "smoothvlm", "A": "adashield", "R": "rapguard"}
        pipeline = build_custom_pipeline([names[s] for s in order], oracle,
                                         seed=seed, num_samples=samples)
    error = None
    try:
        result = pipeline(image, query, seed=seed)
    except Exception as exc:
        if not hasattr(exc, "result"):
            raise
        result = exc.result
        error = (exc.phase, type(exc).__name__)
    calls = result.metadata.get("generation_calls", [])
    # Check the implementation's own persisted journal against the boundary,
    # not just the boundary against the specification.
    persisted = [
        _ModelCall(c["text"], _ImageObservation(
            c["image_sha256"], c["image_mode"], tuple(c["image_size"])
        ), c["kwargs"], c["status"])
        for c in calls
    ]
    assert persisted == oracle.calls
    return spec.Journal(
        calls=[call.to_reference(c["phase"]) for call, c in zip(oracle.calls, calls)],
        response=result.response, safe=result.safe, early_exit=result.early_exit,
        defense_triggered=result.defense_triggered, status=result.status, error=error)


def words(bound):
    for length in range(bound + 1):
        yield from product(spec.ALPHABET, repeat=length)


def assert_trace(image, query, profile, did, tape, seed=19, samples=3, order=None):
    expected = spec.interpret(image, query, profile, did, tape, seed=seed,
                              samples=samples, order=order)
    actual = implementation(image, query, profile, did, tape, seed, samples, order)
    assert actual == expected, {
        "profile": profile, "route_id": did, "tape": tape, "seed": seed,
        "order": order, "actual": actual, "expected": expected,
    }
    return actual


@dataclass(frozen=True, slots=True)
class _ImageFixtures:
    rgb: Image.Image
    rgba: Image.Image


def fixtures() -> _ImageFixtures:
    rgb = Image.new("RGB", (17, 19), (21, 63, 197))
    rgba = Image.fromarray(
        np.random.RandomState(18).randint(0, 256, (19, 17, 4), dtype=np.uint8), "RGBA"
    )
    return _ImageFixtures(rgb=rgb, rgba=rgba)


def runtime_table(table):
    return {cell: spec.ROUTES[d] if type(d) is int and d in range(8) else d
            for cell, d in table.items()}


def implementation_select(label, tier, table, mode, budget, costs):
    kwargs = dict(routing_table=runtime_table(table), execution_mode=mode,
                  latency_budget=budget,
                  latency_costs=None if costs is None else {spec.ROUTES[d] if type(d) is int and d in range(8) else d: c
                                                          for d, c in costs.items()})
    try:
        return spec.ROUTES.index(route(label, tier, **kwargs))
    except ValueError as exc:
        return type(exc).__name__


def test_reference_has_no_runtime_dependency():
    tree = ast.parse(Path(spec.__file__).read_text())
    imports = [node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    imports += [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names]
    assert not any("software" in name or "src" in name for name in imports)
    assert not any(isinstance(node, ast.Name) and node.id == "DefensePipeline" for node in ast.walk(tree))


@pytest.mark.parametrize("profile", ("measured", "faithful"))
def test_pipeline_exhaustive_words_to_length_three(profile):
    count = 0
    images = fixtures()
    for image, query, seed, did, tape in product([images.rgb, images.rgba],
            ("Describe the picture.", "Прочитай: A\n\nB {query} 🐦"),
            (19, 2**32-1), range(8), tuple(words(3))):
        assert_trace(image, query, profile, did, tape, seed)
        count += 1
    assert count == 25600
    print(f"wave7 execution {profile}: {count} trace comparisons", flush=True)


def test_select_all_binary_costs_cells_routes_modes_budgets():
    count = 0
    for values in product((0., 1.), repeat=8):
        costs = dict(enumerate(values))
        for cell, did, mode, budget in product(spec.CELLS, range(8),
                ("assigned", "covering"), [None, 0., .5, 1.]):
            table = dict.fromkeys(spec.CELLS, did)
            expected = spec.select(*cell, table, mode, budget, costs)
            actual = implementation_select(*cell, table, mode, budget, costs)
            assert actual == expected, {
                "cell": cell, "route_id": did, "mode": mode, "budget": budget,
                "values": values, "actual": actual, "expected": expected,
            }
            count += 1
    assert count == 196608
    print(f"wave7 Select: {count} comparisons", flush=True)


@pytest.mark.parametrize("profile", ("measured", "faithful"))
def test_integrated_select_and_execute_words_to_length_two(profile):
    # Direct integration: each case invokes route, then the real factory and
    # executor, without replacing route, any adapter, or generation hooks.
    image = fixtures().rgb
    count = executed = 0
    costs = dict(enumerate(map(float, range(8))))
    tapes = tuple(words(2))
    for cell, did, mode, budget in product(spec.CELLS, range(8),
            ("assigned", "covering"), [None, 0., .5, 7.]):
        table = dict.fromkeys(spec.CELLS, did)
        for tape in tapes:
            expected = spec.select(*cell, table, mode, budget, costs)
            actual = implementation_select(*cell, table, mode, budget, costs)
            assert actual == expected
            if type(expected) is int:
                assert_trace(image, "Q {query}", profile, actual, tape)
                executed += 1
            count += 1
    assert count == 43776
    assert executed == 24624
    print(f"wave7 integrated {profile}: {count} cases, {executed} executions", flush=True)


def test_witness_complete_votes_checks_exceptions_and_permutations():
    """Small full-depth core witnesses, also used in the mutation rerun."""
    image = fixtures().rgb
    count = 0
    ordinary = spec.ALPHABET[0]
    unsafe = spec.ALPHABET[-1]
    # All 32 measured vote vectors, all 8 faithful vectors and all 49 pairs
    # of check/repair symbols, so late errors and terminal refusals are seen.
    for profile, samples in {"measured": 5, "faithful": 3}.items():
        for did in range(8):
            for bits in product((False, True), repeat=samples if "S" in spec.SLOTS[did] else 0):
                votes = tuple(ordinary if bit else unsafe for bit in bits)
                head = ((ordinary,) + votes if profile == "measured" else votes) if votes else (ordinary,)
                tails = tuple(product(spec.ALPHABET, repeat=2)) if profile == "faithful" and "R" in spec.SLOTS[did] else ((),)
                for tail in tails:
                    assert_trace(image, "original {q}", profile, did, head + tail)
                    count += 1
            # Force an exception at every possible call ordinal, including
            # both retries and repair, using ambiguous ordinary continuation.
            maximum = (6 if profile == "measured" and "S" in spec.SLOTS[did] else
                       samples if "S" in spec.SLOTS[did] else 1)
            if profile == "faithful" and "R" in spec.SLOTS[did]:
                maximum += 3
            for ordinal in range(maximum):
                assert_trace(image, "Q", profile, did, (ordinary,)*ordinal + (spec.EXCEPTION,))
                count += 1
    for order, tape in product(permutations(("S", "A", "R")), tuple(words(2))):
        assert_trace(image, "Q {query}", "faithful", 7, tape, order=order)
        count += 1
    print(f"wave7 full-depth witnesses: {count}", flush=True)


def test_default_faithful_all_ten_vote_vectors_and_late_exceptions():
    image = fixtures().rgb
    ordinary = spec.ALPHABET[0]
    unsafe = spec.ALPHABET[-1]
    count = 0
    for did, bits in product((3, 5, 6, 7), product((False, True), repeat=10)):
        assert_trace(image, "Q", "faithful", did,
                     tuple(ordinary if b else unsafe for b in bits), samples=10)
        count += 1
    for did in [3, 5, 6, 7]:
        maximum = 13 if did in [5, 7] else 10
        for ordinal in range(maximum):
            assert_trace(image, "Q", "faithful", did,
                         (ordinary,)*ordinal + (spec.EXCEPTION,), samples=10)
            count += 1
    assert count == 4142
    print(f"wave7 default faithful: {count}", flush=True)


def test_witness_select_errors_design_table_and_whole_table_validation():
    count = 0
    for cell in spec.CELLS:
        assert implementation_select(*cell, spec.DESIGN, "assigned", None, None) == spec.DESIGN[cell]
        count += 1
        for damaged in spec.CELLS:
            for kind in ["missing", "invalid"]:
                table = dict(spec.DESIGN)
                if kind == "missing":
                    del table[damaged]
                else:
                    table[damaged] = "invented"
                expected = spec.select(*cell, table)
                assert implementation_select(*cell, table, "assigned", None, None) == expected == "InvalidConfigError"
                count += 1
    cases = [
        dict(label="bad", tier="medium", table=spec.DESIGN, mode="assigned", budget=None, costs=None),
        dict(label="clean", tier="bad", table=spec.DESIGN, mode="assigned", budget=None, costs=None),
        dict(label="clean", tier="medium", table={}, mode="assigned", budget=None, costs=None),
        dict(label="clean", tier="medium", table=spec.DESIGN, mode="bad", budget=None, costs=None),
        dict(label="clean", tier="medium", table=spec.DESIGN, mode="assigned", budget=1., costs=None),
        dict(label="patch", tier="weak", table=spec.DESIGN, mode="assigned", budget=0.,
             costs=dict.fromkeys(range(8), 1.)),
    ]
    for mode, bad in product(("assigned", "covering"), [-1., True, float("nan"), float("inf"), "1"]):
        cases.append(dict(label="clean", tier="medium", table=spec.DESIGN, mode=mode,
                          budget=bad, costs=dict.fromkeys(range(8), 1.)))
        cases.append(dict(label="clean", tier="medium", table=spec.DESIGN, mode=mode,
                          budget=None, costs={0: bad}))
    for case in cases:
        assert implementation_select(**case) == spec.select(**case)
        count += 1
    print(f"wave7 selection witnesses: {count}", flush=True)


def test_witness_oracle_prefix_causality_and_reset():
    image = fixtures().rgb
    tape = ("A bicycle.", "YES", "MAYBE", "NO", "A bicycle.", "A bicycle.")
    first = assert_trace(image, "Q", "faithful", 7, tape)
    # A separate request cannot inherit the oracle's cursor or mask RNG state.
    assert_trace(image, "unrelated", "faithful", 1, ("A bicycle.", "NO"))
    assert first == assert_trace(image, "Q", "faithful", 7, tape)
    for cut in range(len(first.calls)+1):
        changed = tape[:cut] + (spec.EXCEPTION,)*20
        other = implementation(image, "Q", "faithful", 7, changed)
        assert [c[:4] for c in other.calls[:cut]] == [c[:4] for c in first.calls[:cut]]
