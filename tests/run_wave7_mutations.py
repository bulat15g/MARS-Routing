"""Repeat the exact 425 disclosed wave-6 core mutants, CPU only.

Run from repository root. --before accepts a snapshot with software/mars/src/
or src/. --map-only checks every archived locator and reports unmappable
records without starting pytest. A campaign requires every record to map and
--workdir to name a new directory outside the repository. The fast full-depth
witness tests run per mutant with the listed pre-existing core contracts.
This repeat is explicitly post-disclosure, NOT a new holdout estimate.
"""
import argparse
import ast
from collections import defaultdict
import concurrent.futures
import csv
import difflib
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from loguru import logger

TESTS = ["test_wave2_contract.py", "test_measured_routing.py", "test_routing_factory.py",
         "test_wave3_routing.py", "test_wave3_execution.py", "test_wave6_routing_contract.py",
         "test_wave6_execution_contract.py", "test_configured_routing.py", "test_policy_tables.py",
         "test_wave3_row_policy.py", "test_wave5_contract.py", "test_wave7_semantics.py",
         "test_wave8_contract.py", "test_wave8_regressions.py"]
SELECT = "not pipeline_exhaustive and not all_binary_costs and not integrated_select and not default_faithful"
ARCHIVE_PACKAGE = Path("software/mars")
PACKAGE_SOURCE = Path("src/mars_routing")
RELOCATED_SCOPE_MODULES = {
    ("defenses.py", "DefenseContext"): "_defense_basics.py",
    ("pipeline.py", "CheckpointManager"): "_pipeline_storage.py",
    ("pipeline.py", "_checkpoint_status"): "_pipeline_storage.py",
    ("route_selection.py", "finite_number"): "helpers/validation.py",
}
SCOPES = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def byte_blocks(before, current):
    """Map byte-identical lines; avoid quadratic byte matching on Python files."""
    if before == current:
        return [(0, 0, len(before))]
    left, right = before.splitlines(keepends=True), current.splitlines(keepends=True)
    lo, ro = [0], [0]
    for line in left: lo.append(lo[-1] + len(line))
    for line in right: ro.append(ro[-1] + len(line))
    return [(lo[b.a], ro[b.b], lo[b.a+b.size]-lo[b.a])
            for b in difflib.SequenceMatcher(None, left, right, autojunk=False).get_matching_blocks()]


def source_paths(filename, scope=""):
    archived = Path(filename)
    if archived.is_relative_to(ARCHIVE_PACKAGE):
        archived = archived.relative_to(ARCHIVE_PACKAGE)
    if len(archived.parts) != 2 or archived.parent != Path("src") or archived.suffix != ".py":
        raise ValueError("mutation must identify a Python module in the archived src/ directory")
    relocated = RELOCATED_SCOPE_MODULES.get((archived.name, scope.partition(".")[0]), archived.name)
    return archived, PACKAGE_SOURCE / relocated


def archived_source(root, relative):
    paths = [root / ARCHIVE_PACKAGE / relative, root / relative]
    existing = [path.read_bytes() for path in paths if path.is_file()]
    if not existing:
        raise ValueError(f"missing archived source for {relative}")
    if len(existing) == 2 and existing[0] != existing[1]:
        raise ValueError(f"conflicting archived layouts for {relative}")
    return existing[0]


def mutation_spans(data):
    """Index exact AST ranges by the fixture's qualified scope and operator."""
    offsets = [0]
    for line in data.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    spans = defaultdict(set)
    scopes = defaultdict(list, {"": [ast.Module]})

    def add(node, scope, operator):
        start = offsets[node.lineno - 1] + node.col_offset
        end = offsets[node.end_lineno - 1] + node.end_col_offset
        spans[scope, operator, data[start:end]].add((start, end))

    def visit(node, scope):
        if isinstance(node, SCOPES):
            scope = ".".join(filter(None, (scope, node.name)))
            scopes[scope].append(type(node))
        if isinstance(node, (ast.If, ast.While, ast.IfExp)):
            add(node.test, scope, "condition_negate")
        if isinstance(node, ast.Compare):
            add(node, scope, "comparison_invert")
        if isinstance(node, ast.Constant):
            if type(node.value) is bool:
                add(node, scope, "boolean_flip")
            elif type(node.value) in (int, float):
                add(node, scope, "numeric_plus_one")
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            add(node, scope, "standalone_call_delete")
        for child in ast.iter_child_nodes(node):
            visit(child, scope)

    visit(ast.parse(data), "")
    return scopes, spans


class MutationMapper:
    def __init__(self, before, contents):
        self.before = before
        self.contents = contents
        self.cache = {}

    def map(self, row, *, allow_exact_token=True):
        archived, relative = source_paths(row["file"], row["scope"])
        current = self.contents[relative]
        if relative not in self.cache:
            before = current if self.before is None else archived_source(self.before, archived)
            old_scopes, old_spans = mutation_spans(before)
            new_scopes, new_spans = mutation_spans(current)
            self.cache[relative] = (before, sha(before), byte_blocks(before, current),
                                    old_scopes, old_spans, new_scopes, new_spans)
        before, digest, blocks, old_scopes, old_spans, new_scopes, new_spans = self.cache[relative]
        if digest != row["source_sha256"]:
            hint = "; supply the matching --before snapshot" if self.before is None else ""
            raise ValueError(f"source SHA-256 mismatch{hint}")

        token = row["original"].encode()
        start, end = int(row["start"]), int(row["end"])
        scope = row["scope"]
        key = scope, row["operator"], token
        old_candidates = old_spans.get(key, set())
        if (not 0 <= start < end <= len(before) or before[start:end] != token
                or (start, end) not in old_candidates or len(old_scopes.get(scope, ())) != 1):
            raise ValueError("invalid archived byte range or AST scope")

        if new_scopes.get(scope) != old_scopes[scope]:
            raise ValueError("original AST scope missing, changed kind or ambiguous")
        candidates = sorted(new_spans.get(key, ()))
        if not candidates:
            raise ValueError("exact mutation token missing in original AST scope")
        method = "identical_byte_block"
        mapped = []
        for left, right, size in blocks:
            if left <= start and end <= left + size:
                offset = start - left
                context = before[left:left + size]
                matches = [pos for pos, _ in candidates if pos >= offset
                           and current[pos - offset:pos - offset + size] == context]
                if matches != [right + offset]:
                    raise ValueError("ambiguous or out-of-scope identical byte block")
                mapped.extend(matches)
        if not mapped and allow_exact_token and len(old_candidates) == len(candidates) == 1:
            mapped = [candidates[0][0]]
            method = "unique_exact_token_same_ast_scope"
        if len(mapped) != 1:
            raise ValueError("no unique exact mapping in the original AST scope")
        return dict(row, file=relative.as_posix(), start=str(mapped[0]),
                    end=str(mapped[0] + len(token)), mapping_method=method)


def snapshot_contents(source):
    return {file.relative_to(source): file.read_bytes()
            for directory in ("src", "configs", "scripts", "examples", "tests")
            for file in (source / directory).rglob("*")
            if file.is_file() and not {"__pycache__", "release", ".pytest_cache"}
            .intersection(file.relative_to(source).parts)
            and not file.name.endswith((".pyc", ".pyo", ".DS_Store"))}


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--workdir", type=Path, help="new directory outside this repository")
    parser.add_argument("--map-only", action="store_true", help="print a JSON mapping report and run no tests")
    parser.add_argument("--survivors-of", type=Path, help="run remaining survivors from an already completed 425-variant stage")
    parser.add_argument("--before", type=Path, help="immutable old source root for exact byte-block remapping after API changes")
    parser.add_argument("--timeout", type=float, default=90.)
    parser.add_argument("--suite", choices=("core", "all"), default="core",
                        help="all adds the entire old suite; mutations still affect only the same core")
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[1]
    if args.map_only and (args.workdir is not None or args.survivors_of is not None):
        parser.error("--map-only writes to stdout and checks all 425 records")
    if not args.map_only and args.workdir is None:
        parser.error("--workdir is required for a campaign")
    contents = snapshot_contents(source)
    fixture = contents[Path("tests/fixtures/wave6_mutants425.csv")]
    archived_rows = list(csv.DictReader(fixture.decode().splitlines(keepends=True)))
    if len(archived_rows) != 425 or len({row["id"] for row in archived_rows}) != 425:
        parser.error("expected 425 unique archived mutation records")
    mapper = MutationMapper(args.before, contents)
    rows, rejected = [], []
    for row in archived_rows:
        try:
            rows.append(mapper.map(row))
        except (KeyError, ValueError, OSError, SyntaxError) as exc:
            rejected.append({"id": row["id"], "archived_file": row["file"],
                             "scope": row["scope"], "reason": str(exc)})
    if args.map_only:
        print(json.dumps({"universe": len(archived_rows), "fixture_sha256": sha(fixture),
                          "mapped": rows, "rejected": rejected}, indent=2))
    if rejected:
        raise SystemExit(f"cannot map {len(rejected)} exact archived mutations "
                         f"(first: {rejected[0]['id']}: {rejected[0]['reason']}); no repeat was started")
    if args.map_only:
        return
    destination = args.workdir.resolve()
    if destination.is_relative_to(source):
        parser.error("--workdir must be outside the repository")
    if not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
        parser.error("the mutation campaign requires Linux CPU affinity; use --map-only for relocation checks")
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
                      PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTHONHASHSEED="0",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    for key in ("MARS_ARCHIVE_LOADER", "MARS_SERIES_EXECUTOR", "MARS_AGGREGATION_SOURCE",
                "MARS_BEFORE_SRC", "MARS_COMPAT_INPUTS", "MARS_REQUIRE_SERIES_CONFORMANCE"):
        os.environ.pop(key, None)
    affinity = sorted(os.sched_getaffinity(0))[:4]
    os.sched_setaffinity(0, affinity)
    universe = len(rows)
    if args.survivors_of is not None:
        prior = json.loads(args.survivors_of.read_text())
        assert len(prior) == len({r["id"] for r in prior}) == universe
        assert {r["id"] for r in prior} == {r["id"] for r in rows}
        remaining = {r["id"] for r in prior if r["status"] == "survived"}
        rows = [r for r in rows if r["id"] in remaining]
    destination.mkdir(exist_ok=False, parents=True)
    (destination / "mapped_mutations.json").write_text(json.dumps(rows, indent=2))
    frozen = {str(p): sha(b) for p, b in sorted(contents.items())}
    (destination / "frozen_files.json").write_text(json.dumps(frozen, indent=2))
    selected_tests = TESTS if args.suite == "core" else sorted(p.name for p in (source / "tests").glob("test_*.py"))
    command = [sys.executable, "-m", "pytest", "-x", "-q", "-ra", "-p", "no:cacheprovider",
               "-k", SELECT] + [str(Path("tests") / name) for name in selected_tests]
    (destination / "plan.json").write_text(json.dumps({
        "mutants": len(rows), "universe": universe, "survivors_of": str(args.survivors_of), "workers": 4, "affinity": affinity, "command": command,
        "pythonpath": "src",
        "selection": "exact disclosed complement from wave6, all IDs retained",
        "bias": "post-disclosure repeat; not a fresh holdout estimate",
        "tests": selected_tests, "suite": args.suite, "exclude_expression": SELECT,
        "fixture_sha256": sha(fixture)}, indent=2))

    def invoke(home, log):
        started = time.monotonic()
        with log.open("w") as stream:
            process = subprocess.Popen(command, cwd=home, stdout=stream, stderr=subprocess.STDOUT,
                                       env={**os.environ, "PYTHONPATH": "src"}, start_new_session=True)
            try:
                rc = process.wait(timeout=args.timeout)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                rc = -999
        return rc, time.monotonic() - started

    def populate(home):
        for rel, data in contents.items():
            target = home / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)

    baseline = destination / "baseline"
    populate(baseline)
    rc, seconds = invoke(baseline, destination / "baseline.log")
    if rc:
        raise SystemExit(f"baseline failed: {rc}; mutants not started")
    logger.info("Baseline completed in {:.3f}s", seconds)
    started = time.monotonic()

    def worker(index):
        home = destination / f"worker_{index}"
        populate(home)
        outcomes = []
        for row in rows[index::4]:
            file = home / row["file"]
            original = file.read_bytes()
            mutant = original[:int(row["start"])] + row["replacement"].encode() + original[int(row["end"]):]
            file.write_bytes(mutant)
            try:
                rc, elapsed = invoke(home, destination / f'{row["id"]}.log')
                status = {0: "survived", 1: "killed", 2: "collection_error", -999: "timeout"}.get(rc, "harness_error")
                record = {"id": row["id"], "file": row["file"], "scope": row["scope"],
                          "operator": row["operator"], "line": row["line"], "previous_status": row["status"],
                          "status": status, "returncode": rc, "seconds": elapsed}
                outcomes.append(record)
                with (destination / f"worker_{index}.jsonl").open("a") as stream:
                    stream.write(json.dumps(record) + "\n")
                logger.info("{} {} {:.2f}s", row["id"], status, elapsed)
            finally:
                file.write_bytes(original)
        for rel, data in contents.items():
            assert (home / rel).read_bytes() == data
        return outcomes

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        outcomes = sum((f.result() for f in [pool.submit(worker, i) for i in range(4)]), [])
    outcomes.sort(key=lambda r: r["id"])
    (destination / "outcomes.json").write_text(json.dumps(outcomes, indent=2))
    summary = {"baseline_seconds": seconds, "elapsed_seconds": time.monotonic() - started,
               "count": len(outcomes), "counts": {s: sum(r["status"] == s for r in outcomes) for s in sorted({r["status"] for r in outcomes})},
               "new_kills_of_previous_survivors": [r["id"] for r in outcomes if r["previous_status"] == "survived" and r["status"] == "killed"],
               "old_kills_surviving_reduced_suite": [r["id"] for r in outcomes if r["previous_status"] == "killed" and r["status"] == "survived"],
               "bias": "post-disclosure repeat, reduced core suite plus disclosed regressions, not fresh holdout",
               "workers_restored": True}
    (destination / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
