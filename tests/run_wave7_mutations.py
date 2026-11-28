"""Repeat the exact 425 disclosed wave-6 core mutants, CPU only.

Run from repository root; --workdir must be a NEW directory. Uses only the
checked-in byte replacements, not a new mutation generator or resampling.
With --before, unchanged replacements are relocated through identical lines;
changed conditions require a unique exact token in the same AST function.
Every mapping method is recorded. The finite exhaustive tests run once on baseline; the fast full-depth witness
tests run per mutant together with the listed pre-existing core contracts.
This repeat is explicitly post-disclosure, NOT a new holdout estimate.
"""
import argparse
import ast
import concurrent.futures
import csv
import difflib
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

TESTS = ["test_wave2_contract.py", "test_measured_routing.py", "test_routing_factory.py",
         "test_wave3_routing.py", "test_wave3_execution.py", "test_wave6_routing_contract.py",
         "test_wave6_execution_contract.py", "test_configured_routing.py", "test_policy_tables.py",
         "test_wave3_row_policy.py", "test_wave5_contract.py", "test_wave7_semantics.py",
         "test_wave8_contract.py", "test_wave8_regressions.py"]
SELECT = "not pipeline_exhaustive and not all_binary_costs and not integrated_select and not default_faithful"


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


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--workdir", type=Path, required=True, help="new directory outside this repository")
    parser.add_argument("--survivors-of", type=Path, help="run remaining survivors from an already completed 425-variant stage")
    parser.add_argument("--before", type=Path, help="immutable old source root for exact byte-block remapping after API changes")
    parser.add_argument("--timeout", type=float, default=90.)
    parser.add_argument("--suite", choices=("core", "all"), default="core",
                        help="all adds the entire old suite; mutations still affect only the same core")
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[1]
    package = Path("software") / "mars"
    destination = args.workdir.resolve()
    if destination.is_relative_to(source):
        parser.error("--workdir must be outside the repository")
    destination.mkdir(exist_ok=False, parents=True)
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
                      PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTHONHASHSEED="0",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    for key in ("MARS_ARCHIVE_LOADER", "MARS_SERIES_EXECUTOR", "MARS_AGGREGATION_SOURCE",
                "MARS_BEFORE_SRC", "MARS_COMPAT_INPUTS", "MARS_REQUIRE_SERIES_CONFORMANCE"):
        os.environ.pop(key, None)
    affinity = sorted(os.sched_getaffinity(0))[:4]
    os.sched_setaffinity(0, affinity)
    contents = {file.relative_to(source): file.read_bytes()
                for directory in ("src", "configs", "scripts", "examples", "tests")
                for file in (source / directory).rglob("*")
                if file.is_file() and not {"__pycache__", "release", ".pytest_cache"}
                .intersection(file.relative_to(source).parts)}
    rows = list(csv.DictReader((source / "tests/fixtures/wave6_mutants425.csv").open()))
    assert len(rows) == len({r["id"] for r in rows}) == 425
    block_cache = {}
    for row in rows:
        archived_path = Path(row["file"])
        rel = archived_path.relative_to(package)
        row["file"] = rel.as_posix()
        if args.before is not None:
            before_path = args.before / archived_path
            if not before_path.is_file():
                before_path = args.before / rel
            before = before_path.read_bytes()
            assert sha(before) == row["source_sha256"], (row["id"], "old source changed")
            start, end = int(row["start"]), int(row["end"])
            assert before[start:end].decode() == row["original"]
            if rel not in block_cache:
                block_cache[rel] = byte_blocks(before, contents[rel])
            blocks = block_cache[rel]
            mapped = [right + start - left for left, right, size in blocks if left <= start and end <= left + size]
            row["mapping_method"] = "identical_byte_block"
            if len(mapped) != 1:
                # API validation can move the exact condition into a new if.
                # Require a single exact occurrence inside the same AST scope.
                text = contents[rel].decode()
                lines = contents[rel].splitlines(keepends=True)
                scopes = [n for n in ast.walk(ast.parse(text)) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                          and n.name == row["scope"].split(".")[-1]]
                mapped = []
                for node in scopes:
                    begin = sum(map(len, lines[:node.lineno-1]))
                    finish = sum(map(len, lines[:node.end_lineno]))
                    segment = contents[rel][begin:finish]
                    token = row["original"].encode()
                    position = segment.find(token)
                    if position >= 0 and segment.find(token, position+1) < 0:
                        mapped.append(begin+position)
                row["mapping_method"] = "exact_condition_same_ast_scope_after_api_change"
            if len(mapped) != 1:
                raise SystemExit(f"cannot map exact original mutation {row['id']}; no repeat was started")
            row["start"], row["end"] = str(mapped[0]), str(mapped[0] + end - start)
        else:
            assert sha(contents[rel]) == row["source_sha256"], (row["id"], "source changed")
        assert contents[rel][int(row["start"]):int(row["end"])].decode() == row["original"]
    universe = len(rows)
    if args.survivors_of is not None:
        prior = json.loads(args.survivors_of.read_text())
        assert len(prior) == len({r["id"] for r in prior}) == universe
        assert {r["id"] for r in prior} == {r["id"] for r in rows}
        remaining = {r["id"] for r in prior if r["status"] == "survived"}
        rows = [r for r in rows if r["id"] in remaining]
    (destination / "mapped_mutations.json").write_text(json.dumps(rows, indent=2))
    frozen = {str(p): sha(b) for p, b in sorted(contents.items())}
    (destination / "frozen_files.json").write_text(json.dumps(frozen, indent=2))
    selected_tests = TESTS if args.suite == "core" else sorted(p.name for p in (source / "tests").glob("test_*.py"))
    command = [sys.executable, "-m", "pytest", "-x", "-q", "-ra", "-p", "no:cacheprovider",
               "-k", SELECT] + [str(package / "tests" / name) for name in selected_tests]
    (destination / "plan.json").write_text(json.dumps({
        "mutants": len(rows), "universe": universe, "survivors_of": str(args.survivors_of), "workers": 4, "affinity": affinity, "command": command,
        "selection": "exact disclosed complement from wave6, all IDs retained",
        "bias": "post-disclosure repeat; not a fresh holdout estimate",
        "tests": selected_tests, "suite": args.suite, "exclude_expression": SELECT,
        "fixture_sha256": sha((source / "tests/fixtures/wave6_mutants425.csv").read_bytes())}, indent=2))

    def invoke(home, log):
        started = time.monotonic()
        with log.open("w") as stream:
            process = subprocess.Popen(command, cwd=home, stdout=stream, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            try:
                rc = process.wait(timeout=args.timeout)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                rc = -999
        return rc, time.monotonic() - started

    def populate(home):
        for rel, data in contents.items():
            target = home / package / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)

    baseline = destination / "baseline"
    populate(baseline)
    rc, seconds = invoke(baseline, destination / "baseline.log")
    if rc:
        raise SystemExit(f"baseline failed: {rc}; mutants not started")
    print(f"baseline {seconds:.3f}s", flush=True)
    started = time.monotonic()

    def worker(index):
        home = destination / f"worker_{index}"
        populate(home)
        outcomes = []
        for row in rows[index::4]:
            file = home / package / row["file"]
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
                print(f'{row["id"]} {status} {elapsed:.2f}s', flush=True)
            finally:
                file.write_bytes(original)
        for rel, data in contents.items():
            assert (home / package / rel).read_bytes() == data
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
