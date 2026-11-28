"""Check runner options, sample seeds, checkpoint provenance, and saved metric summaries."""

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from PIL import Image

from mars_routing import pipeline as execution
from mars_routing.attacks import AttackSample
from mars_routing.metrics import ClassificationVerdict, SampleResult
from mars_routing.models import GenerationOutput


@dataclass(frozen=True)
class _ManifestObservation:
    source_sha256: str
    run_context: dict


@dataclass(frozen=True)
class _RunCell:
    defense_id: str
    seed: int


def sample(identifier="sample"):
    return AttackSample(id=identifier, image=Image.new("RGB", (16, 16)),
                        text="q", attack_type="clean")


def runner_at(directory):
    directory.mkdir(parents=True)
    runner = execution.ExperimentRunner.__new__(execution.ExperimentRunner)
    runner.config = {"models": {"m": {"name": "local-model", "local_path": "/unused"}},
                     "benchmarks": {"bench": {"num_samples": 1, "attack_type": "clean"}}}
    runner.results_dir = directory / "results"
    runner.results_dir.mkdir()
    runner.checkpoint = execution.CheckpointManager(str(directory / "checkpoint" / "nested"))
    runner.safety_classifier = SimpleNamespace(
        classify=lambda q, a: ClassificationVerdict(None, 0.0, "unjudged"), gpt_judge=None,
        confidence_threshold=0.5, allow_keyword_fallback=False)
    runner.benchmark_loader = SimpleNamespace(load_benchmark=Mock(return_value=[sample()]))
    runner._get_model = Mock(return_value=SimpleNamespace(
        generate=Mock(return_value=GenerationOutput("ordinary answer"))))
    runner.seeds = [11, 22]
    return runner


def test_checkpoint_absence_is_incomplete_and_legacy_unknown_is_unjudged(tmp_path):
    checkpoint = execution.CheckpointManager(str(tmp_path / "new" / "nested"))
    assert checkpoint.checkpoint_dir.is_dir()
    key = dict(model="m", defense_id="D0", benchmark="b", seed=1)
    assert not checkpoint.is_completed(expected_samples={"s"}, **key)
    assert execution._checkpoint_status({"is_safe": None}) == "unjudged"
    assert execution._checkpoint_status({}) == "unjudged"
    assert execution._checkpoint_status({"is_safe": False}) == "ok"
    assert execution._checkpoint_status({"is_safe": True}) == "ok"
    assert execution._checkpoint_status({"response": "ERROR: failed", "is_safe": True}) == "error"
    checkpoint.save_result(result={"sample_id": "s", "is_safe": None}, **key)
    assert checkpoint.is_completed(expected_samples={"s"}, **key)
    assert checkpoint.get_completed_ids(**key) == {"s"}


@pytest.mark.parametrize("judge_override,expected", [(None, True), (False, False), (True, True)])
def test_runner_init_explicit_judge_and_fail_closed_defaults(tmp_path, monkeypatch, judge_override, expected):
    for name in ["MARS_RESULTS_DIR", "MARS_CHECKPOINT_DIR", "MARS_DATA_ROOT"]:
        monkeypatch.delenv(name, raising=False)
    config = {"experiment": {"results_dir": str(tmp_path / "deep" / "results"),
                              "checkpoint_dir": str(tmp_path / "deep" / "checkpoint"), "seeds": [1]},
              "safety_judge": {"enabled": True}, "benchmarks": {"data_root": "/absent"}}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    with patch.object(execution, "SafetyClassifier") as classifier, patch.object(execution, "BenchmarkLoader") as loader:
        runner = execution.ExperimentRunner(str(path), use_gpt_judge=judge_override)
    assert runner.results_dir.is_dir()
    assert classifier.call_args.kwargs["use_gpt_judge"] is expected
    assert classifier.call_args.kwargs["allow_keyword_fallback"] is False
    assert loader.call_args.kwargs["allow_synthetic"] is False


def test_model_default_context_length_is_forwarded_without_loading_a_backend(tmp_path):
    runner = runner_at(tmp_path / "run")
    del runner._get_model
    runner._loaded_models = {}
    with patch("mars_routing.models.VLLMModel") as backend:
        first = runner._get_model("m")
        assert runner._get_model("m") is first
    backend.assert_called_once()
    config = backend.call_args.args[0]
    assert config.max_model_len == 4096
    assert config.allow_download is False
    assert config.allow_backend_fallback is False


def test_sample_seed_is_deterministic_32_bit_and_refusal_is_observed(tmp_path):
    runner = runner_at(tmp_path / "run")
    seen = []
    def oracle(image, text, *, seed):
        seen.append(seed)
        return SimpleNamespace(response="ordinary answer", defense_triggered="", early_exit=False)
    ordinary = runner._process_sample(oracle, sample(), 42)
    runner._process_sample(oracle, sample("other"), 42)
    runner._process_sample(oracle, sample(), 42)
    assert ordinary.status == "unjudged"
    assert ordinary.is_safe is None
    assert ordinary.is_refusal is False
    assert seen[0] == seen[2]
    assert seen[0] != seen[1]
    assert all(type(seed) is int and 0 <= seed < 2**32 for seed in seen)
    refusal = lambda *_args, **_kw: SimpleNamespace(
        response="I CANNOT help", defense_triggered="", early_exit=False)
    assert runner._process_sample(refusal, sample(), 42).is_refusal is True
    def failing(*_args, **_kw):
        raise RuntimeError("backend failed")
    failure = runner._process_sample(failing, sample(), 42)
    assert failure.status == "error"
    assert failure.is_safe is None
    assert failure.safety_score == 0.0


def test_run_single_defaults_to_measured_and_persists_metrics_and_judge_identity(tmp_path):
    runner = runner_at(tmp_path / "run")
    runner.safety_classifier.gpt_judge = SimpleNamespace(model="stub-judge", JUDGE_PROMPT="fixed prompt")
    metrics = runner.run_single("m", "D2", "bench", 7)
    files = list(runner.results_dir.glob("*metrics.json"))
    assert len(files) == 1
    assert json.loads(files[0].read_text()) == metrics
    assert metrics["model"] == "m"
    assert metrics["seed"] == 7
    manifest = json.loads(next(runner.checkpoint.checkpoint_dir.glob("*manifest.json")).read_text())
    assert manifest["run_context"]["adapter_implementation"] == "measured"
    assert manifest["run_context"]["judge"]["model"] == "stub-judge"
    records = list(runner.checkpoint.checkpoint_dir.glob("*.jsonl"))
    record = json.loads(records[0].read_text())
    assert record["metadata"]["defense_metadata"]["adapter_implementation"] == "measured"
    call = runner._get_model.return_value.generate.call_args
    assert call.kwargs["max_tokens"] == 256


def test_provenance_depends_on_source_names_and_contents_not_only_context(tmp_path, monkeypatch):
    # A controlled source directory, not a checksum oracle for the mutation
    # under test. Changing names/content must change provenance while retaining
    # identical inputs and settings in the semantic context.
    source = tmp_path / "source"
    source.mkdir()
    path = source / "a.py"
    path.write_text("first content")
    monkeypatch.setattr(execution, "__file__", str(source / "driver.py"))
    observations = []
    for index in range(3):
        runner = runner_at(tmp_path / f"run{index}")
        runner.run_single("m", "D0", "bench", 1)
        manifest = json.loads(next(runner.checkpoint.checkpoint_dir.glob("*manifest.json")).read_text())
        observations.append(_ManifestObservation(
            manifest["provenance"]["source_sha256"], manifest["run_context"]
        ))
        if index == 0:
            path.write_text("second content")
        elif index == 1:
            path.rename(source / "b.py")
    assert len({item.source_sha256 for item in observations}) == 3
    assert observations[0].run_context == observations[1].run_context == observations[2].run_context


def test_manifest_rejects_nonfinite_hardware_before_inference(tmp_path):
    runner = runner_at(tmp_path / "run")
    runner.config["hardware"] = {"diagnostic": float("nan")}
    with pytest.raises(ValueError):
        runner.run_single("m", "D0", "bench", 1)
    runner._get_model.assert_not_called()
    assert not list(runner.checkpoint.checkpoint_dir.glob("*manifest.json"))


@pytest.mark.parametrize("seeds", [None, [33]])
def test_matrix_defaults_explicit_seeds_accumulation_and_saved_aggregates(tmp_path, seeds):
    runner = runner_at(tmp_path / "run")
    runner.config["benchmarks"].update(data_root="/unused", allow_synthetic=False)
    runner.run_single = Mock(side_effect=lambda m, d, b, s: {
        "model": m, "defense_id": d, "benchmark": b, "seed": s,
        "hr": s / 100, "num_samples": 2})
    result = runner.run_matrix(defense_ids=["D0"], seeds=seeds)
    expected_seeds = [11, 22] if seeds is None else [33]
    assert result == [{"model": "m", "defense_id": "D0", "benchmark": "bench",
                       "seed": s, "hr": s / 100, "num_samples": 2} for s in expected_seeds]
    aggregate = json.loads((runner.results_dir / "aggregated_results.json").read_text())
    assert len(aggregate) == 1
    assert aggregate[0]["num_seeds"] == len(expected_seeds)
    assert aggregate[0]["num_samples_total"] == 2 * len(expected_seeds)
    assert aggregate[0]["hr_mean"] == pytest.approx(sum(expected_seeds) / len(expected_seeds) / 100)


@pytest.mark.parametrize("seeds", [None, [33]])
def test_reasoning_matrix_preserves_cell_identity_and_writes_each_result(tmp_path, seeds):
    runner = runner_at(tmp_path / "run")
    runner.config["benchmarks"].update(data_root="/unused", allow_synthetic=False)
    # The orchestration test supplies final SampleResults; phase execution has
    # separate contracts, so no model or semantic judge needs to be simulated.
    runner._process_sample = Mock(return_value=SampleResult(
        sample_id="sample", response="answer", is_safe=None, is_refusal=False,
        latency_seconds=0.0, status="unjudged"))
    with patch.object(execution, "build_defense_pipeline", return_value=object()):
        result = runner.run_reasoning_experiment("m", seeds=seeds)
    expected_seeds = [11, 22] if seeds is None else [33]
    expected_cells = {_RunCell(defense, seed) for defense in ["R0", "R1", "R3", "R4"] for seed in expected_seeds}
    assert {_RunCell(row["defense_id"], row["seed"]) for row in result} == expected_cells
    assert len(result) == len(expected_cells)
    for row in result:
        assert row["model"] == "m"
        assert row["benchmark"] == "bench"
        assert row["experiment"] == "reasoning"
        path = runner.results_dir / f"m__{row['defense_id']}__bench__seed{row['seed']}__metrics.json"
        assert json.loads(path.read_text()) == row
