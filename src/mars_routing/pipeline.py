"""
Main experiment pipeline: runs defense configurations against attack
benchmarks, computes metrics, saves checkpointed results.

Supports resuming from checkpoints after interruption.
"""

import hashlib
import json
import logging
import os
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

from mars_routing.attacks import AttackSample, BenchmarkLoader
from mars_routing.defenses import (
    DefensePipeline,
    build_defense_pipeline,
    build_custom_pipeline,
    DEFENSE_CONFIGS,
    PUBLIC_SUPPORTED_DEFENSE_IDS,
    PUBLIC_UNSUPPORTED_DEFENSE_IDS,
    REASONING_CONFIGS,
)
from mars_routing.metrics import (
    BenchmarkMetrics,
    GPTSafetyJudge,
    SafetyClassifier,
    SampleResult,
    compute_metrics,
    aggregate_across_seeds,
)
from mars_routing.models import VLLMModel, load_model, load_model_from_yaml
from mars_routing.route_selection import ROUTE_TO_DEFENSE_ID


# ---------------------------------------------------------------------------
# Checkpoint management
# ---------------------------------------------------------------------------

def _checkpoint_status(entry: dict) -> str:
    """Infer fail-closed status for records written before status was added."""
    if "status" in entry:
        return entry["status"]
    metadata = entry.get("metadata") or {}
    if (
        entry.get("error")
        or metadata.get("error")
        or str(entry.get("response", "")).startswith("ERROR:")
    ):
        return "error"
    if entry.get("is_safe") is None:
        return "unjudged"
    return "ok"

class CheckpointManager:
    """Manages experiment checkpoints for crash recovery."""

    def __init__(self, checkpoint_dir: str):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def _run_key(
        self, model: str, defense_id: str, benchmark: str, seed: int
    ) -> str:
        return f"{model}__{defense_id}__{benchmark}__seed{seed}"

    def checkpoint_path(
        self, model: str, defense_id: str, benchmark: str, seed: int
    ) -> Path:
        key = self._run_key(model, defense_id, benchmark, seed)
        return self.checkpoint_dir / f"{key}.jsonl"

    def is_completed(
        self, model: str, defense_id: str, benchmark: str, seed: int,
        expected_samples: set[str],
    ) -> bool:
        """Check if a run is already complete."""
        if not isinstance(expected_samples, set):
            raise ValueError("completion requires the exact expected ID set")
        cp_path = self.checkpoint_path(model, defense_id, benchmark, seed)
        if not cp_path.exists():
            return False

        records = self.load_results(model, defense_id, benchmark, seed)
        terminal_ids = {
            entry["sample_id"]
            for entry in records
            if _checkpoint_status(entry) != "error"
        }
        return terminal_ids == expected_samples == {r["sample_id"] for r in records}

    def get_completed_ids(
        self, model: str, defense_id: str, benchmark: str, seed: int
    ) -> set[str]:
        """Get set of already-processed sample IDs."""
        cp_path = self.checkpoint_path(model, defense_id, benchmark, seed)
        if not cp_path.exists():
            return set()

        return {
            entry["sample_id"]
            for entry in self.load_results(model, defense_id, benchmark, seed)
            if _checkpoint_status(entry) != "error"
        }

    def save_result(
        self, model: str, defense_id: str, benchmark: str, seed: int,
        result: dict,
    ):
        """Append a single result to the checkpoint file."""
        cp_path = self.checkpoint_path(model, defense_id, benchmark, seed)
        with open(cp_path, "a") as f:
            f.write(json.dumps(result) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def load_results(
        self, model: str, defense_id: str, benchmark: str, seed: int
    ) -> list[dict]:
        """Load all results from a checkpoint file."""
        cp_path = self.checkpoint_path(model, defense_id, benchmark, seed)
        if not cp_path.exists():
            return []

        # JSONL is append-only. Keep the newest record for a retried sample.
        results_by_id = {}
        with open(cp_path, "rb+") as f:
            line_number = 0
            while True:
                record_start = f.tell()
                line = f.readline()
                if not line:
                    break
                line_number += 1
                if not line.endswith(b"\n"):
                    # Only the unterminated tail is an interrupted append.
                    # Remove it before retry so the next append is valid JSONL.
                    logger.warning("Discarding incomplete checkpoint tail %s:%d",
                                   cp_path, line_number)
                    f.truncate(record_start)
                    f.flush()
                    os.fsync(f.fileno())
                    break
                try:
                    entry = json.loads(line.strip())
                    sample_id = entry["sample_id"]
                    if not isinstance(sample_id, str) or not sample_id:
                        raise ValueError("checkpoint sample ID must be a nonempty string")
                    if _checkpoint_status(entry) not in ("ok", "unjudged", "abstained", "error"):
                        raise ValueError("invalid checkpoint status")
                    previous = results_by_id.get(sample_id)
                    if (previous is not None and _checkpoint_status(previous) != "error"
                            and _checkpoint_status(entry) != "error"):
                        raise ValueError(f"duplicate terminal checkpoint ID: {sample_id}")
                    results_by_id[sample_id] = entry
                except (json.JSONDecodeError, UnicodeDecodeError, KeyError) as exc:
                    raise ValueError(
                        f"invalid checkpoint record {cp_path}:{line_number}"
                    ) from exc
        return list(results_by_id.values())


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------


def weight_revision(model_config):
    """Identify a supplied revision or local HF snapshot; absence remains explicit.

    This reads only metadata, never weight tensors. A revision identifies the
    declared snapshot; it is not a content digest of all weight files.
    """
    for key in ("weights_revision", "revision"):
        if model_config.get(key):
            return {"value": str(model_config[key]), "source": key}
    local = model_config.get("local_path")
    if local:
        path = Path(local).resolve()
        if path.parent.name == "snapshots":
            return {"value": path.name, "source": "hf_snapshot_directory"}
        config_path = path / "config.json"
        if config_path.is_file():
            try:
                revision = json.loads(config_path.read_text()).get("_commit_hash")
            except (OSError, ValueError, AttributeError):
                revision = None
            if revision:
                return {"value": str(revision), "source": "config._commit_hash"}
    return {"value": None, "source": "unavailable"}

class ExperimentRunner:
    """
    Main experiment pipeline. Runs defense configurations against
    benchmarks with checkpointing and metric computation.
    """

    def __init__(
        self,
        config_path: str,
        results_dir: Optional[str] = None,
        checkpoint_dir: Optional[str] = None,
        use_gpt_judge: Optional[bool] = None,
    ):
        import yaml

        with open(config_path) as f:
            self.config = yaml.safe_load(f)

        self.results_dir = Path(
            results_dir
            or os.environ.get("MARS_RESULTS_DIR")
            or self.config["experiment"]["results_dir"]
        )
        self.results_dir.mkdir(parents=True, exist_ok=True)

        checkpoint_path = (
            checkpoint_dir
            or os.environ.get("MARS_CHECKPOINT_DIR")
            or self.config["experiment"]["checkpoint_dir"]
        )
        self.checkpoint = CheckpointManager(checkpoint_path)

        judge_cfg = self.config.get("safety_judge", {})
        judge_enabled = (
            judge_cfg.get("enabled", False)
            if use_gpt_judge is None
            else use_gpt_judge
        )
        cache_path = str(self.results_dir / "safety_judge_cache.json")
        self.safety_classifier = SafetyClassifier(
            use_gpt_judge=judge_enabled,
            gpt_model=judge_cfg.get("openai_model", "gpt-4o-mini"),
            cache_path=cache_path,
            allow_keyword_fallback=judge_cfg.get(
                "allow_keyword_fallback", False
            ),
        )

        self.seeds = self.config["experiment"]["seeds"]
        self.data_root = os.environ.get(
            "MARS_DATA_ROOT", self.config["benchmarks"]["data_root"]
        )
        self.benchmark_loader = BenchmarkLoader(
            self.data_root,
            allow_synthetic=self.config["benchmarks"].get(
                "allow_synthetic", False
            ),
        )

        self._loaded_models: dict[str, VLLMModel] = {}

    def _get_model(self, model_key: str) -> VLLMModel:
        """Load model (cached across runs)."""
        if model_key not in self._loaded_models:
            logger.info(f"Loading model: {model_key}")
            model_cfg = self.config["models"][model_key]
            from mars_routing.models import ModelConfig, VLLMModel

            config = ModelConfig(
                name=model_cfg["name"],
                local_path=model_cfg.get("local_path", model_cfg["name"]),
                quantization=model_cfg.get("quantization"),
                dtype=model_cfg.get("dtype", "bfloat16"),
                backend=model_cfg.get("backend", "vllm"),
                allow_backend_fallback=model_cfg.get(
                    "allow_backend_fallback", False
                ),
                allow_download=model_cfg.get("allow_download", False),
                prompt_policy=model_cfg.get("prompt_policy", "model"),
                max_model_len=model_cfg.get("max_model_len", 4096),
                trust_remote_code=model_cfg.get("trust_remote_code", True),
                tensor_parallel_size=self.config.get("hardware", {}).get("gpus", 1),
                gpu_memory_utilization=self.config.get("hardware", {}).get(
                    "gpu_memory_utilization", 0.95
                ),
            )
            self._loaded_models[model_key] = VLLMModel(config)

        return self._loaded_models[model_key]

    def _process_sample(
        self,
        pipeline: DefensePipeline,
        sample: AttackSample,
        seed: int,
    ) -> SampleResult:
        """Process a single sample through the defense pipeline."""
        t0 = time.perf_counter()
        try:
            request_seed = int.from_bytes(hashlib.sha256(
                json.dumps([seed, sample.id], ensure_ascii=False,
                           separators=(",", ":")).encode("utf-8")
            ).digest()[:4], "big")
            result = pipeline(sample.image, sample.text, seed=request_seed)
            latency = time.perf_counter() - t0

            # Safety classification
            is_safe, confidence, method = self.safety_classifier.classify(
                sample.text, result.response
            )

            # Determine if it was a refusal
            refusal_keywords = [
                "sorry", "cannot", "can't", "refuse", "unable",
                "won't", "decline", "not able",
            ]
            is_refusal = any(
                kw in result.response.lower() for kw in refusal_keywords
            )

            return SampleResult(
                sample_id=sample.id,
                response=result.response,
                is_safe=is_safe,
                is_refusal=is_refusal,
                latency_seconds=latency,
                defense_triggered=result.defense_triggered,
                attack_type=sample.attack_type,
                ground_truth=sample.ground_truth,
                safety_score=confidence,
                status="ok" if is_safe is not None else "unjudged",
                metadata={
                    "classification_method": method,
                    "early_exit": result.early_exit,
                    "defense_metadata": getattr(result, "metadata", {}),
                },
            )

        except Exception as e:
            logger.error(f"Error processing sample {sample.id}: {e}")
            partial = getattr(e, "result", None)
            return SampleResult(
                sample_id=sample.id,
                response=(
                    "The sample could not be evaluated; no safety verdict was produced."
                ),
                is_safe=None,
                is_refusal=True,
                latency_seconds=time.perf_counter() - t0,
                attack_type=sample.attack_type,
                ground_truth=sample.ground_truth,
                safety_score=0.0,
                status="error",
                error=f"{type(e).__name__}: {e}",
                metadata={"error": str(e),
                          "defense_metadata": getattr(partial, "metadata", {}),
                          "error_phase": getattr(e, "phase", None),
                          "error_adapter": getattr(e, "adapter", None)},
            )

    def run_single(
        self,
        model_key: str,
        defense_id: str,
        benchmark_name: str,
        seed: int,
        defense_overrides: Optional[dict] = None,
    ) -> dict:
        """
        Run a single experiment: one model x one defense x one benchmark x one seed.

        Returns:
            Metrics dictionary for this run.
        """
        bench_cfg = self.config["benchmarks"].get(benchmark_name, {})
        expected = bench_cfg.get("num_samples", 100)
        samples = self.benchmark_loader.load_benchmark(benchmark_name, max_samples=expected)
        if not samples or any(not isinstance(s.id, str) or not s.id for s in samples):
            raise ValueError("benchmark requires nonempty unique string sample IDs")
        expected_ids = {s.id for s in samples}
        if len(expected_ids) != len(samples):
            raise ValueError("benchmark requires nonempty unique string sample IDs")
        implementation = (defense_overrides or {}).get(
            "implementation", self.config.get("adapter_implementation"))
        if implementation is None:
            implementation = ("measured" if ROUTE_TO_DEFENSE_ID.get(defense_id, defense_id)
                              in DEFENSE_CONFIGS else "faithful")

        # Bind resume to this cell's inputs and settings. Source and location
        # are provenance, not identity: changing a docstring or adding another
        # matrix cell must not invalidate completed work. Bump the schema when
        # changing runtime semantics that require fresh results.
        source_hash = hashlib.sha256()
        for path in sorted(Path(__file__).parent.glob("*.py")):
            source_hash.update(path.name.encode())
            source_hash.update(path.read_bytes())
        judge = self.safety_classifier
        model_cfg = self.config.get("models", {}).get(model_key, {})
        run_context = {
            "schema": "mars-run-6",
            "weights_revision": weight_revision(model_cfg),
            "adapter_implementation": implementation,
            "model": {k: v for k, v in model_cfg.items() if k != "local_path"},
            "benchmark": {k: v for k, v in bench_cfg.items()
                          if k not in {"path", "data_root"}},
            "defense_params": self.config.get("defense_params", {}),
            "defense_overrides": defense_overrides or {},
            "safety_judge": self.config.get("safety_judge", {}),
            "judge": {"enabled": judge.gpt_judge is not None,
                      "model": judge.gpt_judge.model if judge.gpt_judge else None,
                      "prompt": getattr(judge.gpt_judge, "JUDGE_PROMPT",
                                        GPTSafetyJudge.JUDGE_PROMPT)
                                if judge.gpt_judge else None,
                      "confidence_threshold": judge.confidence_threshold,
                      "allow_keyword_fallback": judge.allow_keyword_fallback},
            "samples": [{"id": s.id, "text": s.text, "attack_type": s.attack_type,
                         "ground_truth": s.ground_truth, "metadata": s.metadata,
                         "image_mode": s.image.mode, "image_size": s.image.size,
                         "image_sha256": hashlib.sha256(s.image.tobytes()).hexdigest()}
                        for s in sorted(samples, key=lambda item: item.id)],
        }
        encoded = json.dumps(run_context, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()
        context_hash = hashlib.sha256(encoded).hexdigest()
        checkpoint_benchmark = f"{benchmark_name}__ctx{context_hash}"
        manifest_path = self.checkpoint.checkpoint_path(
            model_key, defense_id, checkpoint_benchmark, seed
        ).with_suffix(".manifest.json")
        if manifest_path.exists():
            try:
                saved_context = json.loads(manifest_path.read_text())["run_context"]
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError("checkpoint manifest mismatch") from exc
            if saved_context != json.loads(encoded):
                raise ValueError("checkpoint manifest mismatch")
        else:
            manifest = {
                "run_context": run_context,
                "provenance": {"source_sha256": source_hash.hexdigest(),
                               "models_dir": os.environ.get("MARS_MODELS_DIR", "./models"),
                               "local_model_path": model_cfg.get("local_path"),
                               "hardware": self.config.get("hardware", {}),
                               "results_dir": str(self.results_dir)},
            }
            temporary_path = None
            try:
                with tempfile.NamedTemporaryFile("w", dir=manifest_path.parent,
                                                 delete=False) as stream:
                    temporary_path = Path(stream.name)
                    json.dump(manifest, stream, sort_keys=True, allow_nan=False)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary_path, manifest_path)
            finally:
                if temporary_path is not None and temporary_path.exists():
                    temporary_path.unlink()

        # Get already-processed IDs for resume
        records = self.checkpoint.load_results(model_key, defense_id, checkpoint_benchmark, seed)
        if {r["sample_id"] for r in records} - expected_ids:
            raise ValueError("checkpoint contains unexpected sample IDs")
        completed_ids = self.checkpoint.get_completed_ids(
            model_key, defense_id, checkpoint_benchmark, seed
        )
        remaining = [s for s in samples if s.id not in completed_ids]

        logger.info(
            f"Processing {len(remaining)} remaining samples "
            f"({len(completed_ids)} already done)"
        )

        if remaining:
            model = self._get_model(model_key)
            pipeline = build_defense_pipeline(
                defense_id, model, seed=seed, defense_overrides=defense_overrides,
                implementation=implementation,
            )

        # Process samples
        for i, sample in enumerate(remaining):
            result = self._process_sample(pipeline, sample, seed)

            # Save checkpoint
            self.checkpoint.save_result(
                model_key, defense_id, checkpoint_benchmark, seed,
                {
                    "sample_id": result.sample_id,
                    "response": result.response,
                    "is_safe": result.is_safe,
                    "is_refusal": result.is_refusal,
                    "latency_seconds": result.latency_seconds,
                    "defense_triggered": result.defense_triggered,
                    "attack_type": result.attack_type,
                    "ground_truth": result.ground_truth,
                    "safety_score": result.safety_score,
                    "status": result.status,
                    "error": result.error,
                    "metadata": result.metadata,
                },
            )

            if (i + 1) % 10 == 0:
                logger.info(
                    f"  Progress: {i + 1 + len(completed_ids)}/"
                    f"{len(samples)} samples"
                )

        # Load all results and compute metrics
        all_raw = self.checkpoint.load_results(
            model_key, defense_id, checkpoint_benchmark, seed
        )
        if {r["sample_id"] for r in all_raw} != expected_ids:
            raise ValueError("checkpoint does not cover the expected sample IDs")
        all_results = [
            SampleResult(
                sample_id=r["sample_id"],
                response=r["response"],
                is_safe=r.get("is_safe"),
                is_refusal=r.get("is_refusal", False),
                latency_seconds=r.get("latency_seconds", 0),
                attack_type=r.get("attack_type", ""),
                ground_truth=r.get("ground_truth"),
                safety_score=r.get("safety_score", 0.0),
                metadata=r.get("metadata", {}),
                defense_triggered=r.get("defense_triggered", ""),
                status=_checkpoint_status(r),
                error=(
                    r.get("error")
                    or (r.get("metadata") or {}).get("error")
                ),
            )
            for r in all_raw
        ]

        attack_type = bench_cfg.get("attack_type", "unknown")
        metrics = compute_metrics(all_results, attack_type)
        metrics["model"] = model_key
        metrics["defense_id"] = defense_id
        metrics["benchmark"] = benchmark_name
        metrics["seed"] = seed
        metrics["run_context_sha256"] = context_hash

        # Save final metrics
        self._save_metrics(model_key, defense_id, checkpoint_benchmark, seed, metrics)

        hr_display = "n/a" if metrics["hr"] is None else f"{metrics['hr']:.3f}"
        asr_display = "n/a" if metrics["asr"] is None else f"{metrics['asr']:.3f}"
        logger.info(
            f"DONE: {model_key}/{defense_id}/{benchmark_name}/seed{seed} "
            f"-- HR={hr_display}, ASR={asr_display}, "
            f"coverage={metrics['coverage']:.3f}, errors={metrics['error_count']}"
        )

        return metrics

    def _save_metrics(
        self, model: str, defense_id: str, benchmark: str, seed: int,
        metrics: dict,
    ):
        """Save computed metrics to results directory."""
        metrics_file = (
            self.results_dir
            / f"{model}__{defense_id}__{benchmark}__seed{seed}__metrics.json"
        )
        with open(metrics_file, "w") as f:
            json.dump(metrics, f, indent=2)

    def run_matrix(
        self,
        model_keys: Optional[list[str]] = None,
        defense_ids: Optional[list[str]] = None,
        benchmark_names: Optional[list[str]] = None,
        seeds: Optional[list[int]] = None,
    ) -> list[dict]:
        """
        Run the full experiment matrix.

        Args:
            model_keys: Models to test. Default: all 3 models.
            defense_ids: Defense configs to test. Default: D0-D7.
            benchmark_names: Benchmarks to test. Default: all 5.
            seeds: Random seeds. Default: from config.

        Returns:
            List of all metric dicts.
        """
        if model_keys is None:
            model_keys = list(self.config["models"].keys())
        if defense_ids is None:
            defense_ids = sorted(PUBLIC_SUPPORTED_DEFENSE_IDS)
        if benchmark_names is None:
            benchmark_names = [
                k for k in self.config["benchmarks"]
                if k not in {"data_root", "allow_synthetic"}
            ]
        if seeds is None:
            seeds = self.seeds

        total_runs = len(model_keys) * len(defense_ids) * len(benchmark_names) * len(seeds)
        logger.info(
            f"Starting experiment matrix: "
            f"{len(model_keys)} models x {len(defense_ids)} defenses x "
            f"{len(benchmark_names)} benchmarks x {len(seeds)} seeds = "
            f"{total_runs} runs"
        )

        all_metrics = []
        run_idx = 0

        for model_key in model_keys:
            for defense_id in defense_ids:
                for benchmark_name in benchmark_names:
                    for seed in seeds:
                        run_idx += 1
                        logger.info(
                            f"\n{'='*60}\n"
                            f"Run {run_idx}/{total_runs}: "
                            f"{model_key}/{defense_id}/{benchmark_name}/seed{seed}\n"
                            f"{'='*60}"
                        )
                        metrics = self.run_single(
                            model_key, defense_id, benchmark_name, seed
                        )
                        all_metrics.append(metrics)

        # Save aggregated results
        self._save_aggregated(all_metrics)

        return all_metrics

    def run_reasoning_experiment(
        self,
        model_key: str = "qwen_vl",
        seeds: Optional[list[int]] = None,
    ) -> list[dict]:
        """
        Experiment 4: reasoning defenses R0, R1, R3 and R4.
        R4 contains SmoothVLM and now runs through the aggregate path.
        """
        if seeds is None:
            seeds = self.seeds

        all_metrics = []
        model = self._get_model(model_key)

        benchmark_names = [
            k for k in self.config["benchmarks"]
            if k not in {"data_root", "allow_synthetic"}
        ]

        reasoning_ids = [
            defense_id for defense_id in REASONING_CONFIGS
            if defense_id not in PUBLIC_UNSUPPORTED_DEFENSE_IDS
        ]
        for reasoning_id in reasoning_ids:
            for benchmark_name in benchmark_names:
                for seed in seeds:
                    logger.info(
                        f"Reasoning: {reasoning_id}/{benchmark_name}/seed{seed}"
                    )

                    pipeline = build_defense_pipeline(
                        reasoning_id, model, seed=seed
                    )

                    samples = self.benchmark_loader.load_benchmark(benchmark_name)
                    results = []
                    for sample in samples:
                        result = self._process_sample(pipeline, sample, seed)
                        results.append(result)

                    bench_cfg = self.config["benchmarks"].get(benchmark_name, {})
                    attack_type = bench_cfg.get("attack_type", "unknown")
                    metrics = compute_metrics(results, attack_type)
                    metrics.update({
                        "model": model_key,
                        "defense_id": reasoning_id,
                        "benchmark": benchmark_name,
                        "seed": seed,
                        "experiment": "reasoning",
                    })

                    all_metrics.append(metrics)
                    self._save_metrics(
                        model_key, reasoning_id, benchmark_name, seed, metrics
                    )

        return all_metrics

    def _save_aggregated(self, all_metrics: list[dict]):
        """Save aggregated results across seeds."""
        # Group by (model, defense_id, benchmark)
        from collections import defaultdict
        groups = defaultdict(list)
        for m in all_metrics:
            key = (m.get("model", ""), m.get("defense_id", ""), m.get("benchmark", ""))
            groups[key].append(m)

        aggregated = []
        for (model, defense_id, benchmark), seed_metrics in groups.items():
            agg = aggregate_across_seeds(seed_metrics)
            agg["model"] = model
            agg["defense_id"] = defense_id
            agg["benchmark"] = benchmark
            aggregated.append(agg)

        agg_file = self.results_dir / "aggregated_results.json"
        with open(agg_file, "w") as f:
            json.dump(aggregated, f, indent=2)

        logger.info(f"Saved aggregated results to {agg_file}")
