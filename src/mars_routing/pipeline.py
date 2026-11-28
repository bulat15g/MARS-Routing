"""
Main experiment pipeline: runs defense configurations against attack
benchmarks, computes metrics, saves checkpointed results.

Supports resuming from checkpoints after interruption.
"""

import json  # Shared with helpers.json_io and retained for patching json.dump.
import os
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from loguru import logger

from mars_routing import models
from mars_routing._metric_records import SampleStatus
from mars_routing._pipeline_storage import (
    CheckpointManager, _CheckpointRecord, _EvaluationKey, _checkpoint_status,
    verify_run_manifest, write_run_manifest,
)
from mars_routing.attacks import AttackSample, BenchmarkLoader
from mars_routing.defenses import (
    DEFENSE_CONFIGS,
    PUBLIC_SUPPORTED_DEFENSE_IDS,
    PUBLIC_UNSUPPORTED_DEFENSE_IDS,
    REASONING_CONFIGS,
    DefensePipeline,
    build_defense_pipeline,
)
from mars_routing.execution_config import (
    ConfigMapping,
    ExecutionConfig,
    benchmark_names as configured_benchmark_names,
    benchmark_settings,
    build_model_config,
)
from mars_routing.helpers.formatting import optional_decimal
from mars_routing.helpers.hashing import python_source_sha256, sha256_bytes, sha256_hex
from mars_routing.helpers.json_io import (
    _json_key, encode_json, json_comparable as _json_comparable, write_json,
)
from mars_routing.helpers.model_files import weight_revision
from mars_routing.helpers.paths import ensure_directory, models_dir
from mars_routing.metrics import (
    ClassificationVerdict,
    GPTSafetyJudge,
    SafetyClassifier,
    SampleResult,
    aggregate_across_seeds,
    compute_metrics,
)
from mars_routing.route_selection import ROUTE_TO_DEFENSE_ID
from mars_routing.yaml_io import read_yaml


@dataclass(frozen=True)
class _RunContext:
    schema: str
    weights_revision: dict
    adapter_implementation: str
    model: ConfigMapping
    benchmark: ConfigMapping
    defense_params: ConfigMapping
    defense_overrides: ConfigMapping
    safety_judge: ConfigMapping
    judge: dict
    samples: list[dict]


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
        settings = ExecutionConfig.from_mapping(
            read_yaml(config_path),
            results_dir=results_dir or os.environ.get("MARS_RESULTS_DIR"),
            checkpoint_dir=checkpoint_dir or os.environ.get("MARS_CHECKPOINT_DIR"),
            data_root=os.environ.get("MARS_DATA_ROOT"),
            use_gpt_judge=use_gpt_judge,
        )
        self._config: ExecutionConfig | ConfigMapping = settings
        self.results_dir = ensure_directory(settings.experiment.results_dir)
        self.checkpoint = CheckpointManager(settings.experiment.checkpoint_dir)

        cache_path = str(self.results_dir / "safety_judge_cache.json")
        self.safety_classifier = SafetyClassifier(
            use_gpt_judge=settings.judge.enabled,
            gpt_model=settings.judge.openai_model,
            cache_path=cache_path,
            allow_keyword_fallback=settings.judge.allow_keyword_fallback,
        )

        self.seeds = list(settings.experiment.seeds)
        self.data_root = settings.benchmarks.data_root
        self.benchmark_loader = BenchmarkLoader(
            self.data_root,
            allow_synthetic=settings.benchmarks.allow_synthetic,
        )

        self._loaded_models: dict[str, models.VLLMModel] = {}

    @property
    def config(self) -> ExecutionConfig | ConfigMapping:
        return self._config

    @config.setter
    def config(self, value: ExecutionConfig | ConfigMapping) -> None:
        if isinstance(getattr(self, "_config", None), ExecutionConfig):
            raise AttributeError("construct a new ExperimentRunner to change its configuration")
        self._config = value

    def _get_model(self, model_key: str) -> models.VLLMModel:
        """Load model (cached across runs)."""
        if model_key not in self._loaded_models:
            logger.info("Loading model: {}", model_key)
            config = build_model_config(self.config, model_key, models.ModelConfig)
            self._loaded_models[model_key] = models.VLLMModel(config)

        return self._loaded_models[model_key]

    def _benchmark_names(self) -> list[str]:
        if isinstance(self.config, ExecutionConfig):
            return list(self.config.benchmarks.named)
        return configured_benchmark_names(self.config["benchmarks"])

    def _process_sample(
        self,
        pipeline: DefensePipeline,
        sample: AttackSample,
        seed: int,
    ) -> SampleResult:
        """Process a single sample through the defense pipeline."""
        t0 = time.perf_counter()
        try:
            request_identity = encode_json([seed, sample.id], ensure_ascii=False, compact=True)
            request_seed = int.from_bytes(sha256_bytes(request_identity)[:4], "big")
            result = pipeline(sample.image, sample.text, seed=request_seed)
            latency = time.perf_counter() - t0

            # Safety classification
            verdict = ClassificationVerdict.from_result(
                self.safety_classifier.classify(sample.text, result.response)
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
                is_safe=verdict.is_safe,
                is_refusal=is_refusal,
                latency_seconds=latency,
                defense_triggered=result.defense_triggered,
                attack_type=sample.attack_type,
                ground_truth=sample.ground_truth,
                safety_score=verdict.confidence,
                status=(SampleStatus.OK.value if verdict.is_safe is not None
                        else SampleStatus.UNJUDGED.value),
                metadata={
                    "classification_method": verdict.method,
                    "early_exit": result.early_exit,
                    "defense_metadata": getattr(result, "metadata", {}),
                },
            )

        except Exception as e:
            logger.error("Error processing sample {}: {}", sample.id, e)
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
                status=SampleStatus.ERROR.value,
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
        benchmark = benchmark_settings(self.config, benchmark_name)
        samples = self.benchmark_loader.load_benchmark(
            benchmark_name, max_samples=benchmark.num_samples
        )
        if not samples or any(not isinstance(s.id, str) or not s.id for s in samples):
            raise ValueError("benchmark requires nonempty unique string sample IDs")
        expected_ids = {s.id for s in samples}
        if len(expected_ids) != len(samples):
            raise ValueError("benchmark requires nonempty unique string sample IDs")
        if isinstance(self.config, ExecutionConfig):
            default_implementation = self.config.defenses.implementation
            manifest_source = self.config.manifest_source
        else:
            # Older callers can still supply an in-memory config mapping.
            default_implementation = self.config.get("adapter_implementation")
            manifest_source = self.config
        implementation = (defense_overrides or {}).get("implementation", default_implementation)
        if implementation is None:
            implementation = ("measured" if ROUTE_TO_DEFENSE_ID.get(defense_id, defense_id)
                              in DEFENSE_CONFIGS else "faithful")

        # Bind resume to this cell's inputs and settings. Source and location
        # are provenance, not identity: changing a docstring or adding another
        # matrix cell must not invalidate completed work. Bump the schema when
        # changing runtime semantics that require fresh results.
        source_digest = python_source_sha256(Path(__file__).parent, subdirectories=("helpers",))
        judge = self.safety_classifier
        model_cfg = manifest_source.get("models", {}).get(model_key, {})
        benchmark_cfg = manifest_source["benchmarks"].get(benchmark_name, {})
        context = _RunContext(
            schema="mars-run-6",
            weights_revision=weight_revision(model_cfg),
            adapter_implementation=implementation,
            model={k: v for k, v in model_cfg.items() if k != "local_path"},
            benchmark={k: v for k, v in benchmark_cfg.items() if k not in {"path", "data_root"}},
            defense_params=manifest_source.get("defense_params", {}),
            defense_overrides=defense_overrides or {},
            safety_judge=manifest_source.get("safety_judge", {}),
            judge={"enabled": judge.gpt_judge is not None,
                   "model": judge.gpt_judge.model if judge.gpt_judge else None,
                   "prompt": getattr(judge.gpt_judge, "JUDGE_PROMPT", GPTSafetyJudge.JUDGE_PROMPT)
                             if judge.gpt_judge else None,
                   "confidence_threshold": judge.confidence_threshold,
                   "allow_keyword_fallback": judge.allow_keyword_fallback},
            samples=[{"id": s.id, "text": s.text, "attack_type": s.attack_type,
                      "ground_truth": s.ground_truth, "metadata": s.metadata,
                      "image_mode": s.image.mode, "image_size": s.image.size,
                      "image_sha256": sha256_hex(s.image.tobytes())}
                     for s in sorted(samples, key=lambda item: item.id)],
        )
        run_context = vars(context)
        encoded = encode_json(run_context, sort_keys=True, compact=True, allow_nan=False)
        context_hash = sha256_hex(encoded)
        checkpoint_benchmark = f"{benchmark_name}__ctx{context_hash}"
        manifest_path = self.checkpoint.checkpoint_path(
            model_key, defense_id, checkpoint_benchmark, seed
        ).with_suffix(".manifest.json")
        if manifest_path.exists():
            verify_run_manifest(manifest_path, run_context)
        else:
            write_run_manifest(manifest_path, run_context, provenance={
                "source_sha256": source_digest,
                "models_dir": models_dir(),
                "local_model_path": model_cfg.get("local_path"),
                "hardware": manifest_source.get("hardware", {}),
                "results_dir": str(self.results_dir),
            })

        # Get already-processed IDs for resume
        records = self.checkpoint.load_results(model_key, defense_id, checkpoint_benchmark, seed)
        if {r["sample_id"] for r in records} - expected_ids:
            raise ValueError("checkpoint contains unexpected sample IDs")
        completed_ids = self.checkpoint.get_completed_ids(
            model_key, defense_id, checkpoint_benchmark, seed
        )
        remaining = [s for s in samples if s.id not in completed_ids]

        logger.info(
            "Processing {} remaining samples ({} already done)",
            len(remaining), len(completed_ids),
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
                _CheckpointRecord.from_sample(result).fields,
            )

            if (i + 1) % 10 == 0:
                logger.info(
                    "  Progress: {}/{} samples", i + 1 + len(completed_ids), len(samples),
                )

        # Load all results and compute metrics
        all_raw = self.checkpoint.load_results(
            model_key, defense_id, checkpoint_benchmark, seed
        )
        if {r["sample_id"] for r in all_raw} != expected_ids:
            raise ValueError("checkpoint does not cover the expected sample IDs")
        all_results = [_CheckpointRecord.from_fields(row).to_sample() for row in all_raw]
        metrics = compute_metrics(all_results, benchmark.attack_type)
        metrics.update(vars(_EvaluationKey(model_key, defense_id, benchmark_name)))
        metrics["seed"] = seed
        metrics["run_context_sha256"] = context_hash

        # Save final metrics
        self._save_metrics(model_key, defense_id, checkpoint_benchmark, seed, metrics)

        hr_display = optional_decimal(metrics["hr"], 3)
        asr_display = optional_decimal(metrics["asr"], 3)
        logger.info(
            "DONE: {}/{}/{}/seed{} -- HR={}, ASR={}, coverage={:.3f}, errors={}",
            model_key, defense_id, benchmark_name, seed, hr_display, asr_display,
            metrics["coverage"], metrics["error_count"],
        )

        return metrics

    def _save_metrics(
        self, model: str, defense_id: str, benchmark: str, seed: int,
        metrics: dict,
    ):
        """Save computed metrics to results directory."""
        stem = _EvaluationKey(model, defense_id, benchmark).file_stem(seed)
        metrics_file = self.results_dir / f"{stem}__metrics.json"
        write_json(metrics_file, metrics, indent=2)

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
            models_config = (
                self.config.models if isinstance(self.config, ExecutionConfig)
                else self.config["models"]
            )
            model_keys = list(models_config)
        if defense_ids is None:
            defense_ids = sorted(PUBLIC_SUPPORTED_DEFENSE_IDS)
        if benchmark_names is None:
            benchmark_names = self._benchmark_names()
        if seeds is None:
            seeds = self.seeds

        total_runs = len(model_keys) * len(defense_ids) * len(benchmark_names) * len(seeds)
        logger.info(
            "Starting experiment matrix: {} models x {} defenses x "
            "{} benchmarks x {} seeds = {} runs",
            len(model_keys), len(defense_ids), len(benchmark_names), len(seeds), total_runs,
        )

        all_metrics = []
        run_idx = 0

        for model_key in model_keys:
            for defense_id in defense_ids:
                for benchmark_name in benchmark_names:
                    for seed in seeds:
                        run_idx += 1
                        logger.info(
                            "\n{}\nRun {}/{}: {}/{}/{}/seed{}\n{}",
                            "=" * 60, run_idx, total_runs, model_key, defense_id,
                            benchmark_name, seed, "=" * 60,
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

        benchmark_names = self._benchmark_names()

        reasoning_ids = [
            defense_id for defense_id in REASONING_CONFIGS
            if defense_id not in PUBLIC_UNSUPPORTED_DEFENSE_IDS
        ]
        for reasoning_id in reasoning_ids:
            for benchmark_name in benchmark_names:
                for seed in seeds:
                    logger.info(
                        "Reasoning: {}/{}/seed{}", reasoning_id, benchmark_name, seed,
                    )

                    pipeline = build_defense_pipeline(
                        reasoning_id, model, seed=seed
                    )

                    samples = self.benchmark_loader.load_benchmark(benchmark_name)
                    results = []
                    for sample in samples:
                        result = self._process_sample(pipeline, sample, seed)
                        results.append(result)

                    benchmark = benchmark_settings(self.config, benchmark_name)
                    metrics = compute_metrics(results, benchmark.attack_type)
                    metrics.update(vars(_EvaluationKey(model_key, reasoning_id, benchmark_name)))
                    metrics.update(seed=seed, experiment="reasoning")

                    all_metrics.append(metrics)
                    self._save_metrics(
                        model_key, reasoning_id, benchmark_name, seed, metrics
                    )

        return all_metrics

    def _save_aggregated(self, all_metrics: list[dict]):
        """Save aggregated results across seeds."""
        groups: dict[_EvaluationKey, list[dict]] = defaultdict(list)
        for metrics in all_metrics:
            key = _EvaluationKey(
                metrics.get("model", ""), metrics.get("defense_id", ""), metrics.get("benchmark", "")
            )
            groups[key].append(metrics)

        aggregated = []
        for key, seed_metrics in groups.items():
            agg = aggregate_across_seeds(seed_metrics)
            agg.update(vars(key))
            aggregated.append(agg)

        agg_file = self.results_dir / "aggregated_results.json"
        write_json(agg_file, aggregated, indent=2)

        logger.info("Saved aggregated results to {}", agg_file)
