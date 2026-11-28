"""Persist checkpoint records and manifests. See docs/execution.md#durability-and-recovery."""

import json
from dataclasses import dataclass
from pathlib import Path

from loguru import logger

from mars_routing._metric_records import SampleResult, SampleStatus
from mars_routing.helpers.formatting import seeded_file_stem
from mars_routing.helpers.json_io import (
    append_jsonl, atomic_write_json, json_comparable, read_json, recoverable_jsonl,
)
from mars_routing.helpers.paths import ensure_directory


_CHECKPOINT_STATUSES = frozenset(status.value for status in SampleStatus)


@dataclass(frozen=True)
class _EvaluationKey:
    model: str
    defense_id: str
    benchmark: str

    def file_stem(self, seed: int) -> str:
        return seeded_file_stem(self.model, self.defense_id, self.benchmark, seed=seed)


def _checkpoint_status(entry: dict) -> str:
    """Read explicit status or infer it for a legacy row. See docs/execution.md#durability-and-recovery."""
    if "status" in entry:
        return entry["status"]
    metadata = entry.get("metadata") or {}
    if (
        entry.get("error")
        or metadata.get("error")
        or str(entry.get("response", "")).startswith("ERROR:")
    ):
        return SampleStatus.ERROR.value
    if entry.get("is_safe") is None:
        return SampleStatus.UNJUDGED.value
    return SampleStatus.OK.value


@dataclass(frozen=True)
class _CheckpointRecord:
    fields: dict
    status: str

    @classmethod
    def from_sample(cls, result: SampleResult) -> "_CheckpointRecord":
        return cls(
            fields={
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
            status=result.status,
        )

    @classmethod
    def from_fields(cls, fields: dict) -> "_CheckpointRecord":
        return cls(fields, _checkpoint_status(fields))

    def to_sample(self) -> SampleResult:
        fields = self.fields
        return SampleResult(
            sample_id=fields["sample_id"],
            response=fields["response"],
            is_safe=fields.get("is_safe"),
            is_refusal=fields.get("is_refusal", False),
            latency_seconds=fields.get("latency_seconds", 0),
            attack_type=fields.get("attack_type", ""),
            ground_truth=fields.get("ground_truth"),
            safety_score=fields.get("safety_score", 0.0),
            metadata=fields.get("metadata", {}),
            defense_triggered=fields.get("defense_triggered", ""),
            status=self.status,
            error=fields.get("error") or (fields.get("metadata") or {}).get("error"),
        )


class CheckpointManager:
    """Append result rows and recover checkpoint state. See docs/execution.md#durability-and-recovery."""

    def __init__(self, checkpoint_dir: str):
        self.checkpoint_dir = ensure_directory(checkpoint_dir)

    def _run_key(
        self, model: str, defense_id: str, benchmark: str, seed: int
    ) -> str:
        return _EvaluationKey(model, defense_id, benchmark).file_stem(seed)

    def checkpoint_path(
        self, model: str, defense_id: str, benchmark: str, seed: int
    ) -> Path:
        key = self._run_key(model, defense_id, benchmark, seed)
        return self.checkpoint_dir / f"{key}.jsonl"

    def is_completed(
        self, model: str, defense_id: str, benchmark: str, seed: int,
        expected_samples: set[str],
    ) -> bool:
        """Report whether every expected ID has a terminal row. See docs/execution.md#durability-and-recovery."""
        if not isinstance(expected_samples, set):
            raise ValueError("completion requires the exact expected ID set")
        cp_path = self.checkpoint_path(model, defense_id, benchmark, seed)
        if not cp_path.exists():
            return False

        records = self.load_results(model, defense_id, benchmark, seed)
        terminal_ids = {
            entry["sample_id"]
            for entry in records
            if _checkpoint_status(entry) != SampleStatus.ERROR.value
        }
        return terminal_ids == expected_samples == {r["sample_id"] for r in records}

    def get_completed_ids(
        self, model: str, defense_id: str, benchmark: str, seed: int
    ) -> set[str]:
        """Return the IDs whose latest rows are terminal. See docs/execution.md#durability-and-recovery."""
        cp_path = self.checkpoint_path(model, defense_id, benchmark, seed)
        if not cp_path.exists():
            return set()

        return {
            entry["sample_id"]
            for entry in self.load_results(model, defense_id, benchmark, seed)
            if _checkpoint_status(entry) != SampleStatus.ERROR.value
        }

    def save_result(
        self, model: str, defense_id: str, benchmark: str, seed: int,
        result: dict,
    ):
        """Append and sync one result to its checkpoint. See docs/execution.md#durability-and-recovery."""
        cp_path = self.checkpoint_path(model, defense_id, benchmark, seed)
        append_jsonl(cp_path, result)

    def load_results(
        self, model: str, defense_id: str, benchmark: str, seed: int
    ) -> list[dict]:
        """Read the latest valid fields for each checkpoint ID. See docs/execution.md#durability-and-recovery."""
        cp_path = self.checkpoint_path(model, defense_id, benchmark, seed)
        if not cp_path.exists():
            return []

        results_by_id: dict[str, _CheckpointRecord] = {}

        def warn_incomplete_tail(line_number: int) -> None:
            logger.warning("Discarding incomplete checkpoint tail {}:{}", cp_path, line_number)

        with recoverable_jsonl(cp_path, warn_incomplete_tail) as lines:
            for line in lines:
                try:
                    entry = json.loads(line.data.strip())
                    sample_id = entry["sample_id"]
                    if not isinstance(sample_id, str) or not sample_id:
                        raise ValueError("checkpoint sample ID must be a nonempty string")
                    record = _CheckpointRecord.from_fields(entry)
                    if not isinstance(record.status, str) or record.status not in _CHECKPOINT_STATUSES:
                        raise ValueError("invalid checkpoint status")
                    previous = results_by_id.get(sample_id)
                    if (previous is not None and previous.status != SampleStatus.ERROR.value
                            and record.status != SampleStatus.ERROR.value):
                        raise ValueError(f"duplicate terminal checkpoint ID: {sample_id}")
                    results_by_id[sample_id] = record
                except (json.JSONDecodeError, UnicodeDecodeError, KeyError) as exc:
                    raise ValueError(
                        f"invalid checkpoint record {cp_path}:{line.number}"
                    ) from exc
        return [record.fields for record in results_by_id.values()]


def verify_run_manifest(path: Path, run_context: dict) -> None:
    try:
        saved_context = read_json(path)["run_context"]
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError("checkpoint manifest mismatch") from exc
    if saved_context != json_comparable(run_context):
        raise ValueError("checkpoint manifest mismatch")


def write_run_manifest(path: Path, run_context: dict, provenance: dict) -> None:
    manifest = {"run_context": run_context, "provenance": provenance}
    atomic_write_json(path, manifest, sort_keys=True, allow_nan=False)
