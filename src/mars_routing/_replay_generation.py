"""Generation backend for the saved-series replay command."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from mars_routing import defenses, models, series_policy
from mars_routing.errors import PipelinePhaseError
from mars_routing.helpers.hashing import sha256_hex
from mars_routing.helpers.json_io import render_json, write_jsonl_row
from mars_routing.helpers.paths import ensure_directory


@dataclass(frozen=True)
class _PreparedSample:
    saved: dict[str, Any]
    image: Image.Image
    image_file_sha256: str
    route: str


def generate(args, records, select_cohort):
    saved = [row for path in args.records for row in records(path)]
    cohort = select_cohort(saved, records(args.inputs), args.model, args.mode, args.count)
    # All input and route gates run before loading any model.
    policy = (
        series_policy.load_series_policy_record(series_policy.DEFAULT_SERIES_POLICY)
        if args.mode == "mars" else None
    )
    prepared: list[_PreparedSample] = []
    for entry in cohort:
        if hasattr(entry, "saved"):
            old = entry.saved
            relocated = entry.relocated
        else:
            old, relocated = entry
        path = Path(relocated["image_path"])
        digest = sha256_hex(path.read_bytes())
        if digest != relocated.get("image_file_sha256"):
            raise ValueError(f"input file hash mismatch: {old['sample_id']}")
        with Image.open(path) as source:
            image = source.convert("RGB")
        route = old["effective_defense"]
        if policy is not None:
            decision = series_policy.route_series(image, "medium", policy)
            if hasattr(decision, "route"):
                current = decision.route
            else:
                current, _ = decision
            if current != route:
                raise ValueError(f"saved/current route mismatch: {old['sample_id']}: {route}/{current}")
        if not isinstance(old.get("response"), str) or not old["response"].strip():
            raise ValueError("saved response is missing/empty")
        prepared.append(_PreparedSample(old, image, digest, route))
    output = Path(args.output)
    ensure_directory(output.parent)
    # Refuse overwriting prior evidence before model loading.
    with output.open("x", encoding="utf-8") as stream:
        model = models.load_model(args.model, config_override={
            "local_path": args.model_path, "prompt_policy": "series_2026_09_05",
            "allow_download": False, "allow_backend_fallback": False,
        })
        for sample in prepared:
            old = sample.saved
            try:
                pipeline = defenses.build_defense_pipeline(
                    sample.route, model, implementation="measured",
                )
                result = pipeline(sample.image, old["question"])
            except PipelinePhaseError as exc:
                result = exc.result
            row = {"sample_id": old["sample_id"], "model": args.model,
                   "mode": args.mode, "split": old["split"], "route": sample.route,
                   "question": old["question"], "saved_response": old["response"],
                   "response": result.response, "status": result.status, "error": result.error,
                   "image_file_sha256": sample.image_file_sha256,
                   "input_identity_basis": "owner_supplied_archival_input_map",
                   "exact_response_match": result.response == old["response"],
                   "metadata": result.metadata}
            write_jsonl_row(stream, row, ensure_ascii=False)
            stream.flush()
    print(render_json({"model": args.model, "mode": args.mode, "count": len(prepared),
                       "output": str(output), "semantic_labels": "pending_same_judge_contract"}))
