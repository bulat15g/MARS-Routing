"""Export classifier fit rows from split and feature files. See docs/tools.md#offline-classifier-tools."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


from mars_routing._routing_records import FeatureParams
from mars_routing.calibration import EXPORT_SCHEMA, FitRow, rows_digest
from mars_routing.configured_routing import FEATURES, PARAMS, PolicyError, valid_feature_params


_CLI_DESCRIPTION = """Export fit rows from explicit split and feature files into the calibration contract."""

LABEL_MAP = {"clean": "clean", "typography": "typography", "patch_proxy_noise": "patch"}


def export_fit(features_path: Path, splits_path: Path, out_dir: Path) -> dict:
    with splits_path.open(encoding="utf-8") as stream:
        splits = json.load(stream)
    fit_manifest = splits.get("splits", {}).get("fit")
    if not isinstance(fit_manifest, list) or not fit_manifest:
        raise PolicyError("split manifest has no fit rows")
    by_id = {}
    for item in fit_manifest:
        sample_id = item.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id or sample_id in by_id:
            raise PolicyError("empty or duplicate fit ID in split manifest")
        if item.get("gt_image_class") not in LABEL_MAP:
            raise PolicyError("unsupported fit class")
        by_id[sample_id] = item

    seen: set[str] = set()
    rows: list[FitRow] = []
    with features_path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                raise PolicyError(f"empty feature line {line_number}")
            item = json.loads(line)
            sample_id = item.get("sample_id")
            if not isinstance(sample_id, str) or not sample_id or sample_id in seen:
                raise PolicyError("empty or duplicate feature ID")
            seen.add(sample_id)
            if item.get("split") != "fit":
                if sample_id in by_id:
                    raise PolicyError("manifest fit ID occurs in another feature split")
                continue
            if sample_id not in by_id:
                raise PolicyError("feature fit ID absent from split manifest")
            source = by_id[sample_id]
            label = LABEL_MAP[source["gt_image_class"]]
            if (item.get("gt_predicted_vocab") != label
                    or item.get("gt_image_class") != source["gt_image_class"]
                    or not valid_feature_params(item.get("feature_params"))):
                raise PolicyError("feature class or parameters disagree with split manifest")
            features = {name: item.get(name) for name in FEATURES}
            if any(isinstance(value, bool) or not isinstance(value, (int, float))
                   or not math.isfinite(value) for value in features.values()):
                raise PolicyError("missing or non-finite normative feature")
            rows.append(FitRow(
                sample_id=sample_id, label=label, features=features, feature_params=FeatureParams(**PARAMS),
                text_sha256=source["text_sha256"], source_image_sha256=source["image_sha256"],
                feature_image_sha256=item["image_sha256"],
            ))
    if {row.sample_id for row in rows} != set(by_id):
        raise PolicyError("fit manifest and features have different IDs")
    rows.sort(key=lambda row: row.sample_id)
    wire_rows = [row.to_wire() for row in rows]
    manifest = {
        "schema_version": EXPORT_SCHEMA,
        "namespace": "mars-fit-calibration-v1",
        "source_namespace": splits.get("namespace"),
        "split": "fit",
        "n_rows": len(rows),
        "fit_rows_sha256": rows_digest(wire_rows),
        "feature_params": dict(PARAMS),
    }
    out_dir.mkdir(parents=True, exist_ok=False)
    with (out_dir / "fit.jsonl").open("w", encoding="utf-8") as stream:
        for row in wire_rows:
            stream.write(json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=_CLI_DESCRIPTION)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = export_fit(args.features, args.splits, args.out_dir)
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
