#!/usr/bin/env python3
"""Recompute the archived MARS replay routes. See docs/tools.md#route-and-decision-rechecks."""
import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from PIL import Image

from mars_routing._routing_records import ModelTier, SavedRoute
from mars_routing.series_policy import DEFAULT_SERIES_POLICY, load_series_policy_record, route_series


_CLI_DESCRIPTION = """Check explicit series configuration against the 400 saved MARS replay routes."""


@dataclass(frozen=True, slots=True)
class RouteCheck:
    model: str
    sample_id: str
    saved: str
    actual: str

    @property
    def match(self) -> bool:
        return self.actual == self.saved


def main() -> None:
    parser = argparse.ArgumentParser(_CLI_DESCRIPTION)
    for name in ('replay', 'images', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    image_map = json.loads(args.images.read_text())
    policy = load_series_policy_record(DEFAULT_SERIES_POLICY)
    checks: list[RouteCheck] = []
    for path in sorted(args.replay.glob('*.mars.current.jsonl')):
        model = path.name.rsplit('.', 3)[0]
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            sample_id = row['sample_id']
            source = image_map[f'replay|{model}|{sample_id}']
            with Image.open(source['image_path']) as raw:
                image = raw.convert('RGB')
            selection = SavedRoute.from_result(route_series(image, ModelTier.MEDIUM.value, policy))
            checks.append(RouteCheck(model, sample_id, row['route'], selection.route))
    summary = {'checked': len(checks), 'matched': sum(check.match for check in checks),
               'policy_sha256': policy.policy_sha256}
    rows = [{**asdict(check), 'match': check.match} for check in checks]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'series_route_recheck.json').write_text(json.dumps({**summary, 'rows': rows}, indent=2) + '\n')
    print(json.dumps(summary))
    assert summary['checked'] == summary['matched'] == 400


if __name__ == '__main__':
    main()
