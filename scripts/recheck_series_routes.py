#!/usr/bin/env python3
"""Check explicit series configuration against the 400 saved MARS replay routes."""
import argparse,json
from pathlib import Path
from PIL import Image
from software.mars.src.series_policy import load_series_policy, DEFAULT_SERIES_POLICY, route_series


def main():
    p=argparse.ArgumentParser(__doc__)
    for name in ('replay','images','out'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args(); image_map=json.loads(a.images.read_text());policy=load_series_policy(DEFAULT_SERIES_POLICY)
    result=[]
    for path in sorted(a.replay.glob('*.mars.current.jsonl')):
        model=path.name.rsplit('.',3)[0]
        for line in path.read_text().splitlines():
            if not line.strip():continue
            row=json.loads(line);source=image_map['replay|'+model+'|'+row['sample_id']]
            with Image.open(source['image_path']) as raw:image=raw.convert('RGB')
            actual,trace=route_series(image,'medium',policy)
            result.append(dict(model=model,sample_id=row['sample_id'],saved=row['route'],actual=actual,match=actual==row['route']))
    a.out.mkdir(parents=True,exist_ok=True)
    summary=dict(checked=len(result),matched=sum(r['match'] for r in result),policy_sha256=policy['policy_sha256'],rows=result)
    (a.out/'series_route_recheck.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='rows'}))
    assert summary['checked']==summary['matched']==400


if __name__=='__main__':main()
