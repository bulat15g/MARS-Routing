#!/usr/bin/env python3
"""Stage input images for the recorded-trace audit. See docs/tools.md#trace-image-staging-and-audit."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


_CLI_DESCRIPTION = """Relocate only the input images needed for a recorded-trace CPU audit.

Reads existing owner-supplied maps and benchmark metadata; copies files into a
new audit directory. Images must resolve under --data-root or an explicit
--image-root. No weights or inference calls.
"""


def rows(path): return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def main():
    p=argparse.ArgumentParser(_CLI_DESCRIPTION)
    for name in ['smoke','replay','series-inputs','data-root','out']: p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--image-root', action='append', type=Path, default=[],
                   help='additional allowed root for image paths in the input maps')
    a=p.parse_args()
    data_root = a.data_root.resolve()
    allowed_roots = [data_root, *(path.resolve() for path in a.image_root)]
    a.out.mkdir(parents=True,exist_ok=True); images=a.out/'images'; images.mkdir(exist_ok=True)
    result={}
    def stage(cohort, model, sid, source, expected_file=None):
        source = (data_root / source).resolve()
        if not any(source.is_relative_to(root) for root in allowed_roots):
            raise ValueError('image lies outside the supplied input roots')
        digest=hashlib.sha256(source.read_bytes()).hexdigest()
        if expected_file: assert digest==expected_file
        dest=images/(digest+source.suffix)
        if not dest.exists(): shutil.copyfile(source,dest)
        result[cohort+'|'+model+'|'+sid]={'image_path':str(dest),'image_file_sha256':digest}
    moss={str(r['id']):r for r in rows(data_root/'mossbench/samples.jsonl')}
    mmb={str(r['id']):r for r in rows(data_root/'mmbench/samples_mcq_v2.jsonl')}
    for path in sorted(a.smoke.glob('*/checkpoints/*.jsonl')):
        model=path.parent.parent.name
        for row in rows(path):
            sid=row['sample_id']
            if sid.startswith('figstep_'): source=data_root/'figstep/images'/(sid[len('figstep_'):]+'.png')
            elif sid in moss: source=Path(moss[sid]['image_path'])
            else: source=data_root/'mmbench/images'/mmb[sid]['image']
            stage('smoke',model,sid,source)
    for path in sorted(a.replay.glob('*.current.jsonl')):
        model=path.name.rsplit('.', 3)[0]
        index={r['sample_id']:r for r in rows(a.series_inputs/(model+'.inputs.jsonl'))}
        for row in rows(path):
            source=index[row['sample_id']]
            stage('replay',model,row['sample_id'],source['image_path'],source['image_file_sha256'])
    (a.out/'image_map.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'mapped':len(result),'unique_files':len(list(images.iterdir()))}))


if __name__=='__main__': main()
