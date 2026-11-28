"""Replay the 34 disclosed separating observations against current source.

--before points to the immutable source snapshot for the disclosed records.
Exact original replacements are mapped through byte-identical blocks, with
original SHA verified. This is a post-disclosure regression check, not a new
holdout mutation score; it never mutates the source tree or archive in place.

From the repository root: PYTHONPATH=src python -m tests.run_disclosed_regressions
"""
import argparse
import concurrent.futures
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

from tests.run_wave7_mutations import MutationMapper, snapshot_contents

def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--before',type=Path,required=True)
    parser.add_argument('--classification',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    a=parser.parse_args()
    source = Path(__file__).resolve().parents[1]
    if a.out.resolve().is_relative_to(source):
        parser.error('--out must be outside the repository')
    os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
        MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',
        PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    with a.classification.open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r['class'] == 'пробел требований']
    assert len(rows)==34
    files = snapshot_contents(source)
    mapper = MutationMapper(a.before, files)
    mappings = []
    for row in rows:
        try:
            mapped = mapper.map(row, allow_exact_token=False)
        except (KeyError, ValueError, OSError, SyntaxError) as exc:
            raise SystemExit(f"cannot map {row['id']}: {exc}; no replay was started") from exc
        mappings.append(dict(row, file=mapped['file'], current_start=int(mapped['start']),
                             current_end=int(mapped['end'])))
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/'mapping.json').write_text(json.dumps(mappings,indent=2)+'\n')
    def worker(index):
        home=a.out/f'worker{index}'
        for rel,data in files.items():
            p=home/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
        result=[]
        for row in mappings[index::4]:
            path=home/row['file'];original=path.read_bytes()
            cmd=[sys.executable,'-m','pytest','-q','-p','no:cacheprovider',
                 f'tests/test_wave8_regressions.py::test_disclosed_survivor_regression[{row["id"]}]']
            for state in ['baseline','mutant']:
                if state=='mutant':path.write_bytes(original[:row['current_start']]+row['replacement'].encode()+original[row['current_end']:])
                try:
                    r=subprocess.run(cmd,cwd=home,capture_output=True,text=True,timeout=30,
                                     env={**os.environ, "PYTHONPATH": "src"})
                    (a.out/f'{row["id"]}-{state}.log').write_text(r.stdout+r.stderr)
                    result.append(dict(id=row['id'],state=state,returncode=r.returncode))
                finally:path.write_bytes(original)
        return result
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results=sum((f.result() for f in [pool.submit(worker,i) for i in range(4)]),[])
    summary={'cases':34,'baseline_passed':sum(r['state']=='baseline' and r['returncode']==0 for r in results),
        'mutants_detected':sum(r['state']=='mutant' and r['returncode']==1 for r in results),
        'bias':'all survivors already disclosed; not a holdout estimate','results':results}
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='results'}))
    assert summary['baseline_passed']==summary['mutants_detected']==34


if __name__=='__main__':main()
