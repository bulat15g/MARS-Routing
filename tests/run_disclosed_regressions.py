"""Replay the 34 disclosed separating observations against current source.

--before points to the immutable source snapshot for the disclosed records.
Exact original replacements are mapped through byte-identical blocks, with
original SHA verified. This is a post-disclosure regression check, not a new
holdout mutation score; it never mutates the source tree or archive in place.
"""
import argparse
import concurrent.futures
import csv
import difflib
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time



def byte_blocks(before, current):
    """Map byte-identical lines; avoid quadratic byte matching on Python files."""
    if before == current:
        return [(0, 0, len(before))]
    left, right = before.splitlines(keepends=True), current.splitlines(keepends=True)
    lo, ro = [0], [0]
    for line in left: lo.append(lo[-1] + len(line))
    for line in right: ro.append(ro[-1] + len(line))
    return [(lo[b.a], ro[b.b], lo[b.a+b.size]-lo[b.a])
            for b in difflib.SequenceMatcher(None, left, right, autojunk=False).get_matching_blocks()]


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--before',type=Path,required=True)
    parser.add_argument('--classification',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    a=parser.parse_args()
    source = Path(__file__).resolve().parents[1]
    package = Path('software') / 'mars'
    if a.out.resolve().is_relative_to(source):
        parser.error('--out must be outside the repository')
    a.out.mkdir(parents=True,exist_ok=False)
    os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
        MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',
        PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    rows=[r for r in csv.DictReader(a.classification.open()) if r['class']=='пробел требований']
    assert len(rows)==34
    mappings=[]; block_cache={}
    for row in rows:
        archived_path = Path(row['file'])
        relative = archived_path.relative_to(package) if archived_path.is_relative_to(package) else archived_path
        if not relative.is_relative_to('src') or '..' in relative.parts:
            raise ValueError('mutation must identify a file inside src/')
        row['file'] = relative.as_posix()
        before_path = a.before / archived_path
        if not before_path.is_file():
            before_path = a.before / relative
        old = before_path.read_bytes()
        current = (source / relative).read_bytes()
        assert hashlib.sha256(old).hexdigest()==row['source_sha256']
        start,end=int(row['start']),int(row['end'])
        assert old[start:end].decode()==row['original']
        if row["file"] not in block_cache:
            block_cache[row["file"]]=byte_blocks(old,current)
        blocks=block_cache[row["file"]]
        mapped=[right+start-left for left,right,size in blocks if left<=start and end<=left+size]
        assert len(mapped)==1,(row['id'],'changed mutation location')
        mappings.append(dict(row,current_start=mapped[0],current_end=mapped[0]+end-start))
    files = {file.relative_to(source): file.read_bytes()
             for directory in ('src', 'configs', 'scripts', 'examples', 'tests')
             for file in (source / directory).rglob('*')
             if file.is_file() and not {'__pycache__', '.pytest_cache', 'release'}
             .intersection(file.relative_to(source).parts)}
    (a.out/'mapping.json').write_text(json.dumps(mappings,indent=2)+'\n')
    def worker(index):
        home=a.out/f'worker{index}'
        for rel,data in files.items():
            p=home/package/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
        result=[]
        for row in mappings[index::4]:
            path=home/package/row['file'];original=path.read_bytes()
            cmd=[sys.executable,'-m','pytest','-q','-p','no:cacheprovider',
                 f'{package / "tests" / "test_wave8_regressions.py"}::test_disclosed_survivor_regression[{row["id"]}]']
            for state in ('baseline','mutant'):
                if state=='mutant':path.write_bytes(original[:row['current_start']]+row['replacement'].encode()+original[row['current_end']:])
                try:
                    r=subprocess.run(cmd,cwd=home,capture_output=True,text=True,timeout=30)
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
