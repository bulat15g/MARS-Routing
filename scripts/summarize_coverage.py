#!/usr/bin/env python3
"""Summarize coverage and relocate archived controller arcs. See docs/tools.md#coverage-and-tree-digests."""
import argparse,csv,difflib,hashlib,json
from pathlib import Path


_CLI_DESCRIPTION = """Summarize current coverage and relocate the 19 archived controller arcs.

Original locators belong to the source snapshot supplied with --before. A
relocated arc is counted only when both endpoints lie on identical line blocks.
"""


def main():
    p=argparse.ArgumentParser(_CLI_DESCRIPTION)
    for name in ['coverage','before','branches','out']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--root',type=Path,default=Path.cwd())
    a=p.parse_args(); cov=json.loads(a.coverage.read_text())
    historical_layout = Path('software') / 'mars'
    summary={'totals':cov['totals'],'modules':{n:r['summary'] for n,r in cov['files'].items()},'original_19':[]}
    for row in csv.DictReader(a.branches.open()):
        if not row['file'].endswith(('policy_decision.py','series_policy.py')):continue
        archived_path = Path(row['file'])
        relative = archived_path.relative_to(historical_layout) if archived_path.is_relative_to(historical_layout) else archived_path
        before = a.before / archived_path
        if not before.is_file():
            before = a.before / relative
        old = before.read_text().splitlines()
        new = (a.root / relative).read_text().splitlines()
        name = relative.as_posix()
        current_summary = cov['files'].get(name)
        if current_summary is None:
            current_summary = cov['files'][(historical_layout / relative).as_posix()]
        blocks=difflib.SequenceMatcher(None,old,new,autojunk=False).get_matching_blocks()
        def relocate(value):
            line=int(value)
            if line<0:return line
            candidates=[b.b+line-b.a for b in blocks if b.a<=line-1<b.a+b.size]
            return candidates[0] if len(candidates)==1 else None
        arc=[relocate(row['from_line']),relocate(row['to_line'])]
        summary['original_19'].append({'file':name,'old_arc':[int(row['from_line']),int(row['to_line'])],
            'new_arc':arc,'covered':arc in current_summary['executed_branches'],
            'missing':arc in current_summary['missing_branches']})
    summary['original_19_covered']=sum(r['covered'] for r in summary['original_19'])
    summary['source_sha256']={str(path.relative_to(a.root)):hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (a.root/'src').glob('*.py')}
    a.out.write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({'totals':summary['totals'],'original_19_covered':summary['original_19_covered']}))


if __name__=='__main__':main()
