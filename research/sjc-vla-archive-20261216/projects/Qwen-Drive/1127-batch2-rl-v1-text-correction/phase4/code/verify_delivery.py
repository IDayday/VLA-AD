"""Check that the delivered primary and supplemental tables resolve to the independently verified immutable traces."""
import csv,hashlib
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit,unquote
from state import DATA,STAGE,read,write
from publish import REPORT

class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.references=set()
        self.ids=set()
    def handle_starttag(self,tag,attributes):
        attributes=dict(attributes)
        if 'id' in attributes:self.ids.add(attributes['id'])
        self.references.update(attributes[field] for field in ('href','src') if field in attributes)

def table(name):
    with (DATA/name).open(encoding='utf-8',newline='') as f:
        rows=list(csv.DictReader(f,delimiter='\t'))
    out={r['scene_token']:r for r in rows}
    assert len(out)==len(rows),name
    return out

def main():
    v=read(DATA/'validation.json');assert v['stage']=='complete' and not v['pending_numerical_audits']
    a=read(DATA/'accepted-pairs.json');z=read(DATA/'replay-index.json');groups=read(DATA/'primary-cohort.json')
    all_rows=table('text-pairs.tsv');primary=table('primary-pairs.tsv');extra=table('additional-pairs.tsv');matched=table('primary-matched-pairs.tsv')
    assert len(all_rows)==v['verified'] and len(primary)==v['goal']
    assert set(all_rows)==set(a)==set(z)==set(primary)|set(extra) and not set(primary)&set(extra)
    assert set(primary)==set(groups['primary_tokens']) and set(extra)==set(groups['additional_tokens'])
    assert set(matched)=={t for t,r in primary.items() if r['same_sentences_tokens_anchor']=='1'}
    for t,r in all_rows.items():
        assert r==(primary|extra)[t]
        p=a[t];c=p['chosen'];assert r['original_text']==c['style']['original'] and r['corrected_text']==c['style']['corrected']
        assert r['corrected_trajectory_directory']==z[t]['corrected_path']==c['path']
        assert Path(r['execution_review']).is_file(),t
    snap=read(DATA/'threshold-snapshot.json')
    assert len(snap['selected'])>=len(primary) and groups['replaced_scene_tokens']==sorted(set(snap['selected'])-set(primary))
    page=REPORT.read_text(encoding='utf-8');parser=Links();parser.feed(page)
    assert 'phase4' in parser.ids and '最终复核' in page and '收尾新增场景清单' in page
    for url in parser.references:
        u=urlsplit(url)
        if u.scheme:continue
        if u.path:assert (REPORT.parent/unquote(u.path)).exists(),url
        elif u.fragment:assert u.fragment in parser.ids,url
    files=[REPORT]+[DATA/f for f in ('accepted-pairs.json','replay-index.json','primary-pairs.tsv','primary-matched-pairs.tsv','additional-pairs.tsv','text-pairs.tsv','primary-cohort.json','validation.json','rescore-spot.json','closeout.json')]
    write(DATA/'delivery.json',{'primary':len(primary),'additional':len(extra),'all':len(all_rows),'primary_matched':len(matched),
            'report_references_checked':len(parser.references),'sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}})
    print('Delivered',len(primary),'+',len(extra),'unique scenes;',len(parser.references),'report references checked.')
if __name__=='__main__':main()
