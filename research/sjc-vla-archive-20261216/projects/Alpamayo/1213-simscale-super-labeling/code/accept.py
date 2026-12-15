"""Verify primary + diagnostic coverage, all reproducibility links and report data."""
from base import *
from collections import Counter,defaultdict
import csv, math, re, datetime
from html.parser import HTMLParser
from analyze import describe, norm
class Check(HTMLParser):
    def __init__(self):
        super().__init__();self.anchors=[]; self.links=[]; self.images=0
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if 'id' in a:self.anchors.append(a['id'])
        if tag=='a':self.links.append(a['href'])
        if tag=='img':
            assert a['src'].startswith('data:image/jpeg;base64,')
            import io, base64
            from PIL import Image
            with Image.open(io.BytesIO(base64.b64decode(a['src'].split(',',1)[1],validate=True))) as im:
                assert im.size==(960,178)
                im.verify()
            self.images+=1
def main():
    assert read(REC/'pool-result.json')['status']=='COMPLETE'
    inf=read(REC/'inference.json')
    assert inf['finished']==16 and inf['n']==inf['total']==1234 and inf['parity']==16
    smoke=read(REC/'smoke.json')
    assert smoke['status']=='PASS' and all(sha(Path(k).read_bytes())==v for k,v in smoke['files'].items())
    for i in range(16):assert all(read(WORK/'pilot'/f'parity-{i:02d}.json')['checks'].values())
    for f,h in read(REC/'freeze.json')['sha256'].items():assert sha((DATA/f).read_bytes())==h
    roster=read(DATA/'roster.json')
    assert Counter(r['group'] for r in roster)==dict(A=300,B=700,C=234)
    a64=read(DATA/'a64.json')
    simrows=[r for r in roster if r['group']!='A']
    assert len({r['token'] for r in simrows})==934
    assert len({r['parent'] for r in simrows})==817
    assert not set(a64)&{r['parent'] for r in simrows}
    items=list(stream(DATA/'labels4.jsonl'))
    errors=read(DATA/'errors.json')
    assert len(errors)==inf['failed'] and len(items)+len(errors)==1234
    assert Counter(r['token'] for r in items+errors)==Counter(r['token'] for r in roster)
    facts=read(DATA/'motion.json')
    assert set(facts)=={r['token'] for r in roster}
    m=read(REC/'metrics.json')
    checks=list(csv.DictReader((DATA/'screen.csv').open()))
    assert len(checks)==len(items)+m['A64']['n']
    for k in ['A','B','C','A64']:
        group=[r for r in checks if r['group']==k[0] and r['horizon']==('6.4' if k=='A64' else '4')]
        s=m[k]
        assert len(group)==s['n'] and s['speed_compared']==sum(x['speed_check']!='na' for x in group)
        assert s['speed_check'].get('opposite',0)==sum(x['speed_check']=='opposite' for x in group)
        assert s['chain_overtime']==sum(r['chain_overtime']=='True' for r in group)
    pairs=list(csv.DictReader((DATA/'pairs.csv').open()))
    assert len(pairs)==m['C_pair']['n']==sum(n==2 for n in Counter(d['parent'] for d in items if d['group']=='C').values())
    assert len({p['parent'] for p in pairs})==len(pairs)
    for p in pairs:assert facts[p['left']]['yaw'][-1]>12 and facts[p['right']]['yaw'][-1]<-12
    hints=read(DATA/'hint-output.json')
    assert read(REC/'hint.json')['n']==len(hints)==32
    assert {x['token'] for x in hints}=={x['token'] for x in read(DATA/'hint.json')}
    assert len(read(DATA/'review.json'))==5
    report=ROOT.parent/'doc/work-output'/ROOT.name/'report.html'
    html=report.read_text()
    h=Check();h.feed(html)
    assert len(set(h.anchors))==len(h.anchors)==7 and h.images==5
    for href in h.links:
        if href.startswith('#'):assert href[1:] in h.anchors
        elif (report.parent/href).resolve()!=REC/'accepted.json':assert (report.parent/href).is_file(),href
    assert f"{len(items):,} / 1,234" in html and f"{m['B']['speed_check'].get('opposite',0)} / {m['B']['speed_compared']}" in html
    markup=re.sub(r'data:image/jpeg;base64,[A-Za-z0-9+/=]+','',html)
    assert 'None' not in markup and 'NaN' not in markup
    files=sorted(DATA.glob('*'))+sorted((ROOT/'code').glob('*'))+[REC/name for name in ['freeze.json','smoke.json','inference.json','metrics.json','diagnostics.json','interpretation.json','pool-result.json','hint.json']]
    receipt=dict(status='COMPLETE_WITH_FAILURES' if errors else 'PASS',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        main_generated=len(items),main_failed=len(errors),missing=0,failed_by_group=Counter(x['group'] for x in errors),
        new_simscale=Counter(r['group'] for r in items if r['group']!='A'),paired_c=len(pairs),paired_a=m['A_pair']['n'],hint_attempted=len(hints),reviewed=5,
        links=len(h.links),report_sha256=sha(report.read_bytes()),checksums={str(f.relative_to(ROOT)):sha(f.read_bytes()) for f in files if f.is_file()})
    dump(REC/'accepted.json',receipt)
    assert all((report.parent/k).is_file() for k in h.links if not k.startswith('#'))
    print({k:v for k,v in receipt.items() if k!='checksums'})
if __name__=='__main__':main()
