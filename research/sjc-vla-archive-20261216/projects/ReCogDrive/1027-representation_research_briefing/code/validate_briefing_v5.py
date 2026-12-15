"""Static and evidence checks for the advisor synthesis. No model or queue access."""
from pathlib import Path
from datetime import datetime, timezone
import base64
import hashlib
import io
import json
import re
import statistics
import subprocess
import xml.etree.ElementTree as ET
from bs4 import BeautifulSoup
from PIL import Image

ROOT = Path('/mnt/workspace/ReCogDrive')
TASK = ROOT / '1027-representation_research_briefing'
SRC = TASK / 'sources/v5_batch7_complete'
REPORT = ROOT / 'doc/work-output/1027-representation_research_briefing/representation_repair_briefing.html'


def text(v):
    value=str(v)
    return BeautifulSoup(value, 'html.parser').get_text(' ', strip=True) if '<' in value or '&' in value else value.strip()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    raw = REPORT.read_text()
    s = BeautifulSoup(raw, 'html.parser')
    data = json.loads((TASK/'analysis/REPORT_DATA.json').read_text())
    assert data['revision']=='v5_batch7_complete_research_logic'
    manifests=[SRC/'MANIFEST.json',TASK/'sources/MANIFEST.json',TASK/'sources/phase3_final_v1/MANIFEST.json']
    entries=[]
    for p in manifests:
        for item in json.loads(p.read_text())['sources']:
            assert digest(Path(item['snapshot']))==item['sha256'], item['snapshot']
            entries.append(item)
    checks={'snapshot_hashes_match':len(entries)}
    ids=[x['id'] for x in s.find_all(id=True)]
    assert len(ids)==len(set(ids)), 'duplicate id'
    links=s.find_all('a',href=True)
    for a in links:
        assert a['href'].startswith('#') and a['href'][1:] in ids, a
    checks['internal_links']=len(links)
    sections=[x.get('id') for x in s.find_all('section')]
    expected=['framework','transition','paired','library','route','facts','decision','alignment','precision','usage','experiments','distillation','judgment','evidence']
    assert sections==expected
    for sec in sections:
        assert s.select_one(f'.side-toc a[href="#{sec}"]')
    assert '.side-toc{position:fixed' in raw and '@media(max-width:800px)' in raw and '@media print' in raw
    assert s.select_one('.toc-button[for="toc-toggle"]') and s.select_one('.toc-backdrop[for="toc-toggle"]')
    checks['sidebar_and_mobile_controls']=True
    for t in s.find_all('table'):
        rows=t.find_all('tr');cells=rows[0].find_all(['td','th']);width=len(cells)
        align=[set(c.get('class',[])) & {'center','left'} for c in cells]
        assert all(len(a)==1 for a in align)
        for tr in rows:
            cells=tr.find_all(['td','th'])
            assert len(cells)==width
            assert [set(c.get('class',[])) & {'center','left'} for c in cells]==align
    checks['tables']=len(s.find_all('table'))
    for key,tab in data['tables'].items():
        t=s.find('table',attrs={'data-evidence':key});assert t is not None,key
        actual=[[c.get_text(' ',strip=True) for c in tr.find_all(['th','td'])] for tr in t.find_all('tr')]
        want=[[text(c) for c in row] for row in [tab['headers'],*tab['rows']]]
        assert actual==want,key
        source=tab.get('source')
        if isinstance(source,dict) and 'raw_rows' in source:
            rows=[[r[i] for i in source['columns']] for r in source['raw_rows']]
            for row in rows:row[0]=source['rename'].get(row[0],row[0])
            assert rows==tab['rows'],key
            origin=BeautifulSoup((SRC/source['report']).read_text(),'html.parser')
            originals=origin.find(id=source['section']).find_all('table')
            original=next(t for t in originals if source['match'] in t.get_text(' ',strip=True))
            original_rows=[[c.get_text(' ',strip=True) for c in tr.find_all(['th','td'])] for tr in original.find_all('tr')]
            assert all(row in original_rows for row in source['raw_rows']),key
    checks['bound_tables']=len(data['tables'])
    for key,record in data['facts'].items():
        el=s.find(attrs={'data-fact':key});assert el and el.get_text()==record['display'],key
    # Independently re-aggregate the decisive comparison from original accepted rows.
    dec=json.loads((SRC/'stage4_decisions.json').read_text())
    accepted=json.loads((SRC/'stage4_acceptance.json').read_text())
    base=accepted['populations']['TEST']['Base_PDMS']
    def rows(mode,pop='TEST'):
        return [r for r in dec['rows'] if r['family']=='P4_COMBINED' and r['mode']==mode and r['population']==pop and r['endpoint']=='main' and r['kind']=='U9']
    modes=['NONE','ROAD_FIELD','BOTH_FIELD','GT_ROAD','GT_BOTH']
    for mode,row in zip(modes,data['tables']['facts_same_head']['rows']):
        rr=rows(mode);assert len(rr)==3
        value=statistics.mean(r['PDMS'] for r in rr)
        assert row[1]==f'{value:.4f}' and row[2]==f'{value-base:+.4f}'
        assert all(r['privileged']==mode.startswith('GT_') for r in rr)
    for mode,row in zip(modes,data['tables']['facts_all_pop']['rows']):
        assert row[1:4]==[f'{statistics.mean(r["PDMS"] for r in rows(mode,p)):.4f}' for p in ['TRAIN','TUNE','TEST']]
    best=json.loads((SRC/'batch7_stage1_closeout.json').read_text())['ordinary_best_observed']
    assert data['ordinary_best']==best
    assert data['facts']['ordinary_best']['value']==best['PDMS']
    assert data['facts']['diagnostic']['value']==statistics.mean(r['PDMS'] for r in rows('GT_BOTH'))
    assert data['facts']['base']['value']==base
    assert accepted['status']=='PASS_INDEPENDENT_SCORE_COVERAGE_AND_INVENTORY'
    assert accepted['score_rows_checked']==1004 and accepted['max_PDMS_error']==0 and accepted['ability_rows_checked']==90
    checks['core_numeric_aggregates_and_privilege_labels']=True
    for sec in ['facts','decision','alignment','precision']:
        el=s.find(id=sec)
        assert any(not t.find_parent('details') for t in el.find_all('table'))
    assert not s.find('table',attrs={'data-evidence':'facts_same_head'}).find_parent('details')
    assert s.find('table',attrs={'data-evidence':'b6primaries'}).find_parent('details')
    assert s.find('table',attrs={'data-evidence':'post'}).find_parent('details')
    checks['priority_evidence_visible_other_controls_folded']=True
    # Keep the previously approved foundations, illustrations and distillation boundaries.
    old=BeautifulSoup((SRC/'briefing_v4.html').read_text(),'html.parser')
    for name in ['framework','transition','paired','library']:
        assert str(s.find(id=name))==str(old.find(id=name)),name
    assert '53.466%' in s.find(id='transition').get_text()
    paired=s.find(id='paired')
    for fig in paired.find_all('figure'):assert not fig.find_parent('details')
    dim=json.loads((TASK/'analysis/MEDIUM_DIMENSION_RETENTION.json').read_text())
    dt=next(t for t in paired.find_all('table') if '该维搜索最佳' in t.get_text())
    assert [[c.get_text(' ',strip=True) for c in tr.find_all('td')] for tr in dt.find_all('tr')[1:]]==dim['rows']
    checks['approved_foundations_and_dimension_evidence_preserved']=True
    images=[]
    for im in s.find_all('img'):
        assert im.get('alt') and im['src'].startswith('data:image/')
        blob=base64.b64decode(im['src'].split(',',1)[1],validate=True)
        if im['src'].startswith('data:image/svg+xml'):
            svg=ET.fromstring(blob);assert 'viewBox' in svg.attrib and svg.find('{*}title') is not None
        else:Image.open(io.BytesIO(blob)).verify()
        images.append(hashlib.sha256(blob).hexdigest())
    old_images=[hashlib.sha256(base64.b64decode(im['src'].split(',',1)[1])).hexdigest() for im in old.find_all('img')]
    assert sorted(images)==sorted(old_images)
    checks['embedded_figures_preserved']=len(images)
    details=s.find_all('details');assert len(details)>=15 and not any(x.has_attr('open') for x in details)
    checks['foldouts']=len(details)
    assert not s.find(attrs={'download':True}) and not s.find('script',src=True) and not s.find('link',href=True)
    assert not re.search(r'\{\{\w+\}\}',raw)
    for forbidden in ['路由第三阶段进行中','阶段四尚未完成','需要等待第三阶段完成']:
        assert forbidden not in s.get_text(),forbidden
    js=TASK/'analysis/report_inline.js';js.write_text('\n'.join(x.get_text() for x in s.find_all('script')))
    r=subprocess.run(['node','--check',str(js)],capture_output=True,text=True)
    assert r.returncode==0,r.stderr
    checks['javascript_syntax_valid']=True
    checks['browser_visual_rendering']=False
    checks['browser_limitation']='No installed browser renderer; static HTML, CSS hooks, SVG/image, JS and evidence checks only.'
    checks['source_reports_unchanged']=[dict(path=item['source'],same_hash=digest(Path(item['source']))==item['sha256']) for item in json.loads((SRC/'MANIFEST.json').read_text())['sources'] if Path(item['source'])!=REPORT]
    assert all(x['same_hash'] for x in checks['source_reports_unchanged'])
    result=dict(status='PASS_V5_REPORT_STATIC_AND_EVIDENCE_VALIDATION',time=datetime.now(timezone.utc).isoformat(),
                report=str(REPORT),sha256=digest(REPORT),checks=checks,no_training_inference_scoring_or_queue_operations=True)
    (TASK/'analysis/VALIDATION.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps({k:result[k] for k in ['status','sha256']},ensure_ascii=False))
    print(json.dumps({k:checks[k] for k in ['tables','bound_tables','foldouts','embedded_figures_preserved']},ensure_ascii=False))


if __name__=='__main__':main()
