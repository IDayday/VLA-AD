"""Validate the delivered draft and its source bindings, without model calls."""
from pathlib import Path
import base64
import hashlib
import io
import json
import re
import subprocess
import xml.etree.ElementTree as ET
from bs4 import BeautifulSoup
from PIL import Image

ROOT=Path('/mnt/workspace/ReCogDrive')
TASK=ROOT/'1027-representation_research_briefing'
REPORT=ROOT/'doc/work-output/1027-representation_research_briefing/representation_repair_briefing.html'


def main():
    text=REPORT.read_text();s=BeautifulSoup(text,'html.parser');checks={}
    data=json.loads((TASK/'analysis/REPORT_DATA.json').read_text())
    capture=json.loads((TASK/'sources/MANIFEST.json').read_text())
    final_dir=TASK/'sources/phase3_final_v1'
    final_capture=json.loads((final_dir/'MANIFEST.json').read_text())
    all_sources=capture['sources']+final_capture['sources']
    for item in all_sources:
        assert hashlib.sha256(Path(item['snapshot']).read_bytes()).hexdigest()==item['sha256']
    checks['all_snapshot_hashes_match']=len(all_sources)
    ids=[t['id'] for t in s.find_all(id=True)]
    assert len(ids)==len(set(ids)), 'Duplicate HTML ids'
    for a in s.find_all('a',href=True):
        assert a['href'].startswith('#'), 'Report must work without external documents'
        assert a['href'][1:] in ids, a['href']
    checks['internal_links_valid']=len(s.find_all('a',href=True))
    assert len(s.select('.side-toc nav a'))>=10
    assert '.side-toc{position:fixed' in text
    assert '@media(max-width:800px)' in text
    assert '@media print' in text
    checks['fixed_sidebar_responsive_print_rules']=True
    checks['tables']=len(s.find_all('table'))
    for t in s.find_all('table'):
        trs=t.find_all('tr');width=len(trs[0].find_all(['th','td']))
        def alignment(c):
            values=set(c.get('class',[])) & {'left','center'}
            assert len(values)==1, 'Missing or ambiguous alignment'
            return next(iter(values))
        aligns=[alignment(c) for c in trs[0].find_all(['th','td'])]
        for tr in trs:
            cells=tr.find_all(['th','td']);assert len(cells)==width
            assert [alignment(c) for c in cells]==aligns,'Inconsistent column alignment'
    checks['all_table_shapes_and_column_alignment']=True
    assert len(s.find_all('details'))>=10
    assert all(not d.has_attr('open') for d in s.find_all('details'))
    checks['closed_foldouts']=len(s.find_all('details'))
    image_hashes=[]
    for img in s.find_all('img'):
        assert img.get('alt')
        src=img['src'];assert src.startswith('data:image/')
        blob=base64.b64decode(src.split(',',1)[1],validate=True)
        if src.startswith('data:image/svg+xml'):
            svg=ET.fromstring(blob);assert 'viewBox' in svg.attrib
            assert svg.find('{*}title') is not None
        else:
            im=Image.open(io.BytesIO(blob));im.verify()
        image_hashes.append(hashlib.sha256(blob).hexdigest())
    provenance=json.loads((TASK/'analysis/FIGURE_PROVENANCE.json').read_text())
    for asset in provenance:
        assert asset['sha256'] in image_hashes,asset['asset']
    checks['embedded_images_valid']=len(image_hashes)
    checks['reused_figures_match']=len(provenance)
    assert not re.search(r'\{\{\w+\}\}',text)
    assert not s.find(attrs={'download':True})
    assert not s.find('script',src=True)
    checks['standalone_no_download_controls']=True
    body=s.find(id='transition')
    assert '53.466%' in body.get_text() and '4.581%' in body.get_text()
    assert not next(t for t in body.find_all('table') if '53.466%' in t.get_text()).find_parent('details')
    checks['R2_GT_pivot_evidence_visible']=True
    paired=s.find(id='paired')
    concept=next(f for f in paired.find_all('figure') if '子空间干预示意' in f.get_text())
    assert not concept.find_parent('details')
    retention=next(t for t in paired.find_all('table') if '该维搜索最佳' in t.get_text())
    assert not retention.find_parent('details')
    dimension=json.loads((TASK/'analysis/MEDIUM_DIMENSION_RETENTION.json').read_text())
    actual=[[c.get_text(' ',strip=True) for c in tr.find_all('td')] for tr in retention.find_all('tr')[1:]]
    assert actual==dimension['rows']
    original=(TASK/'sources/medium_dimension_original.svg').read_bytes()
    assert hashlib.sha256(original).hexdigest()==dimension['original_svg_sha256']
    drawn=(TASK/'assets/teacher_gain_by_dimension.svg').read_text()
    accessible_title='<title>同剂量教师增益保留：配对差分、双SVD残差与同维随机空间</title>'
    assert drawn.replace(accessible_title,'',1)==original.decode(),'Original curve content must not change'
    plot=next(f for f in paired.find_all('figure') if '原维数曲线' in f.get_text())
    assert not plot.find_parent('details')
    checks['subspace_concept_and_dimension_table_plot_in_main_text']=True
    experiments=s.find(id='experiments')
    for stage in ['route-stage1','route-stage2','route-stage3']:
        heading=experiments.find(id=stage)
        assert heading is not None and not heading.find_parent('details')
        assert s.select_one(f'.side-toc nav a[href="#{stage}"]')
    mechanisms=next(t for t in experiments.find_all('table') if '读取机制' in t.get_text() and '实际改了什么' in t.get_text())
    combinations=next(t for t in experiments.find_all('table') if '组合设计' in t.get_text() and '读取深度' in t.get_text())
    assert not mechanisms.find_parent('details') and not combinations.find_parent('details')
    assert '不是实验数据' in experiments.get_text()
    checks['three_route_stages_have_visible_design_explanations']=True
    distill=s.find(id='distillation')
    assert all(t.find_parent('details') is not None for t in distill.find_all('table'))
    checks['old_distillation_details_folded']=True
    assert f'{data["best_PDMS"]:.4f}' in s.get_text()
    assert str(data['phase3_completed_TEST_views']) in s.find(id='experiments').get_text()
    b=json.loads((final_dir/'best_decision_diagnostic.json').read_text())['results']
    for key in ['actual','perfect_enable_only','perfect_expert_only','perfect_enable_and_expert']:
        assert f'{b[key]["PDMS"]:.4f}' in s.find(id='diagnosis').get_text()
    checks['core_display_values_match_structured_evidence']=True
    completed=json.loads((final_dir/'phase3_results.json').read_text())
    trained=json.loads((final_dir/'phase3_train_results.json').read_text())
    closeout=json.loads((final_dir/'phase3_closeout.json').read_text())
    assert completed['all_declared_complete'] and completed['completed_views']==198
    assert trained['all_declared_complete'] and trained['completed_views']==64
    assert data['phase3_training_complete']==data['phase3_training_declared']==32
    assert closeout['status']=='COMPLETE_ALL_DECLARED_PHASE3_AND_WINDOW_SUPPLEMENTS'
    assert closeout['main_TEST_views']==data['phase3_completed_TEST_views']==198
    assert closeout['primary_TRAIN_views']==data['phase3_primary_TRAIN_views']==64
    fulltokens=next(t for t in experiments.find_all('table') if '完整场景读取' in t.get_text())
    assert not fulltokens.find_parent('details')
    for route in ['E_FULL_LINEAR','E_MEAN_LINEAR','E_FULL_MLP','E_FULL_TRANSFORMER']:
        r=next(r for r in completed['results'] if r['route']==route and r['step']==4023 and r['view']=='RAW0')
        assert f'{r["PDMS"]:.4f}' in fulltokens.get_text()
        assert f'{r["gain"]:+.4f}' in fulltokens.get_text()
    fit=next(t for t in s.find(id='diagnosis').find_all('table') if '完整TRAIN增益' in t.get_text())
    assert not fit.find_parent('details')
    for r in json.loads((final_dir/'phase3_common_final_fit.json').read_text())['rows']:
        for key in ['TRAIN_gain','TUNE_gain','TEST_gain']:assert f'{r[key]:+.4f}' in fit.get_text()
    short=next(t for t in experiments.find_all('table') if '固定原启用范围' in t.get_text())
    short_rows=json.loads((final_dir/'phase3_expert_study.json').read_text())['results']
    for r in short_rows:
        if r['view']=='RAW0':assert f'{r["gain"]:+.4f}' in short.get_text()
    for stale in ['路由第三阶段进行中','仍在进行：让辅助选择器','四个完整Token方案未完成','完整TRAIN拟合评价仍在补齐']:
        assert stale not in s.get_text(),stale
    checks['phase3_complete_counts_and_final_tables_match_evidence']=True
    scripts='\n'.join(x.get_text() for x in s.find_all('script'))
    js=TASK/'analysis/report_inline.js';js.write_text(scripts)
    result=subprocess.run(['node','--check',str(js)],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    checks['inline_javascript_syntax']=True
    # Read-only comparison; concurrent research is allowed to update its sources.
    current=[]
    for source in all_sources:
        p=Path(source['source'])
        if p.suffix=='.html':current.append(dict(path=str(p),unchanged_since_capture=hashlib.sha256(p.read_bytes()).hexdigest()==source['sha256']))
    checks['original_report_current_hashes']=current
    checks['browser_rendering_performed']=False
    checks['browser_limitation']='No local browser renderer available; static HTML/SVG/JS/data checks only. Paired scatter inspected as an image.'
    output=dict(status='PASS_REPORT_STATIC_AND_EVIDENCE_VALIDATION',report=str(REPORT),
                sha256=hashlib.sha256(REPORT.read_bytes()).hexdigest(),checks=checks,
                no_training_inference_scoring_or_queue_operations=True)
    (TASK/'analysis/VALIDATION.json').write_text(json.dumps(output,ensure_ascii=False,indent=2))
    print(json.dumps(dict(status=output['status'],tables=checks['tables'],foldouts=checks['closed_foldouts'],
                          figures=checks['embedded_images_valid'],sha256=output['sha256']),ensure_ascii=False))


if __name__=='__main__':main()
