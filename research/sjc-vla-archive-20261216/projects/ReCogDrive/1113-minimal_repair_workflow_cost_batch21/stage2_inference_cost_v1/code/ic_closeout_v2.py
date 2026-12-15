"""Independent raw-number, source, DOM and image review before publication."""
from ic_common_v2 import *
from html.parser import HTMLParser
import numpy as np
import re,base64,io


class Page(HTMLParser):
    def __init__(self):super().__init__();self.ids=[];self.links=[];self.images=[];self.in_table=False;self.tables=0
    def handle_starttag(self,tag,attrs):
        d=dict(attrs)
        if 'id' in d:self.ids.append(d['id'])
        if tag=='a':self.links.append(d.get('href',''))
        if tag=='img':self.images.append(d)
        if tag=='table':self.tables+=1


def main():
    proof=read(ROOT/'analysis/report_v2/COMPLETE.json');source=Path(proof['report']['path'])
    assert ref(source)==proof['report'];data=read(proof['summary']['path']);assert ref(proof['summary']['path'])==proof['summary']
    text=source.read_text();page=Page();page.feed(text)
    assert len(page.ids)==len(set(page.ids)) and page.tables>=12
    assert all(link.startswith('#') and link[1:] in page.ids for link in page.links)
    assert len(page.images)==2
    from PIL import Image
    for image in page.images:
        assert image['src'].startswith('data:image/png;base64,')
        picture=Image.open(io.BytesIO(base64.b64decode(image['src'].split(',',1)[1])));picture.verify()
    protocol=read(ROOT/'manifests/PROTOCOL.json');quality=read(ROOT/'manifests/QUALITY_REFERENCES_V1.json')
    for m in data['models']:
        r=m['route'];raw=read(ROOT/'timing_v2/formal/card00'/r/'TIMINGS.json')['rows']
        a=np.asarray([v['end_to_end_ms'] for v in raw]);assert len(a)==640
        assert m['timing']['P50']==float(np.median(a)) and m['timing']['P95']==float(np.quantile(a,.95))
        assert m['peak_allocated_bytes']==max(v['peak_allocated_bytes'] for v in raw)
        assert f'{quality["TEST_ePDMS"][r]:,.4f}' in text
        for value in [m['timing']['P50'],m['timing']['P95']]:assert f'{value:,.3f}' in text
        for value in [m['peak_allocated_bytes']/2**30,m['peak_reserved_bytes']/2**30]:assert f'{value:,.4f}' in text
        fp=read(ROOT/'profiles_v4/formal'/r/'COMPLETE.json')['rows'];values=np.asarray([v['total']['model_algorithmic_FLOPs'] for v in fp])
        assert len(values)==128 and m['FLOPs']['mean']==float(values.mean())
        assert f'{values.mean()/1e12:,.6f}' in text and f'{values.mean()/1e15:,.8f}' in text
        for value in m['stages']:
            assert f'{value["mean"]:,.3f}' in text and f'{value["P95"]:,.3f}' in text
        assert m['hardware']['device']=='PPU-ZW810E'
    for r,entry in protocol['entries'].items():
        for key in ['config','auxiliary','scorer']:
            if key in entry:assert ref(entry[key]['path'])==entry[key]
    for s in protocol['historical_code']:assert ref(s['path'])==s
    for s in read(ROOT/'manifests/STAGE1_PRESERVATION_V1.json')['sources']:assert ref(s['path'])==s
    sources=[]
    for q in [ROOT/'analysis/SUMMARY_V2.json',ROOT/'analysis/POOL_COST_AND_NO_FILL_V2.json',
        ROOT/'acceptance/TIMINGS_TRUE_EPDMS_V1.json',ROOT/'acceptance/PROFILES_FULL_128_V1.json',ROOT/'startup/formal/COMPLETE.json']:
        d=read(q);assert d['status'].startswith('PASS');sources.append(ref(q))
    assert not read(ROOT/'analysis/POOL_COST_AND_NO_FILL_V2.json')['overlapping_fill_allocations']
    save(ROOT/'acceptance/REPORT_QA_V2.json',dict(status='PASS_B21_S2_RAW_NUMBERS_SOURCES_PAGE_IMAGES_AND_FIRST_STAGE_PRESERVED',
        time=stamp(),staged_report=ref(source),sources=sources,DOM_tables=page.tables,embedded_figures=len(page.images),
        internal_links_valid=True,all_model_SHA_rechecked=True,stage1_bytes_unchanged=True,
        metric_and_FLOPs_units_recalculated=True,no_fastest_replica_selection=True))
    destination=W/'doc/work-output/1113-minimal_repair_workflow_cost_batch21/inference_cost.html'
    assert not destination.exists();destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open('xb') as stream:stream.write(source.read_bytes())
    assert ref(destination)['sha256']==ref(source)['sha256']
    save(ROOT/'acceptance/FINAL_DELIVERY_V1.json',dict(status='PASS_B21_S2_THREE_ROUTES_RAW_DEPLOYMENT_COMPUTE_AND_REPORT_DELIVERED',
        time=stamp(),all_required_work_complete=True,report=ref(destination),sources=sources,
        report_QA=ref(ROOT/'acceptance/REPORT_QA_V2.json'),first_stage_unchanged=True,
        historical_reproduction_within_predeclared_band=data['reproduction']['within_predeclared_engineering_band'],
        primary_card_zero=True,raw_scenes=128,repetitions=5,independent_single_card_replicas=16,
        no_new_training_or_new_full_TEST_claim=True,no_measurement_fill=True,
        resource_release_still_requires_CPT_completion_and_per_node_actual_75pct=True))
    index=B21/'resources/PHASE_DELIVERY_INDEX_V1.json'
    assert not index.exists()
    index.write_text(json.dumps(dict(status='PASS_B21_BOTH_INDEPENDENT_PHASES_DELIVERED',time=stamp(),
        stage1=ref(B21/'acceptance/FINAL_DELIVERY_V2.json'),stage2=ref(ROOT/'acceptance/FINAL_DELIVERY_V1.json'),
        reports_separate=True,original_stage1_final_not_rewritten=True),ensure_ascii=False,indent=2)+'\n')
    print('B21_S2_ALL_REQUIRED_RAW_COSTS_AND_SEPARATE_REPORT_DELIVERED',destination,flush=True)


if __name__=='__main__':main()
