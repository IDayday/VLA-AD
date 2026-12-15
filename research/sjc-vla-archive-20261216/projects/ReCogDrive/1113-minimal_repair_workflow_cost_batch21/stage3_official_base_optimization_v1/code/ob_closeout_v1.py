"""Independent phase-three raw-number, source, preservation and page audit."""
from ob_common_v1 import *
from html.parser import HTMLParser
import numpy as np
import base64,io


class Page(HTMLParser):
 def __init__(self):
  super().__init__();self.ids=[];self.links=[];self.images=[];self.tables=0
 def handle_starttag(self,tag,attrs):
  d=dict(attrs)
  if 'id' in d:self.ids.append(d['id'])
  if tag=='a':self.links.append(d.get('href',''))
  if tag=='img':self.images.append(d)
  if tag=='table':self.tables+=1


def check_ref(value):
 assert ref(value['path'])==value,value


def main():
 proof=read(ROOT/'analysis/report_v1/COMPLETE.json');check_ref(proof['report']);check_ref(proof['summary']);check_ref(proof['stage2_snapshot']);check_ref(proof['plot'])
 staged=Path(proof['report']['path']);text=staged.read_text();page=Page();page.feed(text)
 assert len(page.ids)==len(set(page.ids)) and page.tables>=20
 for link in page.links:
  assert (link.startswith('#') and link[1:] in page.ids) or link=='https://github.com/xiaomi-research/recogdrive/tree/5831ee83c7a6a40bf6919715b96b0e9ba2b48335/navsim/agents/recogdrive',link
 assert len(page.images)==3
 from PIL import Image
 for entry in page.images:
  assert entry['src'].startswith('data:image/png;base64,')
  with Image.open(io.BytesIO(base64.b64decode(entry['src'].split(',',1)[1]))) as picture:picture.verify()
 # The entire old report must be recoverable exactly, not merely its numbers.
 recovered=text.replace(proof['stage3_section'],'',1).replace(proof['nav'],'',1)
 recovered=recovered.replace('<title>第21批｜原图部署与等价工程实现</title>','<title>第21批第二阶段｜原图部署与推理计算量</title>',1).replace('第21批 · 第二、三阶段 · 单前视 · 原图部署','第21批 · 第二阶段 · 单前视 · 原图部署',1)
 snapshot=read(ROOT/'manifests/STAGE2_SNAPSHOT_V1.json')
 for key in ['snapshot','stage2_FINAL','stage2_summary','stage1_final']:check_ref(snapshot[key])
 assert recovered.encode()==Path(snapshot['snapshot']['path']).read_bytes()
 for item in read(S2/'manifests/STAGE1_PRESERVATION_V1.json')['sources']:check_ref(item)
 data=read(ROOT/'analysis/SUMMARY_V1.json');cost=read(ROOT/'analysis/POOL_COSTS_V1.json')
 assert data['timing_target_met'] and data['old_main_reference_not_retimed'] and data['no_more_engineering_variants_after_target']
 sources=[]
 for name in ['OFFICIAL_BASELINE_V1.json','GRAPH_RAW_TIMING_V1.json','FULL_TEST_EQUIVALENCE_V1.json','ALL_33_PANEL_CANDIDATES_V1.json']:
  path=ROOT/'acceptance'/name;value=read(path);assert value['status'].startswith('PASS');sources.append(ref(path))
 full=read(ROOT/'acceptance/FULL_TEST_EQUIVALENCE_V1.json')
 assert full['scenes']==12146 and full['noise_trajectories']==60730
 assert not full['choice_changes'] and not full['non_bitwise_trajectories'] and full['maximum_trajectory_error']==0
 assert data['maximum_true_ePDMS_error']==0 and data['all_final_60730_trajectories_bitwise_equal']
 official=read(ROOT/'acceptance/OFFICIAL_BASELINE_V1.json');graph=read(ROOT/'acceptance/GRAPH_RAW_TIMING_V1.json')
 old=read(S2/'analysis/SUMMARY_V2.json');protocol=read(S2/'manifests/PROTOCOL.json')
 original_by_name={'CACHED_IL_BASE':old['models'][0],'MAIN_REFERENCE':old['models'][1]}
 for row in data['models']:
  if row['name']=='OFFICIAL_IL_BASE':
   raw=read(ROOT/'official_timing/formal/card00/TIMINGS.json')['rows'];expected=official['primary'];fp=official['steady_request_FLOPs']['mean']
  elif row['name']=='MAIN_GRAPH':
   raw=read(ROOT/'main_graph_timing_v2/formal/card00/K32_MAIN/TIMINGS.json')['rows'];expected=graph['primary'];fp=graph['steady_request_FLOPs']['mean']
  else:
   previous=original_by_name[row['name']];raw=read(S2/'timing_v2/formal/card00'/previous['route']/'TIMINGS.json')['rows'];expected=previous;fp=previous['FLOPs']['mean']
  values=np.asarray([r['end_to_end_ms'] for r in raw]);assert len(raw)==640
  assert row['P50_ms']==float(np.median(values)) and row['P95_ms']==float(np.quantile(values,.95))
  assert len({r['index'] for r in raw})==128 and {r['repetition'] for r in raw}==set(range(5))
  for key in ['peak_allocated_bytes','peak_reserved_bytes']:assert row[key]==expected[key]
  assert row['FLOPs_per_request']==fp
  for key,divisor in [('TFLOP_per_request',1e12),('PFLOP_per_request',1e15)]:assert row[key]==fp/divisor
  for key,source,divisor in [('allocated_GiB','peak_allocated_bytes',2**30),('reserved_GiB','peak_reserved_bytes',2**30),('allocated_GB','peak_allocated_bytes',1e9),('reserved_GB','peak_reserved_bytes',1e9)]:assert row[key]==row[source]/divisor
  for value in [row['P50_ms'],row['P95_ms']]:assert f'{value:,.3f}' in text
  for value in [row['allocated_GiB'],row['reserved_GiB']]:assert f'{value:,.4f}' in text
  assert f'{fp/1e12:,.6f}' in text and f'{fp/1e15:,.8f}' in text
  assert row['delta_official_P50_ms']==row['P50_ms']-data['models'][0]['P50_ms']
  assert row['delta_cached_Base_P50_ms']==row['P50_ms']-data['models'][1]['P50_ms']
 assert data['models'][-1]['delta_official_P50_ms']<=25
 # Verify source identities again, independently of the rendering process.
 for entry in protocol['entries'].values():
  for key in ['config','auxiliary','scorer']:
   if key in entry:check_ref(entry[key])
 for entry in protocol['historical_code']:check_ref(entry)
 assert not cost['overlapping_fill_allocations'] and cost['all_successful_jobs_exclusive_and_wrapped']
 assert cost['fill_never_counted_as_scientific_work']
 assert '9.125 GiB reserved' in text and '不能据此声称完整工作集' in text
 qa=dict(status='PASS_B21_S3_RAW_NUMBERS_FLOPS_SOURCES_PAGE_AND_PREVIOUS_PHASES_PRESERVED',time=stamp(),
  staged_report=ref(staged),source_gates=sources,DOM_tables=page.tables,embedded_figures=len(page.images),
  old_report_recoverable_byte_for_byte=True,stage1_report_and_FINAL_unchanged=True,stage2_FINAL_unchanged=True,
  memory_graph_private_pool_caveat_explicit=True,raw_metrics_and_units_independently_recalculated=True,
  no_fastest_card_selection=True,full_TEST_exact=True,all_scientific_weight_SHA_rechecked=True,
  no_measurement_fill=True,external_links_only_pinned_primary_source=True)
 save(ROOT/'acceptance/REPORT_QA_V1.json',qa)
 destination=W/'doc/work-output/1113-minimal_repair_workflow_cost_batch21/inference_cost.html'
 assert ref(destination)==snapshot['report_before_stage3']
 temporary=destination.with_name(destination.name+'.s3.'+uuid.uuid4().hex+'.tmp')
 with temporary.open('xb') as stream:stream.write(staged.read_bytes())
 os.replace(temporary,destination);assert ref(destination)['sha256']==ref(staged)['sha256']
 final=dict(status='PASS_B21_S3_PURE_OFFICIAL_BASE_EQUIVALENT_MAIN_AND_FULL_TEST_DELIVERED',time=stamp(),
  all_required_work_complete=True,report=ref(destination),report_QA=ref(ROOT/'acceptance/REPORT_QA_V1.json'),
  summary=ref(ROOT/'analysis/SUMMARY_V1.json'),costs=ref(ROOT/'analysis/POOL_COSTS_V1.json'),
  historical_second_stage_snapshot=snapshot['snapshot'],source_gates=sources,
  latency_target_met=True,stop_additional_optimization=True,main_weights_not_retrained=True,
  main_reference_not_retimed=True,full_TEST_scenes=12146,final_original_G_trajectories=60730,
  choices_and_final_trajectories_bitwise_equal=True,true_ePDMS_unchanged=full['original_ePDMS'],
  steady_graph_allocated_not_total_deployment_footprint=True,
  other_resource_release_dependencies_and_per_node_75pct_still_apply=True)
 save(ROOT/'acceptance/FINAL_DELIVERY_V1.json',final)
 index=B21/'resources/PHASE_DELIVERY_INDEX_V2.json';assert not index.exists()
 value=dict(status='PASS_B21_ALL_THREE_PHASES_DELIVERED',time=stamp(),
  stage1=ref(B21/'acceptance/FINAL_DELIVERY_V2.json'),stage2=ref(S2/'acceptance/FINAL_DELIVERY_V1.json'),
  stage2_original_report_snapshot=snapshot['snapshot'],stage3=ref(ROOT/'acceptance/FINAL_DELIVERY_V1.json'),
  combined_stage2_stage3_report=ref(destination),stage1_report_separate_and_unchanged=True,
  phase1_and_phase2_historical_acceptances_not_rewritten=True)
 temporary=index.with_name(index.name+'.'+uuid.uuid4().hex+'.tmp');temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');os.link(temporary,index);temporary.unlink()
 print('B21_S3_ALL_REQUIRED_SCIENCE_COSTS_AND_REPORT_DELIVERED',destination,flush=True)


if __name__=='__main__':main()
