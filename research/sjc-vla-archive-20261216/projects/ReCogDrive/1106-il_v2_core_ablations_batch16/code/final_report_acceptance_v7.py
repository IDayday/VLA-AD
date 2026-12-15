"""Audit all four reports against independent 22-model acceptance records."""
from pathlib import Path
import json,hashlib,collections,base64
from html.parser import HTMLParser
R=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def ref(p):return dict(path=str(p.resolve()),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
class Parser(HTMLParser):
 def __init__(self):super().__init__();self.ids=[];self.links=[];self.images=0;self.png_hashes=[]
 def handle_starttag(self,tag,attrs):
  a=dict(attrs)
  if 'id'in a:self.ids.append(a['id'])
  if tag=='a'and a.get('href','').startswith('#'):self.links.append(a['href'][1:])
  if tag=='img':
   assert a.get('alt');self.images+=1;src=a.get('src','');assert src.startswith('data:image/png;base64,');self.png_hashes.append(hashlib.sha256(base64.b64decode(src.split(',',1)[1],validate=True)).hexdigest())
def main():
 receipts=read(R/'resources/REPORTS_COMPLETE_V7.json');assert receipts['ordinary_models']==22;main=read(R/'resources/NEW_BASELINE.json');seen=[];rows=[]
 graph=read(R/'resources/LIBRARY_TASK_GRAPH_EXTENDED_V2.json');assert sorted(m['dimension']for m in graph['models']if m['kind']=='A2_DIMENSION')==[4,8,12,16,24,96,192,384]
 for file in receipts['source_results']:
  p=Path(file['path']);assert ref(p)==file;d=read(p);assert d['single_training_seed'];assert d['model_chosen_by_full_TUNE'];assert len(d['population_metrics'])==3;assert abs(d['population_metrics']['TEST']['ePDMS']-main['TEST']-d['main_TEST_delta'])<1e-10;seen.append(d['name']);rows.append(dict(name=d['name'],TEST=d['population_metrics']['TEST']['ePDMS']))
 assert len(set(seen))==22
 native=read(R/'accepted/A7_OFFICIAL_NAV2_REFERENCE_V1.json');assert native['official_v2_weights_and_coefficients'] and native['zero_training_or_front_adaptation']
 identity=read(R/'resources/K8_PHYSICAL_AND_FEEDBACK_IDENTITY_V1.json');assert identity['all_arrays_byte_exact'] and identity['all_115434_scenes_checked'];assert len(identity['arrays'])==7 and all(x['byte_exact']for x in identity['arrays'])
 learned=read(R/'resources/K8_MODEL_IDENTITY_CLARIFICATION_V1.json');assert learned['old_A_tensor_sha256']!=learned['new_A_tensor_sha256'] and learned['frozen_source_hash_equal']
 interpretations=read(R/'resources/FINAL_INTERPRETATION_EVIDENCE_V1.json');assert interpretations['source_results']==receipts['source_results'];assert interpretations['high_dimension_values']['48']==main['TEST']
 from raw_cost_sections_v2 import NAMES
 for name in NAMES:assert read(R/'deployment_amended_v1'/name/'ACCEPTANCE.json')['status']=='PASS_AMENDED_RAW_E2E_AND_TRUE_EPDMS'
 expected_pngs={f['sha256']for figure in read(R/'figures_clear_v4/COMPLETE.json')['figures']for f in figure['files']if Path(f['path']).suffix=='.png'};embedded_pngs=set();reports=[]
 for item in receipts['reports']:
  p=Path(item['path']);assert ref(p)==item;text=p.read_text();parser=Parser();parser.feed(text);assert len(parser.ids)==len(set(parser.ids));assert set(parser.links)<=set(parser.ids);assert '进度稿：仅展示'not in text and '尚无已独立验收'not in text
  assert f'{main["TEST"]:.4f}'in text;assert '构库和权重不同'not in text
  if p.name=='frontend_ablations.html':assert 'frontend_findings'in parser.ids
  if p.name=='dimension_and_expert_count.html':assert {'dimension_findings','K_findings'}<=set(parser.ids)
  if p.name=='selection_ablations.html':assert 'selection_findings'in parser.ids
  if p.name=='ablation_summary.html':assert 'conclusion_findings'in parser.ids and f"{interpretations['high_dimension_TEST_span']:.4f}"in text
  if p.name=='selection_ablations.html':assert 'Nav2_10epochs' in text and f"{native['population_metrics']['TEST']['ePDMS']:.4f}" in text
  if p.name in ['dimension_and_expert_count.html','selection_ablations.html','ablation_summary.html']:assert 'rawcost' in parser.ids
  assert set(parser.png_hashes)<=expected_pngs;embedded_pngs.update(parser.png_hashes)
  reports.append(dict(**ref(p),ids=len(parser.ids),internal_links=len(parser.links),standalone_scientific_images=parser.images))
 assert embedded_pngs==expected_pngs
 from PIL import Image
 figs=read(R/'figures_clear_v4/COMPLETE.json');visual=read(R/'resources/CLEAR_FRONTEND_FIGURES_VISUAL_REVIEW_V1.json');assert visual['status']=='PASS_B16_CLEAR_FIGURES_ACTUAL_VISUAL_REVIEW';assert visual['figure_manifest']==ref(R/'figures_clear_v4/COMPLETE.json')
 for a in figs['figures']:
  for f in a['files']:
   p=Path(f['path']);assert ref(p)==f
   if p.suffix=='.png':
    with Image.open(p)as im:assert min(im.size)>500;im.verify()
 out=R/'resources/FINAL_REPORT_ACCEPTANCE_V7.json';assert not out.exists();out.write_text(json.dumps(dict(status='PASS_B16_NEW_K32_ALL_MODELS_AND_REPORTS',reports=reports,model_count=22,derived_interpretations=ref(R/'resources/FINAL_INTERPRETATION_EVIDENCE_V1.json'),K8_identity=ref(R/'resources/K8_PHYSICAL_AND_FEEDBACK_IDENTITY_V1.json'),rows=rows,baseline=ref(R/'resources/NEW_BASELINE.json'),native_ordinary=ref(R/'accepted/A7_OFFICIAL_NAV2_REFERENCE_V1.json'),native_raw_performance=ref(R/'deployment_amended_v1/OFFICIAL_NAV2_ACTUAL_K32/ACCEPTANCE.json'),all_controls_vs_final_frozen_main=True,no_old_K8_route_or_visual_ablation_executed=True,limitations=['Only one matching training seed per new bank; 3 construction seeds for random controls.','Highest TEST main representative and lowest random TEST displayed as requested; selection bias explicitly stated.','Session paired CIs do not replace training repeats.']),indent=2)+'\n');print('B16_FINAL_REPORT_ACCEPTED',len(seen),flush=True)
if __name__=='__main__':main()
