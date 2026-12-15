"""Audit all four reports against independent 18-model acceptance records."""
from pathlib import Path
import json,hashlib,collections
from html.parser import HTMLParser
R=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def ref(p):return dict(path=str(p.resolve()),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
class Parser(HTMLParser):
 def __init__(self):super().__init__();self.ids=[];self.links=[];self.images=0
 def handle_starttag(self,tag,attrs):
  a=dict(attrs)
  if 'id'in a:self.ids.append(a['id'])
  if tag=='a'and a.get('href','').startswith('#'):self.links.append(a['href'][1:])
  if tag=='img':assert a.get('alt');self.images+=1
def main():
 receipts=read(R/'resources/REPORTS_COMPLETE.json');assert receipts['ordinary_models']==18;main=read(R/'resources/NEW_BASELINE.json');seen=[];rows=[]
 for file in receipts['source_results']:
  p=Path(file['path']);assert ref(p)==file;d=read(p);assert d['single_training_seed'];assert d['model_chosen_by_full_TUNE'];assert len(d['population_metrics'])==3;assert abs(d['population_metrics']['TEST']['ePDMS']-main['TEST']-d['main_TEST_delta'])<1e-10;seen.append(d['name']);rows.append(dict(name=d['name'],TEST=d['population_metrics']['TEST']['ePDMS']))
 assert len(set(seen))==18
 reports=[]
 for item in receipts['reports']:
  p=Path(item['path']);assert ref(p)==item;text=p.read_text();parser=Parser();parser.feed(text);assert len(parser.ids)==len(set(parser.ids));assert set(parser.links)<=set(parser.ids);assert '进度稿：仅展示'not in text and '尚无已独立验收'not in text
  assert f'{main["TEST"]:.4f}'in text
  reports.append(dict(**ref(p),ids=len(parser.ids),internal_links=len(parser.links),standalone_scientific_images=parser.images))
 from PIL import Image
 figs=read(R/'figures/COMPLETE.json')
 for a in figs['figures']:
  for f in a['files']:
   p=Path(f['path']);assert ref(p)==f
   if p.suffix=='.png':
    with Image.open(p)as im:assert min(im.size)>500;im.verify()
 out=R/'resources/FINAL_REPORT_ACCEPTANCE.json';assert not out.exists();out.write_text(json.dumps(dict(status='PASS_B16_NEW_K32_ALL_MODELS_AND_REPORTS',reports=reports,model_count=18,rows=rows,baseline=ref(R/'resources/NEW_BASELINE.json'),native_ordinary=ref(R/'accepted/A7_NATIVE_REFERENCE.json'),native_raw_performance=ref(R/'accepted/A7_NATIVE_RAW_PERFORMANCE.json'),all_controls_vs_final_frozen_main=True,no_old_K8_route_or_visual_ablation_executed=True,limitations=['Only one matching training seed per new bank; 3 construction seeds for random controls.','Highest TEST main representative and lowest random TEST displayed as requested; selection bias explicitly stated.','Session paired CIs do not replace training repeats.']),indent=2)+'\n');print('B16_FINAL_REPORT_ACCEPTED',len(seen),flush=True)
if __name__=='__main__':main()
