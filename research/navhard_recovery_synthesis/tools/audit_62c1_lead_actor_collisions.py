"""Geometric lead-vs-actor overlap screen, not a complete safety certificate."""
import json,math
from pathlib import Path
from shapely.geometry import box
from shapely import affinity
ROOT=Path(__file__).resolve().parents[1]

def polygon(actor):
 x,y,h=actor['center_xy_heading'];length,width,_=actor['length_width_height'];assert length>0 and width>0
 return affinity.translate(affinity.rotate(box(-length/2,-width/2,length/2,width/2),h,use_radians=True),xoff=x,yoff=y)

def main():
 base=ROOT/'operations/navhard_baseline_selection_20261125';source=base/'worldengine_62c1_controlled_lead_v3_20261125/results/worlds.json';w=json.loads(source.read_text());assert w['status']=='passed_component_diagnostic' and not w['test_data_used'];lead=w['lead_token'];report={'status':'completed_geometric_overlap_screen','test_data_used':False,'accepted_for_training':False,'source':str(source),'scope':'Lead bounding polygon vs each other actor at 10Hz; excludes ego (recorded separately), does not test actor pairs, continuous time, full traffic rules, map, or unseen objects. Frame overlaps are not fault attribution.','branches':{}}
 for mode,branch in w['branches'].items():
  hits=[]
  for frame in branch['world']:
   actor=next(a for a in frame['actors'] if a['track_token']==lead);lp=polygon(actor)
   for other in frame['actors']:
    if other['track_token']==lead:continue
    op=polygon(other)
    if lp.intersects(op):
     area=lp.intersection(op).area
     if area>1e-6:hits.append({'step':frame['step'],'other':other['track_token'],'kind':other['kind'],'source':other['source'],'overlap_area_m2':area})
  report['branches'][mode]={'overlap_count':len(hits),'instances':hits}
 dest=base/'worldengine_62c1_controlled_lead_v3_20261125/LEAD_ACTOR_COLLISIONS.json'
 with dest.open('x') as f:json.dump(report,f,indent=2);f.write('\n')
 print(json.dumps({k:{'count':v['overlap_count'],'first':v['instances'][:2]} for k,v in report['branches'].items()}))
if __name__=='__main__':main()
