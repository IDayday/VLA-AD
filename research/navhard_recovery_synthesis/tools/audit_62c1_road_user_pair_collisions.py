"""Pairwise sampled road-user overlaps in diagnostic synthetic worlds."""
import collections,json
from itertools import combinations
from pathlib import Path
from shapely.geometry import box
from shapely import affinity
ROOT=Path(__file__).resolve().parents[1]

def polygon(a):
 x,y,h=a['center_xy_heading'];l,w,_=a['length_width_height'];assert l>0 and w>0
 return affinity.translate(affinity.rotate(box(-l/2,-w/2,l/2,w/2),h,use_radians=True),xoff=x,yoff=y)

def scan(frames):
 out=[]
 for f in frames:
  agents=[a for a in f['actors'] if a['kind'] in ('VEHICLE','PEDESTRIAN','BICYCLE')];polys=[polygon(a) for a in agents]
  for i,j in combinations(range(len(agents)),2):
   if not polys[i].intersects(polys[j]):continue
   area=polys[i].intersection(polys[j]).area
   if area>1e-6:out.append({'step':f['step'],'a':agents[i]['track_token'],'a_kind':agents[i]['kind'],'b':agents[j]['track_token'],'b_kind':agents[j]['kind'],'overlap_area_m2':area})
 return {'instances':out,'count':len(out),'distinct_pairs':len({tuple(sorted((a['a'],a['b']))) for a in out})}

def main():
 b=ROOT/'operations/navhard_baseline_selection_20261125';w=json.loads((b/'worldengine_62c1_controlled_lead_v3_20261125/results/worlds.json').read_text());t=json.loads((b/'worldengine_62c1_controlled_t2p5_teacher_20261125/results/teacher_world.json').read_text());assert w['status']=='passed_component_diagnostic' and not w['test_data_used'] and t[0]['step']==25 and t[-1]['step']==65
 sources={'native_prefix':w['branches']['native']['world'][:26], 'controlled_prefix':w['branches']['lead_smooth_brake']['world'][:26], 'controlled_t2p5_teacher_future':t};reports={name:scan(frames) for name,frames in sources.items()};out={'status':'completed_sampled_overlap_audit','test_data_used':False,'accepted_for_training':False,'scope':'All pairwise logged/simulated vehicles, pedestrians and bicycles at sampled 10Hz frames only. Does not test unannotated actors, static obstacles, ego (separate teacher gate), between-frame collisions, rules or image fidelity; not safety certification.','reports':reports};path=b/'WORLDENGINE_62C1_PAIRWISE_ROAD_USER_AUDIT.json'
 with path.open('x') as f:json.dump(out,f,indent=2);f.write('\n')
 print(json.dumps({k:{'count':v['count'],'distinct_pairs':v['distinct_pairs'],'first':v['instances'][:2]} for k,v in reports.items()}))
if __name__=='__main__':main()
