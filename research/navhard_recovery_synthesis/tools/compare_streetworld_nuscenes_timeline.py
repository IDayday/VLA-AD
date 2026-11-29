"""Compare official scene 0071 actor IDs, clocks and XY to public source labels."""
import json,hashlib,collections
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];NPZ=ROOT/'data/streetworld/nuscenes/0071.npz';SRC=Path('/mnt/project/datasets/nuscenes-v1.0-trainval/v1.0-trainval');out=ROOT/'operations/streetworld_asset_calibration_20261125/RAW_SCENE_MATCH.json'
h=hashlib.sha256()
with NPZ.open('rb') as f:
 for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
assert h.hexdigest()=='b7d84424a674db4994805d1d025e68dd0b0278839ee31b40a5575879ffdbf415'
with np.load(NPZ,allow_pickle=False) as a:
 scene=json.loads(a['scene'].tobytes());boxes=json.loads(a['bounding_box'].tobytes())
assert scene['dataset']=='nuscenes' and scene['scene_name']=='0071';raw_scene=next(r for r in json.loads((SRC/'scene.json').read_text()) if r['name']=='scene-0071');samples=json.loads((SRC/'sample.json').read_text());scene_samples={};tok=raw_scene['first_sample_token'];sample_map={v['token']:v for v in samples}
while tok:
 v=sample_map[tok];assert v['scene_token']==raw_scene['token'];scene_samples[tok]=v;tok=v['next']
assert len(scene_samples)==raw_scene['nbr_samples'];annotations=[]
with (SRC/'sample_annotation.json').open() as f:
 rec=[]
 for line in f:
  t=line.strip()
  if not rec:
   if t=='{':rec=[line]
  elif t in ('},','}'):
   rec.append('}');v=json.loads(''.join(rec));rec=[]
   if v['sample_token'] in scene_samples and v['instance_token'] in boxes:annotations.append(v)
  else:rec.append(line)
 assert not rec
records=[]; offsets=[]
for a in annotations:
 box=boxes[a['instance_token']];traj=box['local2world'];ts=np.asarray([int(k) for k in traj]);xyz=np.asarray([np.asarray(v).reshape(4,4)[:3,3] for v in traj.values()]);pos=np.asarray(a['translation']);spatial=np.linalg.norm(xyz[:,:2]-pos[:2],axis=1);motion=float(np.linalg.norm(np.ptp(xyz[:,:2],axis=0)));i=int(spatial.argmin());unique=bool(np.count_nonzero(np.isclose(spatial,spatial[i],rtol=0,atol=1e-10))==1);dt=int(scene_samples[a['sample_token']]['timestamp'])-int(ts[i]);z={'instance_token':a['instance_token'],'type':box['type'],'raw_timestamp_us':int(scene_samples[a['sample_token']]['timestamp']),'archive_rel_timestamp':int(ts[i]),'nearest_xy_error_m':float(spatial[i]),'track_xy_extent_m':motion,'candidate_offset_us':dt,'unique_nearest_xy':unique};records.append(z)
 if motion>2 and spatial[i]<.25 and unique:offsets.append(dt)
assert offsets,'No moving-object evidence for timestamp offset';offset=float(np.median(offsets));cons=[v for v in records if v['track_xy_extent_m']>2 and v['nearest_xy_error_m']<.25 and v['unique_nearest_xy']];delta=np.asarray([v['candidate_offset_us']-offset for v in cons]);time_matches=[]
for a in annotations:
 target=int(round(scene_samples[a['sample_token']]['timestamp']-offset));trajectory=boxes[a['instance_token']]['local2world'];assert str(target) in trajectory
 frame=np.asarray(trajectory[str(target)]).reshape(4,4);pos=np.asarray(a['translation']);time_matches.append({'instance_token':a['instance_token'],'archive_timestamp':target,'source_timestamp_us':int(scene_samples[a['sample_token']]['timestamp']),'xyz_error_m':float(np.linalg.norm(frame[:3,3]-pos))})
result={'status':'source_scene_annotation_alignment_inspected','navhard_test_data_used':False,'accepted_for_training':False,'source_scene_token':raw_scene['token'],'source_scene_sample_count':len(scene_samples),'archive_bbox_count':len(boxes),'matched_source_annotation_count':len(records),'matched_instance_count':len({v['instance_token'] for v in records}),'motion_matched_count':len(cons),'median_absolute_timestamp_offset_us':offset,'relative_offset_error_us_quantiles':np.quantile(abs(delta),[0,.5,.9,1]).tolist(),'nearest_xy_error_m_quantiles':np.quantile([v['nearest_xy_error_m'] for v in records],[0,.5,.9,1]).tolist(),'time_aligned_annotation_count':len(time_matches),'time_aligned_xyz_error_m_max':max(v['xyz_error_m'] for v in time_matches),'time_aligned_records':time_matches,'records':records,'scope':'Coordinate XY nearest match and sampled nuScenes annotation timestamps, not verification of unseen frames/cameras/assets, renderer fidelity, training suitability, nor identity inside serialized object states.'};out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ('records','time_aligned_records')}))
