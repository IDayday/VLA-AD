"""Audit threshold implications; do not modify bundled model classification."""
import hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];p=ROOT/'data/streetworld/nuscenes/0071.npz';prior=json.loads((ROOT/'operations/streetworld_asset_calibration_20261125/RAW_SCENE_MATCH.json').read_text());assert prior['status']=='source_scene_annotation_alignment_inspected' and prior['time_aligned_annotation_count']==827 and prior['time_aligned_xyz_error_m_max']==0
h=hashlib.sha256()
with p.open('rb') as f:
 for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
assert h.hexdigest()=='b7d84424a674db4994805d1d025e68dd0b0278839ee31b40a5575879ffdbf415'
with np.load(p,allow_pickle=False) as a:boxes=json.loads(a['bounding_box'].tobytes());scene=json.loads(a['scene'].tobytes())
start,end=scene['timestamp_range'];records=[]
for tok,v in boxes.items():
 t=sorted(int(k) for k in v['local2world'] if start<=int(k)<=end)
 if len(t)<=1:continue
 xyz=np.asarray([np.asarray(v['local2world'][str(k)]).reshape(4,4)[:3,3] for k in t]);speed=float(np.mean(np.linalg.norm(np.diff(xyz,axis=0),axis=1)/(np.diff(t)*1e-6)));native=speed/10;nonrigid=v['type'] in ('pedestrian','cyclist','nonrigid');records.append({'token':tok,'type':v['type'],'mean_speed_mps_if_microsecond':speed,'native_code_speed':native,'native_dynamic':bool(native>.01 or nonrigid),'dynamic_if_one_us_scaling_only':bool(speed>.01 or nonrigid)})
changes=[r for r in records if r['native_dynamic']!=r['dynamic_if_one_us_scaling_only']];out={'status':'unit_and_classifier_implication_audited','accepted_for_training':False,'archive_sha256':h.hexdigest(),'matched_source_annotation_clock_evidence':str((ROOT/'operations/streetworld_asset_calibration_20261125/RAW_SCENE_MATCH.json').resolve()),'native_divisor_seconds_per_timestamp_unit':1e-5,'nuScenes_microseconds_seconds_per_unit':1e-6,'native_dynamic_count':sum(r['native_dynamic'] for r in records),'counterfactual_dynamic_count':sum(r['dynamic_if_one_us_scaling_only'] for r in records),'classification_differences':changes,'scope':'Native divisor is ten times the matched source microsecond, making native computed speed 0.1 times m/s. This may be an intentional classification threshold convention. Do not alter it: model-state bundle is ordered/constructed using native classification and has only 21 entries; changing only this divisor would misalign/truncate objects. No conclusion about simulation clock or actual asset motion.'};q=ROOT/'operations/streetworld_asset_calibration_20261125/SPEED_CONVENTION_AUDIT.json';q.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps({k:v for k,v in out.items() if k!='classification_differences'},indent=2));print('classification_changes',len(changes))
