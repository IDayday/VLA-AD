"""Inspect SHA-pinned StreetWorld archive metadata without loading opaque model data."""
import collections,hashlib,json,zipfile
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];p=ROOT/'data/streetworld/nuscenes/0071.npz';expected='b7d84424a674db4994805d1d025e68dd0b0278839ee31b40a5575879ffdbf415'
h=hashlib.sha256()
with p.open('rb') as f:
 for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
assert h.hexdigest()==expected
with zipfile.ZipFile(p) as z:
 members=[{'name':v.filename,'bytes':v.file_size,'compressed_bytes':v.compress_size} for v in z.infolist()]
with np.load(p,allow_pickle=False) as a:
 version=int(a['format_version'].item());assert version==1
 def get(name):return json.loads(a[name].tobytes().decode('utf-8'))
 scene=get('scene');cams=get('camera');ego=get('ego_pose');boxes=get('bounding_box');offset=get('object_offset')
assert scene['dataset']=='nuscenes'; archive_scene_name=str(scene['scene_name'])
t=sorted(int(k) for k in ego); box_types=collections.Counter(str(v['type']) for v in boxes.values());views=sorted(cams);assert len(t)>1 and all(v>u for u,v in zip(t,t[1:]));d=np.diff(t)
result={'status':'official_asset_metadata_only_inspected','navhard_test_data_used':False,'accepted_for_training':False,'archive_sha256':expected,'archive_members':members,'format_version':version,'scene':scene,'camera_views':views,'ego_pose_count':len(t),'ego_first_last_timestamp':[t[0],t[-1]],'ego_interval_min_median_max':[float(np.min(d)),float(np.median(d)),float(np.max(d))],'box_count':len(boxes),'box_types':dict(box_types),'offset_count':len(offset),'scope':'Reads no object/background/skymap checkpoint. Scene numbering is not proof of source match, timestamp unit, causality, identity, quality, train/test split, or renderer compatibility.'};out=ROOT/'operations/streetworld_asset_calibration_20261125/ASSET_METADATA_INSPECTION.json';out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='archive_members'}))
