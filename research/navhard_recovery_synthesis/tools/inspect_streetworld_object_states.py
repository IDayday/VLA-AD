"""Safely inspect public, SHA-verified StreetWorld object tensors on CPU."""
import hashlib,io,json,sys
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'repos/StreetWorld-inspection/submodules/st-renderer/src'));from st_renderer.metadata import load_scene_metadata
p=ROOT/'data/streetworld/nuscenes/0071.npz';h=hashlib.sha256()
with p.open('rb') as f:
 for v in iter(lambda:f.read(4*1024*1024),b''):h.update(v)
assert h.hexdigest()=='b7d84424a674db4994805d1d025e68dd0b0278839ee31b40a5575879ffdbf415';meta=load_scene_metadata(p)
with np.load(p,allow_pickle=False) as a:data=a['objects'].tobytes()
with torch.serialization.safe_globals([np.core.multiarray.scalar,np.dtype,type(np.dtype('float64')),type(np.dtype('float32')),type(np.dtype('int64'))]):states=torch.load(io.BytesIO(data),map_location='cpu',weights_only=True)
rigid=[(k,v) for k,v in meta.bounding_boxes.items() if v.object_type=='rigid'];nonrigid=[(k,v) for k,v in meta.bounding_boxes.items() if v.object_type=='nonrigid'];order=rigid+nonrigid;assert len(states)==len(order)
records=[]
for i,((token,box),state) in enumerate(zip(order,states)):
 assert len(state) in (12,16) and isinstance(state[0],torch.Tensor)
 tensors=[x for x in state if isinstance(x,torch.Tensor)];records.append({'state_index':i,'expected_metadata_token':token,'metadata_type':box.detail_type,'metadata_track_frames':len(box),'tuple_length':len(state),'gaussian_count':int(state[0].shape[0]),'all_tensor_values_finite':all(bool(torch.isfinite(x).all()) for x in tensors),'scope':'order implied by loader; serialized tuple does not independently attest identity'})
out={'status':'safe_object_state_count_checked','archive_sha256':h.hexdigest(),'navhard_test_data_used':False,'accepted_for_training':False,'dynamic_actor_count':len(order),'rigid_count':len(rigid),'nonrigid_count':len(nonrigid),'object_state_count':len(states),'all_finite':all(x['all_tensor_values_finite'] for x in records),'records':records,'scope':'weights_only=True with minimal numpy dtype/scalar safe globals. Count and storage order only; does not establish per-object identity, visual quality, physics, causality, or test split.'};q=ROOT/'operations/streetworld_asset_calibration_20261125/OBJECT_STATE_INSPECTION.json';q.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k!='records'}))
