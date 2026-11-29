"""Project official train annotation centers on matching original camera images."""
import json,pickle,sys
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'repos/navsim'),str(ROOT/'repos/ChainFlow-VLA/nuplan-devkit')]
from navsim.visualization.camera import _transform_annotations_to_camera
b=ROOT/'operations/navhard_baseline_selection_20261125/worldengine_ad6a_t2p5_visual_probe_20261125';w=json.loads((b/'derived_worlds.json').read_text());r=w['source_row'];assert r['source_train_token']=='ad6a857afa8c5f03' and not w['test_data_used'];raw=pickle.load(open(r['source_log_path'],'rb'));cur=r['source_current_index'];sensor=Path('/mnt/navsim/trainval_sensor_blobs/trainval');records=[]
for k in [10,15,20,25]:
 f=raw[cur+k//5];ids=list(map(str,f['anns']['track_tokens']))
 for tok in ('10e8da0123c75685','4d2515199eba5797','02061dd86f1b57be','5f8228405bcf51d0'):
  if tok not in ids:continue
  idx=ids.index(tok)
  for cam in ('CAM_F0','CAM_L0','CAM_R0','CAM_B0'):
   c=f['cams'][cam];p=sensor/c['data_path'];assert p.is_file();box=_transform_annotations_to_camera(f['anns']['gt_boxes'][idx:idx+1],c['sensor2lidar_rotation'],c['sensor2lidar_translation'])[0];xyz=box[:3]
   with Image.open(p) as im:size=im.size
   if xyz[2]<=0:continue
   uv=c['cam_intrinsic']@xyz;uv=uv[:2]/uv[2]
   if 0<=uv[0]<size[0] and 0<=uv[1]<size[1]:records.append({'step':k,'track_token':tok,'camera':cam,'pixel_xy':uv.tolist(),'depth_m':float(xyz[2]),'image':str(p),'image_size':size})
result={'status':'source_centers_projected','test_data_used':False,'accepted_for_training':False,'records':records,'scope':'Annotation-center pinhole transform; not box visibility, occlusion, rendered image alignment or proof of baked object.'};(b/'SOURCE_UNREPRESENTED_CENTERS.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(records))
