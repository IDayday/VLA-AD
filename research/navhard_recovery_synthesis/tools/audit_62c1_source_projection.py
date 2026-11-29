"""Project one source annotation center onto original TRAIN front image."""
import hashlib,json,pickle,sys
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'repos/navsim'),str(ROOT/'repos/ChainFlow-VLA/nuplan-devkit')]
from navsim.visualization.camera import _transform_annotations_to_camera

def main():
    base=ROOT/'operations/navhard_baseline_selection_20261125';target=json.loads((base/'WORLDENGINE_62C1_T1P5_INPUT_TRIAGE.json').read_text())['candidates'][0]
    assert target['source_train_token']=='62c1b2b3e013541a' and target['decision_offset_s']==1.5
    frame=pickle.load(open(target['source_log_path'],'rb'))[target['decision_source_index']-1]
    actor=list(map(str,frame['anns']['track_tokens'])).index(target['track_token']);camera=frame['cams']['CAM_F0']
    box=_transform_annotations_to_camera(frame['anns']['gt_boxes'][actor:actor+1],camera['sensor2lidar_rotation'],camera['sensor2lidar_translation'])[0]
    xyz=box[:3];uv=camera['cam_intrinsic']@xyz;uv=uv[:2]/uv[2];assert xyz[2]>0 and np.isfinite(uv).all()
    image=Path('/mnt/navsim/trainval_sensor_blobs/trainval')/camera['data_path']
    with Image.open(image) as im:size=im.size
    out={'status':'source_annotation_center_projected','test_data_used':False,'accepted_for_training':False,'source_train_token':target['source_train_token'],'track_token':target['track_token'],'source_offset_s':1.0,'image_path':str(image),'image_sha256':hashlib.sha256(image.read_bytes()).hexdigest(),'image_size':size,'camera_xyz_m':xyz.tolist(),'pixel_xy':uv.tolist(),'scope':'Official NAVSIM annotation-to-camera transform and pinhole center only, with no distortion correction. No occlusion, full box, rendered asset, t1.5 image or training qualification.'}
    path=base/'WORLDENGINE_62C1_SOURCE_PROJECTION.json'
    with path.open('x') as f:json.dump(out,f,indent=2);f.write('\n')
    print(json.dumps(out))
if __name__=='__main__':main()
