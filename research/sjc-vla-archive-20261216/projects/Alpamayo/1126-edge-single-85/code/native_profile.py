"""Choose a representative physical target rig using only static calibration fields."""
from hashlib import sha256
from pathlib import Path
import json
from zipfile import ZipFile

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
directory=ROOT.parent/'public/datasets/NuRec-26.01/all-usdzs'
paths=sorted(directory.glob('*.usdz'), key=lambda p:sha256(('edge85-native:'+p.stem).encode()).digest())[:12]
wanted=('camera_front_wide_120fov','camera_cross_left_120fov','camera_cross_right_120fov','camera_front_tele_30fov')
rows=[];vectors=[];rigs=[]
for p in paths:
    with ZipFile(p) as z:
        payload=z.read('rig_trajectories.json')
    calibrations=json.loads(payload)['camera_calibrations'].values()
    rect={c['logical_sensor_name']:dict(transform=c['T_sensor_rig'],**c['camera_model']['parameters']) for c in calibrations if c['logical_sensor_name'] in wanted}
    if set(rect)!=set(wanted):continue
    vec=[]; summary={}
    for name in wanted:
        c=rect[name];r=np.array(c['transform'])[:3,:3];axis=r[:,2]
        yaw=float(np.rad2deg(np.arctan2(axis[1],axis[0])));pitch=float(np.rad2deg(np.arcsin(axis[2])))
        w,h=c['resolution'];cx,cy=c['principal_point']
        summary[name]=[yaw,pitch,cx,cy]
        vec.extend([yaw/5,pitch/5,cx/w*20,cy/h*20])
    rows.append(dict(usdz=str(p),calibration_member_sha256=sha256(payload).hexdigest(),axes_and_centres=summary))
    vectors.append(vec);rigs.append(rect)
assert len(rows)>=3
x=np.array(vectors);index=int(np.linalg.norm(x-np.median(x,axis=0),axis=1).argmin())
(ROOT/'work/native-profile-audit.json').write_text(json.dumps(dict(sample=rows,chosen=index),indent=2))
(ROOT/'work/native-profile.json').write_text(json.dumps(dict(source=rows[index],cameras=rigs[index]),indent=2))
print(len(rows),'rigs',rows[index]['axes_and_centres'])
