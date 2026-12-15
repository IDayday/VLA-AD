"""Render the actual three source cameras and two front-image transforms for the report."""
from pathlib import Path
import pickle
import json
import math
import numpy as np
from PIL import Image
from vision import panorama
from cohorts import TASK

out=TASK.parent/'doc/work-output'/TASK.name
rows=json.loads((TASK/'work/dev.json').read_text())
for c in rows:
    f=pickle.loads(Path(c['raw_path']).read_bytes())[c['frame_index']]
    if np.argmax(f['driving_command'])!=1 and f['ego_dynamic_state'][0]>2:
        break
order=['CAM_F0','CAM_L0','CAM_R0']
views=[f['cams'][k] for k in order]
images=[np.asarray(Image.open(Path(c['sensor_root'])/v['data_path']).convert('RGB')) for v in views]
wide=panorama(images,views)
front=Image.fromarray(images[0])
k=views[0]['cam_intrinsic']; w,h=front.size
cw=round(2*k[0,0]*math.tan(math.radians(15)));ch=round(cw*h/w)
x=round(k[0,2]-cw/2);y=round(k[1,2]-ch/2)
tele=front.crop((x,y,x+cw,y+ch))
def save(img,name):
    img.resize((480,270),Image.Resampling.LANCZOS).save(out/(name+'.jpg'),quality=86)
for img,n in [(front,'front'),(tele,'tele'),(Image.fromarray(wide),'wide')]:
    save(img,n)
(TASK/'work/camera_example.json').write_text(json.dumps(dict(token=c['token'],log=c['log_name'],frame=c['frame_index'],crop=[x,y,cw,ch])))
