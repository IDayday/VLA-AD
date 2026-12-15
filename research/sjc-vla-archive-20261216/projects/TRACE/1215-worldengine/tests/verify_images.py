from pathlib import Path
import numpy as np,json,pickle,sys
from PIL import Image
root=Path(sys.argv[1]); expected=json.loads((root/'complete.json').read_text());d=root/'openscene_format'
with next((d/'meta_datas').glob('*.pkl')).open('rb') as f:frames=pickle.load(f)
assert len(frames)==expected['frames']
cam_report={}
for c in expected['cameras']:
    files=[d/'sensor_blobs'/x['cams'][c]['data_path'] for x in frames]
    sizes=[];contrast=[]
    for file in files:
        with Image.open(file) as im:
            sizes.append(im.size)
            contrast.append(float(np.asarray(im).std()))
    assert len(set(sizes))==1 and min(contrast)>2 and len(set(contrast))>1
    cam_report[c]=dict(min_std=min(contrast),n=len(files),size=sizes[0])
stats=dict(cameras=cam_report,frames=len(frames),images=sum(v['n'] for v in cam_report.values()),seed=expected['seed'],steps=expected['plans'],device=expected['device'],elapsed=expected['elapsed'])
assert stats['images']==expected['images']==len(frames)*8
Path(f'receipts/frames-{root.name}.json').write_text(json.dumps(stats,indent=1))
print(stats['frames'],stats['images'])
