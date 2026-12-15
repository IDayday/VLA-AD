import argparse
from base import *
import numpy as np
from PIL import Image
from criteria import evaluate
from jobs import submit

def inspect(t):
    path=WORK3/'evidence'/t
    e=read(path/'ready.json')
    dest=path/'overview.jpg'
    if not dest.exists():
        canvas=Image.new('RGB',(1440,4*291))
        for i in range(4):
            with Image.open(Path(e['image_dir'])/f'camera-{i}.jpg') as im:
                canvas.paste(im.resize((1440,291)),(0,i*291))
        with atomic(dest) as tmp: canvas.save(tmp,format='JPEG',quality=90)
    print(t,e['reasoning'],'navigation',e['input']['navigation'],'hist speed',np.round(np.array(e['ego_velocity'])[::5,:2],2).tolist())
    for s,v in e['trajectories'].items():
        m=v['metrics'];ref=v['submitted_reference_metrics'];pts=np.array(v['simulated_poses'])[::10]
        print(s,'PDMS/NC/DAC/TTC/EP',[round(m[k],3) for k in ('score','no_at_fault_collisions','drivable_area_compliance','time_to_collision_within_bound','ego_progress')],
              'direct reference',ref,'first events',v['simulated_events'],'sim poses@1s',pts[:,:2].round(2).tolist())
    for n,v in e['training_references'].items():print('training reference',n,v['metrics'],np.array(v['poses'])[::10,:2].round(2).tolist())
    print('camera+trajectory',dest,path/'trajectory-worst.png')
    hist=read(WORK3/'history.json').get(t)
    if hist:
        print('existing',hist['label'],hist['review_path'],'confirmed passing',[(o['path'],o['style']['token_delta']) for o in hist['options'] if o['accepted']])
if __name__=='__main__':
    for t in sys.argv[1:]:inspect(t)
