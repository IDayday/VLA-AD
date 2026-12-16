"""SGDrive student sees one current CAM_FRONT, ego kinematics and route command only."""
from collections import deque
from pathlib import Path
from types import SimpleNamespace as NS
import socket, sys, json
import numpy as np
from PIL import Image
import torch
from run import classes, model, predict, D

Agent, Builder = classes()
import navsim.agents.sgdrive.sgdrive_features as feats
from navsim.agents.sgdrive.utils import internvl_preprocess as iv

def image_tensor(rgb):
    image=Image.fromarray(rgb)
    patches=iv.dynamic_preprocess(image,image_size=448,use_thumbnail=True,max_num=4)
    t=iv.build_transform(input_size=448)
    return torch.stack([t(p) for p in patches])

class History:
    def __init__(self):
        self.frames=deque(maxlen=7)
        self.colors=deque(maxlen=7)
        self.count=0

    def push(self, header, rgb):
        timestamp, pose, v, acc, steer, command, wheelbase=header['ego']
        if timestamp!=self.count*.25 or command not in (0,1,2) or wheelbase<=0:
            raise ValueError('unexpected simulator clock, command or wheelbase')
        if not np.isfinite([*pose,v,acc,steer,wheelbase]).all():raise ValueError('invalid state')
        nav=np.eye(4,dtype=np.float32)[(2,0,1)[command]]
        frame=NS(timestamp=timestamp,pose=np.asarray(pose),ego_velocity=np.array([v,0.]),
                 ego_acceleration=np.array([acc,-v*v*np.tan(steer)/wheelbase]),
                 driving_command=nav, camera=NS(cam_f0=NS(image=image_tensor(rgb).bfloat16())))
        self.frames.append(frame)
        self.colors.append(rgb.copy())
        self.count+=1
        chosen=[self.frames[max(0,len(self.frames)-1-age)] for age in (6,4,2,0)]
        c,s=np.cos(pose[2]),np.sin(pose[2])
        statuses=[]
        for obs in chosen:
            x,y,a=obs.pose-frame.pose
            statuses.append(NS(ego_pose=np.array([c*x+s*y,-s*x+c*y,np.arctan2(np.sin(a),np.cos(a))]),
                               ego_velocity=obs.ego_velocity, ego_acceleration=obs.ego_acceleration,
                               driving_command=obs.driving_command))
        return NS(cameras=[f.camera for f in chosen],ego_statuses=statuses), [f.timestamp for f in chosen]

def check():
    import io
    from navsim.agents.sgdrive.utils.utils import get_navigation_command
    inv=json.loads(Path('inventory.json').read_text())
    info={}
    for domain,h,w in inv['dims']:
        image=np.random.default_rng(42).integers(0,256,(h,w,3),dtype=np.uint8)
        b=io.BytesIO();Image.fromarray(image).save(b,format='PNG');b.seek(0)
        pv=image_tensor(image)
        assert torch.equal(pv,iv.load_image(b,max_num=4))
        info[domain]=list(pv.shape)
    hist=History();log=[]
    for t in range(8):
        x,ts=hist.push({'ego':[t*.25,[t*2.,0.,0.],8.,0.,0.,t%3,2.7]},image)
        assert ts==[max(0,t-a)*.25 for a in (6,4,2,0)]
        # Real offline status encoder, no LM or mock inference.
        features=Builder(cache_hidden_state=False).compute_features(x)
        assert features['status_feature'].shape==(8,)
        assert get_navigation_command(features['high_command_one_hot'])==['turn right','turn left','go straight'][t%3]
        assert features['history_trajectory'][:,0].tolist()==[(k-ts[-1])*8. for k in ts]
        log.append(ts)
    print('CPU observations passed',info,log)
    Path('student_check.json').write_text(json.dumps(dict(patch_shapes=info,history=log,fixture='synthetic RGB and straight odometry, full official image preprocessing and status encoding, no planner forward'),indent=2)+'\n')

@torch.inference_mode()
def serve(fd,stage):
    torch.cuda.set_device(0);torch.manual_seed(42)
    planner=model(Agent,stage)
    from compat_live import Live
    selector=Live(1)
    stream=torch.Generator(device='cuda').manual_seed(42)

    builder=Builder(cache_hidden_state=True,model_type='internvl_wm',checkpoint_path=str(D/'weights/stage1'),device='cuda:0',cache_mode=True)
    old=feats.load_image
    feats.load_image=lambda x,max_num:x if torch.is_tensor(x) else old(x,max_num=max_num)
    with socket.socket(fileno=fd) as sock, sock.makefile('rb') as f:
        sock.sendall(b'READY\n')
        for line in f:
            msg=json.loads(line)
            if msg.get('reset'):
                hist=History()
                selector.reset()
                rng=torch.Generator(device='cuda').manual_seed(42)
                sock.sendall(b'OK\n')
                continue
            buf=f.read(int(np.prod(msg['shape'])))
            rgb=np.frombuffer(buf,dtype=np.uint8).reshape(msg['shape'])
            x,times=hist.push(msg,rgb)
            frames=[hist.colors[max(0,len(hist.colors)-1-age)] for age in (6,4,2,0)]
            selector.send(frames,[int(t*1000000) for t in times])
            d=builder.compute_features(x)
            d.pop('last_hidden_state',None)
            features={k:(v.bfloat16() if k.endswith('hidden_state') else v).unsqueeze(0).cuda().float() for k,v in d.items()}
            n=torch.randn((1,8,3),generator=rng,device='cuda')
            offset=10000000*hist.count
            stream.set_offset(offset)
            torch.cuda.set_rng_state(stream.get_state())
            raw=predict(planner,features,n)
            e=torch.cat([features['status_feature'],features['history_trajectory'].flatten(1)],1).float()
            pred=selector.pick(features,raw)

            if tuple(pred.shape)!=(1,8,3) or not torch.isfinite(pred).all():raise ValueError('bad planner output')
            response={'offset':offset,'raw_plan':raw[0].float().cpu().tolist(),'trajectory':pred[0].float().cpu().tolist(),'history':times}
            sock.sendall((json.dumps(response,allow_nan=False)+'\n').encode())

if __name__=='__main__':
    if sys.argv[1]=='check':check()
    else:serve(int(sys.argv[1]),sys.argv[2])
