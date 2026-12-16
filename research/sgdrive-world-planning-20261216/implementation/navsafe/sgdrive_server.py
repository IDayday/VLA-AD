"""One persistent SGDrive model per isolated NavSafe episode."""
import contextlib, sys, traceback, json
from types import SimpleNamespace as NS
from pathlib import Path
import numpy as np
from functools import lru_cache
with contextlib.redirect_stdout(sys.stderr):
    from run import classes,model,predict,D,torch

def load_backend(stage):
    Agent,Builder=classes()
    agent=model(Agent,stage)
    builder=Builder(cache_hidden_state=True,model_type='internvl_wm',
                    checkpoint_path=str(D/'weights/stage1'),device='cuda:0',cache_mode=True)
    return agent,builder

def prepare(req):
    if set(req)!= {'frames','statuses','history_ids','pad'}:
        raise ValueError('Unexpected payload keys')
    ids=req['history_ids']
    if len(ids)!=4 or len(req['frames'])!=4 or len(req['statuses'])!=4:
        raise ValueError('Expected exactly four observations')
    if sorted(ids)!=ids or req['pad']!=4-len(set(ids)):
        raise ValueError('Unordered or inconsistent history')
    ego=[];cams=[]
    for status,path,i in zip(req['statuses'],req['frames'],ids):
        p=Path(path)
        if not p.resolve().is_relative_to(D/'navsafe'/'frames') or p.name!=f'{i}.png':
            raise ValueError('Unexpected frame path')
        if set(status)!= {'ego_pose','ego_velocity','ego_acceleration','driving_command'}:
            raise ValueError('Unexpected status keys')
        ego.append(NS(**{k:np.asarray(v,dtype=np.float32) for k,v in status.items()}))
        cams.append(NS(cam_f0=NS(image=str(p))))
    return NS(ego_statuses=ego,cameras=cams)

@torch.inference_mode()
def infer(req,agent,builder):
    inp=prepare(req)
    # Same single seed for both policies. One frame-indexed stream, independent
    # of dispatch order and without scene identifiers. No candidate selection.
    seed=int(req['history_ids'][-1])
    torch.manual_seed(seed)
    d=builder.compute_features(inp)
    d.pop('last_hidden_state',None)
    tensors={k:(v.bfloat16() if k.endswith('hidden_state') else v).unsqueeze(0).cuda().float()
             for k,v in d.items()}
    noise=torch.randn((1,8,3),device='cuda',generator=torch.Generator(device='cuda').manual_seed(seed))
    plan=predict(agent,tensors,noise)
    if plan.shape!=(1,8,3) or not torch.isfinite(plan).all():
        raise ValueError('Invalid trajectory')
    return {'trajectory':plan[0].float().cpu().tolist()}

def main(stage):
    if stage not in ('il','rl'):raise ValueError(stage)
    with contextlib.redirect_stdout(sys.stderr):
        if torch.cuda.device_count()!=1:raise RuntimeError('Expected a single leased GPU')
        torch.cuda.set_device(0)
        torch.manual_seed(0)
        agent,builder=load_backend(stage)
        import navsim.agents.sgdrive.sgdrive_features as feats
        feats.load_image=lru_cache(maxsize=4)(feats.load_image)
    print('READY',flush=True)
    for line in sys.stdin:
        try:
            with contextlib.redirect_stdout(sys.stderr):
                req=json.loads(line)
                if req['history_ids'][-1]==0:feats.load_image.cache_clear()
                result=infer(req,agent,builder)
        except Exception as exc:
            result={'error':str(exc),'traceback':traceback.format_exc()}
        print(json.dumps(result,allow_nan=False),flush=True)
if __name__=='__main__':main(sys.argv[1])
