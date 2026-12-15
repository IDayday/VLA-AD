"""One-scene raw-vs-cached numerical trace; no weights or choices modified."""
from b13_common import *


def main():
    from b13_deployment import setup
    setup('light_numerical_trace');import numpy as np,torch
    from b13_deployment_runtime import Runtime,payload
    from b13_v1_core import Data
    from b8s2_model_v1 import KEYS,proxy
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    base=ROOT/'stage3_selector_control';p=read(base/'deployment_v1/PROTOCOL.json');entry=p['entries'][0]
    case=next(c for c in p['cases'] if c['index']==113990);cfg=read(entry['config']['path'])
    runtime=Runtime(entry);data=Data(cfg);reference=data.batch([case['index']])
    result=runtime.run(payload(case),'serial',keep=True);actual=runtime.last
    pred=read(Path(cfg['workflow_root'])/'predictions'/cfg['name']/'formal/COMPLETE.json');saved=np.load(pred['result']['path'])
    j=np.flatnonzero(saved['indices']==case['index'])[0];plan=torch.tensor(saved['trajectories'][j:j+1],device='cuda')
    s8=W/'1028-drivor_trajectory_selection_batch8/stage2'
    cached_scene=torch.tensor(np.array(np.load(s8/'cache/native_scene_v1/scene.npy',mmap_mode='r')[case['index']:case['index']+1,:16]),device='cuda')
    cached_ego=torch.tensor(np.array(np.load(s8/'cache/native_scene_v1/ego.npy',mmap_mode='r')[case['index']:case['index']+1]),device='cuda')
    evidence=dict(time=stamp(),index=case['index'],raw_choice=result['choice'],delta_error=float(abs(actual['delta']-reference['delta']).max()),
        mask_differences=int((actual['mask']!=reference['mask']).sum()),scene_error=float(abs(actual['scene'].cuda()-cached_scene).max()),
        ego_error=float(abs(actual['ego'].cuda()-cached_ego).max()),scores=[])
    with torch.no_grad():
        qcache=runtime.parts['position'](plan.flatten(-2));qraw=actual['q'].cuda()
        e={k:v.cuda() for k,v in reference.items() if k in ['z','mask','aux','delta','probe']}
        qfresh=runtime.parts['position'](runtime.model(e)['trajectory'].flatten(-2))
        doubled={k:torch.cat([v,v],0) for k,v in e.items()};qdoubled=runtime.parts['position'](runtime.model(doubled)['trajectory'].flatten(-2))[:1]
        evidence.update(q_raw_vs_cached=float(abs(qraw-qcache).max()),q_fresh_vs_cached=float(abs(qfresh-qcache).max()),q_double_vs_cached=float(abs(qdoubled-qcache).max()))
        for label,q,scene,ego in [('cached',qcache,cached_scene,cached_ego),('raw',qraw,actual['scene'].cuda(),actual['ego'].cuda()),('double_cached_scene',qdoubled,cached_scene,cached_ego),('raw_cached_scene',qraw,cached_scene,cached_ego)]:
            for batch in [1,128]:
                h=runtime.parts['attention'](q.repeat(batch,1,1),scene.repeat(batch,1,1))+ego.repeat(batch,1,1)
                logits=torch.stack([runtime.parts['heads'][k](h).squeeze(-1) for k in KEYS],-1)
                scores=proxy(logits)[0].cpu().numpy();evidence['scores'].append(dict(label=label,batch=batch,choice=int(scores.argmax()),values=scores.tolist()))
    atomic(base/'deployment_v1/LIGHT_NUMERICAL_TRACE.json',evidence,True)
    print('LIGHT_NUMERICAL_TRACE',json.dumps(evidence),flush=True)


if __name__=='__main__':main()
