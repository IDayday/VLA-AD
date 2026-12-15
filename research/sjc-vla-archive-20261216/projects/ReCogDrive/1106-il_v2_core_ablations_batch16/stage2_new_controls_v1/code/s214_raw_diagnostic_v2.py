"""One original-image diagnostic; never used as a latency measurement."""
from s215_common_v1 import *
import inspect,textwrap

if __name__=='__main__':
    sys.path.insert(0,str(B16/'code'))
    import deployment_amended_v1 as old
    old.setup_paths()
    import deployment_nav2_runtime_v1 as runtime
    import numpy as np,torch
    import b13_deployment as kernel
    kernel.setup('S214_raw_material_diagnostic')
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    source=textwrap.dedent(inspect.getsource(runtime.Runtime.run))
    line=next(l for l in source.splitlines() if 'nc,dac,ttc,ep,ddc,hc=' in l)
    source=source.replace(line,line[:len(line)-len(line.lstrip())]+'from native_nav2_common_v1 import official_proxy; scores=official_proxy(logits)')
    source=source.replace('if keep:self.last=dict(', 'if keep:self.last=dict(actual_plans=actual_plans.detach().cpu(),')
    namespace=dict(runtime.__dict__);exec(source,namespace);runtime.Runtime.run=namespace['run']
    path=ROOT/'random_raw_cost_v1/S214_FIRST_RANDOM_NATIVE/PROTOCOL.json';protocol=read(path)
    entry=protocol['entries'][0];cfg=read(entry['config']['path']);model=runtime.Runtime(entry)
    i=103660;case=next(r for r in protocol['cases'] if r['index']==i)
    row=model.run(runtime.payload(case),'fast',keep=True);actual=model.last
    fb=read(cfg['feedback']);plans=np.load(fb['arrays']['trajectories'],mmap_mode='r')[i,:,0]
    context=read(ROOT/'S214_native_random/context/COMPLETE.json')
    scene=np.load(context['scene'],mmap_mode='r')[i];ego=np.load(context['ego'],mmap_mode='r')[i]
    score=next(r for r in read(ROOT/'S214_native_random/C2026110881/formal/COMPLETE.json')['rows'] if r['population']=='TEST')
    z=np.load(score['result']['path']);j=int(np.flatnonzero(z['indices']==i)[0])
    own=actual['actual_plans'].numpy();delta=np.load(fb['arrays']['delta'],mmap_mode='r')[i]
    result=dict(status='S214_RAW_MATERIAL_DIAGNOSTIC',index=i,choice=row['choice'],reference_choice=int(z['choice'][j]),
        candidate_trajectory_max_error_by_candidate=abs(own-plans).max((1,2)).tolist(),
        scene_error=float(abs(actual['scene'][0].numpy()-scene).max()),ego_error=float(abs(actual['ego'][0,0].numpy()-ego).max()),
        delta_error=float(abs(actual['delta'][0].numpy()-delta).max()),
        scores_actual=[float(v) if np.isfinite(v) else str(float(v)) for v in actual['scores'][0].numpy()],scores_reference=[float(v) if np.isfinite(v) else str(float(v)) for v in z['scores'][j]])
    target=ROOT/'random_raw_cost_v1/S214_RAW_MATERIAL_DIAGNOSTIC_V2.json';save(target,result)
    print('S214_RAW_MATERIAL_DIAGNOSTIC', {k:v for k,v in result.items() if not k.startswith('scores')},flush=True)
