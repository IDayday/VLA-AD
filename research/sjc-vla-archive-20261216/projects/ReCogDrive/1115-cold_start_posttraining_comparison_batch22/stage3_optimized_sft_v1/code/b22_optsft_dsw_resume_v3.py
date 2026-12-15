"""Short native/optimized updates and same-state resume on DSW only."""
from b22_optsft_common_v1 import *
import subprocess

def main():
    import torch,numpy as np
    assert os.environ.get('COMPUTE_POOL_TASK') is None
    group='B22-OPT-SFT-NAT';cfg=ROOT/'configs'/group/'DSW_SHORT_V3.json'
    if not cfg.exists():
        d=read(ROOT/'configs'/group/'FORMAL_V1.json');save(cfg,dict(d,trial='DSW_SHORT_V3'))
    entry=ROOT/'code/b22_optsft_train_v3.py';runs=[]
    for name,backend,mb,targets in [('DSW_native','native',1,[8]),('DSW_optimized','optimized',4,[8]),('DSW_split','optimized',4,[4,8])]:
        for target in targets:
            subprocess.run([sys.executable,'-u','-B',str(entry),'rank','--group',group,'--trial','DSW_SHORT_V3',
                '--scope',name,'--world','1','--backend',backend,'--microbatch',str(mb),'--target',str(target),'--attempt-tag','to'+str(target)],check=True)
        path=ROOT/'runs'/group/'DSW_SHORT_V3'/name/'LATEST.json';runs.append(read(path))
    values=[torch.load(r['weights']['path'],map_location='cpu',weights_only=False,mmap=True) for r in runs]
    caps=read(ROOT/'engineering/NUMERICAL_CAPS_BEFORE_QUALITY_V1.json')['caps'];rows=[]
    for label,i in [('native_vs_optimized',1),('uninterrupted_vs_resumed',2)]:
        x=values[0 if i==1 else 1];y=values[i]
        assert x['completed_updates']==y['completed_updates']==8
        assert x['sampling']==y['sampling'] and x['scheduler']==y['scheduler']
        for key in ['torch','cuda']:assert torch.equal(x['rank_rng'][0][key],y['rank_rng'][0][key])
        assert x['rank_rng'][0]['python']==y['rank_rng'][0]['python']
        assert all(np.array_equal(p,q) if isinstance(p,np.ndarray) else p==q for p,q in zip(x['rank_rng'][0]['numpy'],y['rank_rng'][0]['numpy']))
        error=max(float((x['actor'][n]-y['actor'][n]).abs().max()) for n in x['actor'])
        assert error<=caps['updated_parameter_max_abs'],(label,error,caps)
        assert x['scaler']==y['scaler']
        # Record all Adam tensor errors; step and LR are exact.
        moment={}
        assert x['optimizer']['param_groups']==y['optimizer']['param_groups']
        for key in ['exp_avg','exp_avg_sq']:
            dif=0.;den=0.;peak=0.
            for pid,state in x['optimizer']['state'].items():
                assert torch.equal(state['step'],y['optimizer']['state'][pid]['step'])
                p=state[key].double();q=y['optimizer']['state'][pid][key].double();dif+=float((p-q).square().sum());den+=float(p.square().sum());peak=max(peak,float((p-q).abs().max()))
            moment[key]=dict(relative_L2=(dif/max(den,1e-30))**.5,max_abs=peak)
            capkey='Adam_first_moment_relative_L2' if key=='exp_avg' else 'Adam_second_moment_relative_L2'
            assert moment[key]['relative_L2']<=caps[capkey],(label,key,moment[key],caps[capkey])
        rows.append(dict(comparison=label,max_parameter_abs=error,all_rank_RNG_equal=True,sampling_LR_AMP_equal=True,Adam_errors=moment))
    save(ROOT/'engineering/DSW_SHORT_UPDATES_AND_RESUME_V3.json',dict(status='PASS_DSW_SHORT_OPTIMIZED_UPDATES_AND_RNG_RESUME',
        time=stamp(),updates=8,global_batch_DSW_only=4,rows=rows,checkpoints=[r['weights'] for r in runs],
        native_initialization=True,not_real16_gate=True,formal_weights_must_start_fresh=True))
    print('B22_OPTSFT_DSW_RESUME_PASS',rows,flush=True)

if __name__=='__main__':main()
