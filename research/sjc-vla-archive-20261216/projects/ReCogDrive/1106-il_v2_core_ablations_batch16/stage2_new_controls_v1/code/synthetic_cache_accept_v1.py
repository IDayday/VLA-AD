"""DSW official cache replay on the existing current-IL actual candidate fixture."""
from s215_common_v1 import *
import lzma,pickle
def main():
    setup('synthetic_cache_accept_DSW','metric');import numpy as np
    from navsim.common.enums import SceneFrameType
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    from nv2_common import scoring,sampling
    fields=['no_at_fault_collisions','drivable_area_compliance','time_to_collision_within_bound','ego_progress','driving_direction_compliance','history_comfort']
    records=[]
    for domain in ['enterprise','SimScale']:
        parent=ROOT/'synthetic_cache_v1/DSW'/domain;part=read(parent/'part00.json');assert len(part['records'])==2
        old=read(ROOT/'synthetic_il_engineering_v1'/domain/'COMPLETE.json');x=np.load(old['arrays']['path'])
        expected=np.load(read(ROOT/'synthetic_il_engineering_v1'/domain/'V2_FEEDBACK_ACCEPTANCE_V1.json')['feedback']['path'])['components']
        same=[read(p['path']) for p in part['records'] if read(p['path'])['token']==old['token']];assert len(same)==1
        d=same[0]
        with lzma.open(d['cache']['path'],'rb') as f:cache=pickle.load(f)
        assert cache.scene_type==SceneFrameType.SYNTHETIC and cache.human_trajectory is None
        sim,scorer,traffic=scoring();checks=[]
        for k,n in [(0,0),(0,4),(1,0),(4,4),(32,0),(32,4)]:
            frame,states=pdm_score(cache,Trajectory(x['G5_actual'][k,n]),sampling(),sim,scorer,traffic)
            y=np.asarray([frame.iloc[0][key] for key in fields]);err=float(abs(y-expected[k,n]).max());assert err<1e-12
            checks.append(dict(candidate=k,noise=n,component_error=err,float64_simulation_states=str(states.dtype)))
        records.append(dict(domain=domain,cache=ref(parent/'part00.json'),checks=checks))
    save(ROOT/'resources/SYNTHETIC_CACHE_DSW_ACCEPTANCE_V1.json',dict(status='PASS_BOTH_SYNTHETIC_DOMAINS_PRODUCTION_CACHE_PATH_DSW',
        rows=records,metadata_synthetic_no_real_human_exemption=True,current_IL_existing_fixture_only=True,
        source=ref(ROOT/'code/synthetic_cache_v1.py')))
    print('SYNTHETIC_PRODUCTION_CACHE_DSW_PASS',flush=True)
if __name__=='__main__':main()
