"""Compare each eligible live intervention to its own hard policy on complete episodes."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import numpy as np
from hug_role_motion import TASK, OUT, episode
from hug_role_motion import read
from human_role_contrasts import stamp as bind

HUG=TASK/'runtime/edge-evening/hugsim/corrected_heading_v1'
PROGRAMS=(('bounded_B','human-v2-e40-r25','human-v2-e40-a00'),
          ('endpoint_B','human-v2-e40-endpoint-fixed','human-v2-e40-a00'),
          ('quarter_A','human-six-e10-a25','human-six-e10-a00'))


def record(folder):
    r=episode(folder)
    points=r['box'][:,:2]
    first=r['plans'][0]
    s=r['summary'].copy()
    distance=np.linalg.norm(np.diff(points,axis=0),axis=1)
    s.update(first_forward_waypoint_m=first[0,0],
             first_control_acceleration_mps2=r['controls'][0,0],
             first_second_observed_m=float(distance[:4].sum()), observed_distance_m=float(distance.sum()))
    return r['identity'][0],(r['identity'],s,first,r['native'],r['trace'])


def main():
    folder=OUT/'closed-reference-strength'
    folder.mkdir(exist_ok=True)
    runs={}
    data={}
    for name,actor,control in PROGRAMS:
        if not (HUG/actor/'full/complete.json').is_file():
            continue
        for arm in (actor,control):
            if arm in runs:
                continue
            base=HUG/arm/'full';n=read(base/'complete.json')
            if (n['scenes'],n['reconstructions'],n['controller'],n['devices'],n['arm'])!=(436,81,'corrected_heading_v1',16,arm):
                raise ValueError('Unverified or incomplete native HUG evaluation')
            dirs=sorted(path.parent for path in (base/'episodes'/arm).glob('*/*/accepted.json'))
            with ThreadPoolExecutor(max_workers=5) as workers:
                b=dict(workers.map(record,dirs))
            assert len(b)==436 and abs(np.mean([r[1]['hdscore'] for r in b.values()])-n['scores']['hdscore'])<1e-10
            runs[arm]=b
        left,right=runs[actor],runs[control];ids=sorted(left)
        assert set(ids)==set(right) and all(left[t][0]==right[t][0] for t in ids)
        rec,ix,cnt=np.unique([left[t][0][2] for t in ids],return_inverse=True,return_counts=True)
        assert len(rec)==81
        draws=np.random.default_rng(271160).multinomial(81,np.full(81,1/81),size=10000)
        fields=('hdscore','rc','pdms','nc','ttc','rearward_command_steps','stopped_steps','observed_distance_m',
                'completed_90p','terminal_collision','first_forward_waypoint_m','first_control_acceleration_mps2','first_second_observed_m')
        differences={}
        for k in fields:
            l,r=[np.array([m[t][1][k] for t in ids],float) for m in (left,right)]
            dv=l-r;boot=(draws@np.bincount(ix,weights=dv))/(draws@cnt)
            differences[k]={'candidate':float(np.mean(l)),'hard':float(np.mean(r)),
                            'delta':float(dv.mean()),'ci95':np.quantile(boot,[.025,.975]).tolist()}
        first=np.stack([left[t][2]-right[t][2] for t in ids])
        dist=np.linalg.norm(first[:,:,:2],axis=-1)
        extent={'max_waypoint_delta_m':float(dist.max()),'max_4s_endpoint_delta_m':float(dist[:,-1].max()),
                'max_abs_4s_endpoint_heading_rad':float(np.max(np.abs(np.arctan2(np.sin(first[:,-1,2]),np.cos(first[:,-1,2])))))}
        sources={a:bind(HUG/a/'full/complete.json') for a in (actor,control)}
        ld={t:{'reconstruction':left[t][0][2],'first_observation':left[t][0][-1],
               'native':[left[t][3],right[t][3]],'trace':[left[t][4],right[t][4]]} for t in ids}
        evidence=folder/(name+'-episodes.json')
        evidence.write_text(json.dumps(ld,sort_keys=True,indent=2)+'\n')
        data[name]={'actor':actor,'hard_control':control,'sources':sources,'episode_proofs':bind(evidence),
                    'first_observation_parity':extent,'contrasts':differences}
        print(name,extent,{k:round(differences[k]['delta'],4) for k in ('hdscore','observed_distance_m','stopped_steps','rearward_command_steps')},flush=True)
    dest=OUT/'closed-reference-strength.json'
    stage=dest.with_suffix('.tmp')
    stage.write_text(json.dumps({'scenes':436,'reconstructions':81,'draws':10000,'seed':271160,
         'scope':'Only complete native run pairs with identical initial camera, pose, scenario and seeds. Later visited states differ.',
         'pairs':data},indent=2,allow_nan=False)+'\n')
    stage.replace(dest)

if __name__=='__main__':main()
