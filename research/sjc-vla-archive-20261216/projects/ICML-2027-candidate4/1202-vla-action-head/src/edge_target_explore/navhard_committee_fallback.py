"""Confirm supplementary benchmarks for the observed best NAVTEST-v1 fallback."""

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from readout import TASK


ROOT=TASK/'runtime/edge-target-explore/navhard-six-drivor'
OUT=ROOT/'top-v1-fallback'
NAME='v1-e25-a17'
ARM='six-drivor-v1-e25-a17'


def freeze():
    from anchor_explore import digest,read,unchanged,validated_score
    from bc_expand import bind

    proof=ROOT/'accepted.json'
    result=read(proof)
    arm=result['candidates'][NAME]
    if max(result['candidates'],key=lambda k:result['candidates'][k]['v1']['value'])!=NAME or arm['v1']['value']<94:
        raise ValueError('The named fallback is the verified highest v1 configuration')
    physical=ROOT/'TEST'/(NAME+'.json')
    native=arm['v1']
    if validated_score(TASK/native['native_receipt'],NAME,digest(physical),'v1')!=native:
        raise ValueError('Need the complete actual single CPU policy v1 prediction')
    policy=ROOT/'policies'/(NAME+'.json')
    actor=Path(__file__).with_name('navhard_six_drivor_actor.py')
    conf=read(policy)
    if conf['rule']!={'column':'v1','epsilon':.0025,'alpha':1/6} or conf['name']!=NAME:
        raise ValueError('Filing supplementary evidence cannot change the selected trajectories or identity')
    unchanged(OUT/'frozen.json',{'fallback':ARM,'model':NAME,'original_native':bind(proof),'policy':bind(policy),
              'native_v1':native,'native_NavHard':arm['navhard'],'physical':bind(physical),'actor':bind(actor),
              'open_loop_selection':'highest observed v1 among the authorized study, subject to the user final role rule'})
    return read(OUT/'frozen.json')


def v2():
    from anchor_explore import digest, unchanged, validated_score
    from bc_expand import bind

    d=freeze()
    action=TASK/d['physical']['path']; destination=OUT/'v2'
    if not destination.exists():
        with TemporaryDirectory(dir=OUT) as scratch:
            native=Path(scratch)/'v2'
            args=[sys.executable,'-Bu','src/score_policies.py','--split','TEST','--protocol','v2','--workers','16',
                  '--verify-scenes','16','--predictions',f'{NAME}={action}','--output',str(native)]
            subprocess.run(args,cwd=TASK,check=True)
            native.rename(destination)
    result=validated_score(destination/'complete.json',NAME,digest(action),'v2')
    unchanged(OUT/'v2-accepted.json',{'same_config':bind(OUT/'frozen.json'),'score':result,'original_v1_same_prediction':d['native_v1']})
    print(result,flush=True)


def wod():
    from anchor_explore import read,unchanged
    from bc_expand import bind

    d=freeze()
    spec=['--weights',str(TASK/d['policy']['path']),'--program',str(TASK/d['actor']['path']),
          '--proof',str(OUT/'frozen.json'),'--weight-sha',d['policy']['sha256']]
    for phase,o in (('freeze',spec),('infer',[]),('score',[])):
        subprocess.run(['bash',str(TASK/'src/edge_waymo/run_extension.sh'),phase,ARM,*o],cwd=TASK,check=True)
    where=TASK/'runtime/edge-waymo/extensions/heads'/ARM/'dlc/accepted.json'
    proof=read(where)
    if proof['status']!='WOD_EXTENSION_PAIRED_ACCEPTED' or proof['results']['paired']['count']!=479:
        raise ValueError('Incomplete actual Waymo rating coverage')
    unchanged(OUT/'waymo-accepted.json',{'selected_fallback':bind(OUT/'frozen.json'),'native':bind(where),
              'RFS_479':proof['results']['paired']['rfs_overall'],'common_history_478':proof['results']['complete_history_only']['rfs_overall']})
    print(proof['results'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('freeze','v2','wod'))
    {'freeze':freeze,'v2':v2,'wod':wod}[p.parse_args().phase]()
