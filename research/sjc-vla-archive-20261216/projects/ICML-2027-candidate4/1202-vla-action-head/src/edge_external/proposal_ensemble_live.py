"""Check one real NavSafe observation-to-actuation trace for the multi-generator actor."""

from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np

import gtrs_teacher_navsafe as native
from gtrs_teacher_source import utc
from navsafe_balanced import FORECAST
from navsafe_runner import read, sha, write
from policy import DELIVERY, HERE, RUNTIME

HOME = RUNTIME/'navsafe/proposal-ensemble-engineering'
FREEZE = RUNTIME/'proposal-ensemble/frozen-policy.json'
ARM = 'proposal-ensemble-se2-mean'
LOCK = HOME/'actor.json'
ADAPTER = ('proposal_ensemble_live.py','proposal_ensemble_live.sh','proposal_ensemble_live_scene.py',
           'proposal_ensemble_live_actor.py','proposal_ensemble_actor.py','gtrs_teacher_navsafe.py','local_c4_entry.py')


def setup():
    HOME.mkdir(exist_ok=True,parents=True)
    if LOCK.exists():
        raise FileExistsError(LOCK)
    meta = RUNTIME/'proposal-ensemble/source-and-head-cost-smoke.json'
    write(LOCK,{'backbone_sha256':read(DELIVERY/'manifest.json')['frozen_g2_checkpoint_sha256'],'arms':{ARM:{
                'plugin':native.local.reference(HERE/'proposal_ensemble_live_actor.py'),'checkpoint':native.local.reference(FREEZE),
                'dependencies':[native.local.reference(x) for x in (meta,HERE/'proposal_ensemble_actor.py')]}},
                'registration':'Engineering-only actual observation trace. Full 280 not submitted.'})
    old = read(native.ROOT/'freeze.json')
    write(HOME/'freeze.json',{**old,'frozen_weights':native.identities()})
    write(HOME/'schedule.json',{**read(FORECAST),'phase_freeze_sha256':sha(HOME/'freeze.json')})


def run(args):
    class Dsw:
        STDOUT = subprocess.STDOUT

        @staticmethod
        def run(command, **env):
            if Path(command[0])!=HERE/'gtrs_teacher_navsafe.sh':
                raise ValueError('Unexpected actor/renderer bridge')
            return subprocess.run([HERE/'proposal_ensemble_live.sh',*command[1:]],**env)

    with patch.object(native,'subprocess',Dsw):
        native.run(args)


def verify_live():
    import json
    import torch
    from proposal_ensemble_actor import Ensemble, MODES

    native.check_smoke()
    physical = read(HOME/'dsw-v1/matched-input-dsw.json')
    p = HOME/'dsw-v1/cache/rank-00/proposal-ensemble-live-first.npz'
    actor=Ensemble(FREEZE)
    with np.load(p,allow_pickle=False) as tensor:
        returned,*_=actor.automatic(tensor['z'],tensor['query'],tensor['aux'])
        count = {key:float(np.max(np.abs(value-tensor[key]))) for key,value in returned.items()}
        command=tensor[ARM][0]
        old=tensor['baseline'][0]
    run = read(HOME/'dsw-v1/episodes'/physical['scene']/ARM/'accepted.json')['run']
    with (Path(run)/'policy.jsonl').open() as stream:
        first=json.loads(stream.readline())
    if max(count.values())>.00007 or first['frame']!=0 or not np.array_equal(command,np.asarray(first['trajectory'],dtype=np.float32)):
        raise ValueError('Live ensemble first command differs from the offline same-feature replay')
    write(HOME/'real-feature-parity.json',{'scene':physical['scene'],'first_raw_feature_dump_sha256':sha(p),
          'first_actor_frame':first['frame'],'max_abs_repeat_by_arm':count,'matched_native_actor':sha(LOCK),
          'actual_minus_single_first_plan_max_xy_m':float(np.linalg.norm(command[...,:2]-old[...,:2],axis=-1).max()),
          'all_scored_waypoint_modes':list(MODES),'matched_causal_and_control_sha256':sha(HOME/'dsw-v1/matched-input-dsw.json'),
          'scope':'Only the real first observation and engineering raw rollout; no NavSafe formal score.', 'completed_utc':utc()})


if __name__=='__main__':
    op,*args=sys.argv[1:]
    with patch.multiple(native,ARM=ARM,ARMS=(ARM,),NAV=HOME,LOCK=LOCK,ADAPTER=ADAPTER):
        if op=='setup':
            setup()
        elif op=='actor':
            with patch.multiple(native.local,LOCK=LOCK,ARMS=(ARM,)):
                native.local.actor('navsafe',args)
        elif op=='verify':
            verify_live()
        else:
            run([op,*args])
