"""Freeze and submit the user-requested full v016 follow-up using the accepted v010 inputs."""
from pathlib import Path
from checkpoint import TASK, checked, digest, now, read, save, verify
from final_round2 import SEEDS
from final_round3 import launch

NAME = 'v016-visual-axles'
PARENT = 'v010-original-visual'

def main():
    policy = checked(NAME)
    assert verify(NAME)['parent'] == PARENT
    assert read(policy/'policy/config.json')['num_trajectory_samples'] == 1
    folder = TASK/'records'/NAME
    rec = folder/'fulltest'
    rec.mkdir(exist_ok=True)
    smoke = read(folder/'smoke.json')
    assert smoke['status']=='accepted' and smoke['archive']==digest(policy/'CHECKPOINT.json')
    source = TASK/'records'/PARENT/'fulltest'
    reference = read(source/'ACCEPTED.json')
    assert reference['status']=='accepted' and reference['seeds']==SEEDS and reference['endpoints']==12146
    projected = TASK/'work/f003-vision/test-projected'
    cache = read(projected/'ACCEPTED.json')
    assert cache['status']=='accepted' and cache['rows']==12146
    assert cache['tokens']==digest(projected/'tokens.json') and cache['features']==digest(projected/'array.npy')
    body = dict(version=NAME,archive=digest(policy/'CHECKPOINT.json'),seeds=SEEDS,parent=PARENT,
                reason='User-requested supplemental full test of the already frozen v016 after v010 closeout.',
                parent_acceptance=digest(source/'ACCEPTED.json'),
                development_evidence=digest(folder/'selection.json'),changed_paths=read(policy/'CHECKPOINT.json')['changed_paths'],
                trajectory_samples=1,endpoints=12146,projected_visual_cache=digest(projected/'ACCEPTED.json'),
                scope='Full standard NAVTEST with the same causal inputs, raw samples, per-seed scoring and 16-card direct gate as v010.')
    freeze = rec/'FREEZE.json'
    if freeze.exists():
        assert all(read(freeze)[key]==value for key,value in body.items())
    else:
        assert not list(rec.glob('v?-paired.csv'))
        save(freeze,dict(body,utc=now()))
        freeze.chmod(0o444)
    launch(NAME,rec)

if __name__=='__main__':
    main()
