"""Re-export the archived teacher's joint log score on exactly the same 2432 real actions."""

import argparse
from pathlib import Path

import numpy as np

import gtrs_append_learning as runner
from gtrs_teacher_source import digest, read, utc, write

BASE = runner.OUT
OUT = BASE/'joint-replay'
ORIGINAL = runner.appended_dac


def joint(model, vocabulary, raw, actions):
    head = model._trajectory_head
    final = {}

    def capture(_head, _args, output):
        if output['scores'].shape[-1]>runner.V:
            final['scores'] = output['scores'][0,runner.V:].detach().cpu().numpy().copy()

    hook = head.register_forward_hook(capture)
    try:
        result = ORIGINAL(model,vocabulary,raw,actions)
    finally:
        hook.remove()
    measured = final.get('scores')
    if measured is None or measured.shape!=(len(actions),) or not np.isfinite(measured).all():
        raise ValueError('No real native joint log score in the identical appended menu')
    return {**result,'joint_native_log_score':measured.tolist()}


def setup():
    OUT.mkdir(exist_ok=True)
    for name in ('roster.json','source-accepted.json','commands.npz','dsw-gate.json'):
        path = OUT/name
        if not path.exists():
            path.symlink_to(BASE/name)
        if path.resolve()!=(BASE/name).resolve():
            raise ValueError('Replayed source differs from already accepted native source')
    runner.OUT=OUT
    runner.__file__=str(Path(__file__).resolve())
    runner.appended_dac=joint


def labels():
    runner.produce()
    old = read(BASE/'labels-accepted.json')
    new_path = OUT/'labels-accepted.json'
    new = read(new_path)
    if old['roster']!=new['roster'] or old['commands']!=new['commands'] or set(old['rows'])!=set(new['rows']):
        raise ValueError('Replayed GTRS jointly scored different target actions')
    drift = {}
    for i,row in new['rows'].items():
        prior = old['rows'][i]
        if row['token']!=prior['token'] or len(row['joint_native_log_score'])!=len(prior['dac_logits']):
            raise ValueError('Inconsistent proposal slots or source camera')
        drift[i]=float(np.max(abs(np.asarray(row['dac_logits'])-np.asarray(prior['dac_logits']))))
    peak=max(drift.values())
    if peak>2e-5:
        raise ValueError(f'Original action-conditioned GTRS DAC changed by {peak}')
    write(OUT/'joint-accepted.json',{'status':'IDENTICAL_AUTHENTIC_2432_NATIVE_GTRS_JOINT_ACTION_SCORES','observations':len(drift),
          'prior_dac_max_abs_delta':peak,'prior_dac_bitwise_rows':sum(x==0 for x in drift.values()),
          'original_sha256':digest(BASE/'labels-accepted.json'),'joint_sha256':digest(new_path),'finished_utc':utc()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('rank','labels'))
    p.add_argument('--rank',type=int,default=0)
    flags=p.parse_args()
    setup()
    if flags.stage=='rank':
        runner.score_rank(flags.rank,16)
    else:
        labels()
