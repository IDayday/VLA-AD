"""Accept a real one-card parallel rollout pilot only after checking action parity."""
import argparse
import json
from pathlib import Path

import numpy as np

from source import HOME, read, write


def trace(path, position):
    with path.open() as f:
        return [(r[position],r) for r in map(json.loads,f)]


def alpa(root):
    accepted=read(root/'accepted.json')
    if accepted['status']!='VERIFIED_REAL_ALPASIM_ROLLOUTS' or accepted['mode']!='engineering':
        raise ValueError('The AlpaSim hardware pilot did not finish')
    output={}
    for rank in sorted(root.glob('rank-*')):
        for arm in accepted['arms']:
            for item in (rank/arm/'receipts').glob('*.json'):
                native=read(item)
                key=native['clip_id'],arm
                if key in output:
                    raise ValueError('Duplicate AlpaSim engineering rollout')
                output[key]=trace(rank/arm/'input_trace'/f"{native['rollout_uuid']}.jsonl",'t0_us')
    return output


def navsafe(root):
    accepted=read(root/'accepted.json')
    if accepted['status']!='VERIFIED_REAL_NAVSAFE_ROLLOUTS' or accepted['mode']!='engineering':
        raise ValueError('The NavSafe hardware pilot did not finish')
    output={}
    for case in accepted['scenes']:
        for arm in accepted['arms']:
            evidence=read(root/'episodes'/case/arm/'accepted.json')
            output[case,arm]=trace(Path(evidence['run'])/'policy.jsonl','frame')
    return output


def parity(previous,actual,field,observed):
    output={}
    if not previous or not set(previous).issubset(actual):
        raise ValueError('The input scenes or policies of the benchmark changed')
    for key,reference in previous.items():
        parallel=actual[key]
        if not reference or [t for t,_ in reference]!=[t for t,_ in parallel] or reference[0][1][observed]!=parallel[0][1][observed]:
            raise ValueError(f'The native rollout clock or first input changed at {key}')
        base=np.asarray([row[field] for _,row in reference]); value=np.asarray([row[field] for _,row in parallel])
        if base.shape!=value.shape or not np.isfinite(base).all() or not np.isfinite(value).all():
            raise ValueError(f'Unexpected shape or invalid actions at {key}')
        difference=float(np.max(np.abs(base-value)))
        output['/'.join(key)]={'decisions':len(reference),'max_abs_action_difference':difference}
        if difference>.01:
            raise ValueError(f'Issued trajectory changed beyond a centimetre at {key}: {difference}')
    return output


def validate_alpa():
    data=HOME/'results/alpasim/synthetic'
    logs=HOME/'records/utilization/alpa-parallel-dsw'
    one,four=(read(logs/(name+'.json')) for name in ('one','four'))
    checked=parity(alpa(data/'engineering-utilization-one'),alpa(data/'engineering-utilization-four'),'plan','observation')
    speed=one['elapsed_seconds']/four['elapsed_seconds']
    if len(checked)!=4 or speed<1:
        raise ValueError(f'No gain from the four-rollout pilot: {speed:.3f}x, {len(checked)} exact role/clip pairs')
    return logs, {'status':'PARALLEL_ALPASIM_PARITY_VERIFIED','cases':checked,'speedup':speed,
                  'one_mean_ppu_percent':one['mean_percent'],'four_mean_ppu_percent':four['mean_percent'],
                  'four_peak_ppu_memory_mib':four['peak_mib']}


def validate_navsafe():
    data=HOME/'runtime/edge-external/navsafe/original'
    logs=HOME/'records/utilization/navsafe-parallel-dsw'
    four=read(logs/'four.json')
    serial=data/'dsw-adapter-v3'
    checked=parity(navsafe(serial),navsafe(data/'engineering-utilization-four'),'trajectory','observation')
    if len(checked)!=2 or four['returncode']!=0:
        raise ValueError('The concurrent native pilot did not exercise both frozen policies')
    return logs, {'status':'PARALLEL_NAVSAFE_PARITY_VERIFIED','cases':checked,
                  'four_mean_ppu_percent':four['mean_percent'],'four_peak_ppu_memory_mib':four['peak_mib'],
                  'four_wall_seconds':four['elapsed_seconds']}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('alpa','navsafe'))
    root,result={'alpa':validate_alpa,'navsafe':validate_navsafe}[parser.parse_args().phase]()
    write(root/'parity.json',result)
    print(json.dumps(result,indent=2),flush=True)
