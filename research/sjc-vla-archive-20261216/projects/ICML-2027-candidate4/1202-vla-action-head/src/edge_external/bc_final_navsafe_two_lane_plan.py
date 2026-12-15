"""Replay physical episode times for the two unchanged delivery-B pools."""

import argparse
from collections import deque

import numpy as np

import bc_final_navsafe_two_lanes as lanes
from bc_final_navsafe import HOME, QUEUE
from gtrs_teacher_source import digest,read,write

OLD=HOME.parent/'registered-transfer/target-v2-e80-a50'
THROUGHPUT=HOME/'two-lane-wall-estimate.json'


def queue_seconds(durations,copies,contention):
    incoming=deque(durations)
    running=[deque() for _ in range(16)]
    elapsed=0.
    while incoming or any(running):
        for round in range(copies):
            for slots in running:
                if len(slots)<=round and incoming:
                    slots.append(incoming.popleft())
        wall=min(min(slots)*(contention if len(slots)==2 else 1)
                 for slots in running if slots)
        elapsed+=wall
        for i,slots in enumerate(running):
            used=wall/(contention if len(slots)==2 else 1)
            running[i]=deque(value-used for value in slots if value-used>1e-7)
    return elapsed


def estimate():
    historical={}
    digests={}
    for part in sorted(OLD.glob('balanced-shard-*')):
        accepted=part/'accepted.json'
        block=read(accepted)
        if block['status']!='VERIFIED_REAL_NAVSAFE_ROLLOUTS' or len(block['scenes'])!=66:
            raise ValueError('Baseline wall model requires all prior real matched 66-scene rates')
        for token in block['scenes']:
            p=part/'episodes'/token/'target-v2-e80-a50/accepted.json'
            done=read(p)
            if done['state']!='SCORED' or not np.isfinite(done['elapsed_s']) or done['elapsed_s']<=0:
                raise ValueError('A prior phase B duration is missing')
            historical[token]=done['elapsed_s']
            digests[token]=digest(p)
    spec=read(QUEUE)
    if len(historical)!=264 or set(historical)!={t for pair in spec['pairs'].values() for t in pair['order']}:
        raise ValueError('The source wall model must cover the exact unchanged two 132-scene pools')
    old=read(lanes.LEGACY)
    result={}
    for name,pair in spec['pairs'].items():
        t=[historical[token] for token in pair['order']]
        wall1=queue_seconds(t,1,1.)
        observed=2/old['speedup']
        options={}
        for factor in (1.60,observed,1.90,2.0):
            wall2=queue_seconds(t,2,factor)
            options[f'{factor:.5f}']={'dual_wall_s':wall2,'saving_s':wall1-wall2}
        result[name]={'single_shared_16_s':wall1,'paired_episode_slowdown_sensitivity':options,
                      'central_saving_s':wall1-queue_seconds(t,2,observed),
                      'slow_saving_s':wall1-queue_seconds(t,2,1.9),'old_measured_token_wall_total_s':sum(t)}
    out={'estimated_pools':result,'method':'Replay exact frozen 132-case order with one and two slots physically sharing each of 16 PPUs; per-episode slowdown only while two cases are live',
         'historical_B_single_episode_receipts':digests,'same_unclaimed_scene_order':digest(QUEUE),
         'previous_16_card_actual_dual_speedup':old['speedup'],'existing_16_DLC_evidence':digest(lanes.LEGACY),
         'compute_summary_estimated_16_gpu_wall_s':sum(item['central_saving_s'] for item in result.values()),
         'conservative_1_9_contention_net_16_gpu_wall_s':sum(item['slow_saving_s'] for item in result.values())}
    write(THROUGHPUT,out)
    print({k:{'single':x['single_shared_16_s'],'central_saving':x['central_saving_s'],'slow_saving':x['slow_saving_s']} for k,x in result.items()},
          out['compute_summary_estimated_16_gpu_wall_s'],out['conservative_1_9_contention_net_16_gpu_wall_s'],flush=True)
    return out



if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=('estimate',))
    cli.parse_args()
    estimate()
