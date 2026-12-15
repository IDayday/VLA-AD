"""Rebalance only unopened phase-B groups using accepted same-scene timing histories."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import heapq
import os
from pathlib import Path
from queue import Empty, Queue
import socket
from statistics import median
from time import sleep
from unittest.mock import patch

import navsafe_balanced as balanced
import navsafe_runner as renderer
import phase_b_navsafe as phase
from navsafe_duty_audit import AUDIT
from navsafe_expert_comparison import ARMS as LOCAL_ARMS, EXPERT_NAMES, LOCAL, LOCAL_NAMES, ROOT
from navsafe_hard_reference import OLD_NAMES
from policy import HERE, TASK, read, sha
from promote_navsafe_balanced import SPECS, copy_exact, task_file, unclaimed
from submit_campaign import BASELINE, SECOND_DLC, submit
from ungated_entry import ARM as UNGATED, NAV as PRIOR
from ungated_results import NAV_CASES

B = phase.HOME
PARTITIONS = (2,3)
IDS = [f'c4-e4-navsafe-stage-b-v2-e80-a50-balanced-{i:02}-v1' for i in PARTITIONS]
PRIOR_DONE = 'c4-e4-navsafe-stage-b-v2-e80-a50-balanced-01-v1'
ARCHIVE = SPECS.parent / 'edge-external-navsafe-stage-b-shared-tail-v1'
ACTIVATION = B / 'shared-tail-activation.json'
PLAN = B / 'shared-tail-scheduling.json'
GROUPS = [NAV_CASES[1+i] for i in PARTITIONS]


def utc():
    return datetime.now(timezone.utc).isoformat()


def replay(groups, duration):
    offsets, spare, tails = 0., 0., []
    for group in groups:
        lanes = [0.]*16
        last_start = 0.
        for t in group:
            last_start = heapq.heapreplace(lanes, lanes[0]+duration[t])
        finish = max(lanes)
        if not finish or len(group)<16:
            raise ValueError('Expect at least one authorized group with scientific rollout work')
        offsets += finish
        tails.append(finish-last_start)
        spare += finish*16-sum(lanes)
    return {'estimated_wall_s':offsets,'tail_s_by_group':tails, 'total_idle_card_s':spare}


def accepted_refs(tokens, stage):
    prior = [(ROOT,OLD_NAMES,BASELINE), (ROOT,EXPERT_NAMES,('expert',)),
             (LOCAL,LOCAL_NAMES,LOCAL_ARMS), (PRIOR,NAV_CASES,(UNGATED,))]
    data = {}
    start = {}
    receipt = {}
    physics = {k:v for k,v in stage.items() if k!='frozen_weights'}
    for root, names, arms in prior:
        if {k:v for k,v in read(root/'freeze.json').items() if k!='frozen_weights'}!=physics:
            raise ValueError('Same-scene timing source used nonmatching physical input or configuration')
        for name in names:
            group = root/name
            published = group/'accepted.json'
            signed = read(published)
            if signed['freeze_sha256']!=sha(root/'freeze.json') or tuple(signed['arms'])!=tuple(arms):
                raise ValueError('Changed timed counterpart provenance')
            receipt[str(published)]=sha(published)
            for t in tokens.intersection(signed['scenes']):
                for arm in arms:
                    path = group/'episodes'/t/arm/'accepted.json'
                    row = read(path)
                    ps = Path(row['run'])/'navsafe_metrics.json'
                    if (row['token']!=t or row['arm']!=arm or row['freeze_sha256']!=signed['freeze_sha256']
                            or row['state']!='SCORED' or row['metric_sha256']!=sha(ps)):
                        raise ValueError(f'No accepted native same-scene frame count for {t}/{arm}')
                    if t in start and start[t]!=row['observed']['first']:
                        raise ValueError('Mismatched first causal state between timing counterparts')
                    start[t]=row['observed']['first']
                    table = data.setdefault(arm,{})
                    if t in table:
                        raise ValueError('Duplicate accepted timing observation')
                    table[t]=read(ps)['frames']['total']
    if any(set(values)!=tokens for values in data.values()):
        raise ValueError('Joint workload reordering expects fully verified counterparts')
    return data, receipt


def plan():
    proof = read(AUDIT/'production-duty-decomposition.json')
    phases = read(B/'schedule.json')['layouts']['4']['shards']
    frozen = read(B/'freeze.json')
    real00 = {e['token']:e['actual_s'] for e in proof['episodes']}
    pending = [phases[i] for i in PARTITIONS]
    deadline = {x for label in pending for x in label}
    if len(deadline)!=132 or len(real00)!=66 or deadline.intersection(real00):
        raise ValueError('Old groups and worked sample must be disjoint fixed 66-scene groups')
    seasons, provenance = accepted_refs(deadline|set(real00),frozen)
    prior_controls = ('winner','expert',UNGATED,'hard-behavior')
    score = {t: (max(seasons[arm][t] for arm in prior_controls), median([seasons[arm][t] for arm in prior_controls]))
             for t in deadline|set(real00)}
    def sorted_risk(tokens):
        return sorted(tokens,key=lambda t:(-score[t][0],-score[t][1],t))
    alternatives = {
        'original_separate': pending,
        'longest_first_separate': [sorted_risk(group) for group in pending],
        'shared_original_order': [[t for group in pending for t in group]],
        'shared_longest_first': [sorted_risk(deadline)],
    }
    cases = {'actual_B00': {'original':replay([phases[0]],real00), 'longest_first':replay([sorted_risk(real00)],real00)}}
    reference = {}
    for arm, frames in seasons.items():
        duration = {t:90.+3.4*frames[t] for t in deadline}
        reference[arm]={name:replay(groups,duration) for name,groups in alternatives.items()}
    cuts = {name:[base['original_separate']['estimated_wall_s']-base[name]['estimated_wall_s'] for base in reference.values()]
            for name in alternatives if name.startswith('shared')}
    best = max((name for name in cuts if min(cuts[name])>=0.),key=lambda name:median(cuts[name]))
    if median(cuts[best]) <= 0:
        raise ValueError('Existing native histories do not demonstrate a safe shared-queue benefit')
    selected, = alternatives[best]
    groups = dict(zip(GROUPS,pending,strict=True))
    result = {'status':'SHARED_NATIVE_SINGLE_LANE_DISPATCH_132_EXACT_FROZEN_CASES','created_utc':utc(),
              'camera_physics_policy_bound':sha(B/'freeze.json'),'schedule_sha256':sha(B/'schedule.json'),
              'replay_actual_B00':cases,'future_pair_sensitivity_exact_same_scene_other_arms':reference,
              'median_estimated_savings_s':median(cuts[best]),'min_estimated_savings_s':min(cuts[best]),
              'selected':best,'groups':groups,'order':selected,'historical_receipts':provenance,
              'scope':'Estimated scheduling using existing same-scene counterpart frame counts, not actual future rollout speed. Actor, score, renderer, resources, group membership and every scene input unchanged.'}
    renderer.write(PLAN,result)
    print(best, result['median_estimated_savings_s'],result['min_estimated_savings_s'],cases,flush=True)


def validate():
    experiment = read(PLAN)
    schedule = B/'schedule.json'
    frozen = B/'freeze.json'
    if sha(frozen)!=experiment['camera_physics_policy_bound'] or sha(schedule)!=experiment['schedule_sha256']:
        raise ValueError('Original stage B actor, simulator, or 280 scene manifest changed')
    official = read(schedule)['layouts']['4']['shards']
    groups = dict(zip(GROUPS,[official[i] for i in PARTITIONS],strict=True))
    order = experiment['order']
    if experiment['groups']!=groups or len(order)!=132 or set(order)!={t for group in groups.values() for t in group}:
        raise ValueError('Invalid shared scheduling membership')
    return experiment


def launch(options):
    experiment = validate()
    turn = read(ACTIVATION)
    lock = read(B/'freeze.json')
    if (turn['plan_sha256']!=sha(PLAN) or os.environ.get('COMPUTE_POOL_TASK')!=IDS[0]
            or socket.gethostname()!=SECOND_DLC+'-master-0' or options.arms!=[phase.ARM]
            or lock['frozen_weights']!=phase.native.identities()
            or any(sha(path)!=expected for path,expected in lock['sources_sha256'].items())):
        raise ValueError('Disagreement with original authorized single-lane renderer')
    lanes = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(lanes)!=16 or len(set(lanes))!=16:
        raise ValueError('Share only across the same sixteen distinct one-episode physical lanes')
    index = {r['token']:r for r in lock['rows']}
    root_by_scene = {token:B / name for name,scenes in experiment['groups'].items() for token in scenes}
    queue = Queue()
    for token in experiment['order']:
        queue.put_nowait(token)

    def lane(item):
        slot, device = item
        while True:
            try:
                token = queue.get_nowait()
            except Empty:
                return
            root = root_by_scene[token]
            renderer.settle(root,index[token],phase.ARM,device,slot,False)

    with ThreadPoolExecutor(len(lanes)) as workers:
        list(workers.map(lane,enumerate(lanes)))
    for name,scenes in experiment['groups'].items():
        batch = B / name
        accepted = [batch / 'episodes' / token / phase.ARM / 'accepted.json' for token in scenes]
        if not all(p.is_file() for p in accepted):
            raise ValueError('Unfinished original 66-scene scientific group')
        renderer.write(batch/'accepted.json',{'status':'VERIFIED_REAL_NAVSAFE_ROLLOUTS','mode':'full',
                 'arms':[phase.ARM],'scenes':sorted(scenes),'devices':lanes,'hostname':socket.gethostname(),
                 'freeze_sha256':sha(B/'freeze.json'),'schedule_sha256':sha(B/'schedule.json'),
                 'shared_timing_plan_sha256':sha(PLAN)})


def run():
    with patch.object(balanced,'launch',launch), patch.multiple(phase.native, ARM=phase.ARM, ARMS=(phase.ARM,),
                ADAPTER=phase.ADAPTER, NAV=B, NATIVE=B, LOCK=phase.LOCK):
        phase.run(['balanced',GROUPS[0],'--shard',str(PARTITIONS[0])])


def verify():
    stages = validate()
    for group,tokens in stages['groups'].items():
        data = phase.native.read(B/group/'accepted.json')
        if data['scenes']!=sorted(tokens) or data['freeze_sha256']!=stages['camera_physics_policy_bound']:
            raise ValueError('One original-group acceptance did not match its signed mandatory membership')
        if data['shared_timing_plan_sha256']!=sha(PLAN):
            raise ValueError('Wrong independent original acceptance scope')
        for token in tokens:
            case = B/group/'episodes'/token/phase.ARM/'accepted.json'
            written=read(case)
            if written['token']!=token or written['freeze_sha256']!=data['freeze_sha256'] or written['arm']!=phase.ARM:
                raise ValueError('Mismatched per-scene native accepted group output')
    renderer.write(B/'shared-tail-verified.json',{'status':'BOTH_ORIGINAL_NATIVE_66_GROUPS_PRESERVED','groups':stages['groups'],
                  'original_cases':132,'individual_acceptance':{x:sha(B/x/'accepted.json') for x in GROUPS},'verified_utc':utc()})


def schedule():
    validate()
    if ACTIVATION.is_file() or not all(unclaimed(i) and task_file(i).is_file() for i in IDS):
        raise ValueError('Both final phase B groups must still be unclaimed')
    raw = {i:sha(task_file(i)) for i in IDS}
    specs = {i:read(task_file(i)) for i in IDS}
    if any(sha(SPECS/f'{i}.json')!=raw[i] or spec['resources']['gpus']!=16 or
           spec['argv'][spec['argv'].index('--job')+1]!=SECOND_DLC for i,spec in specs.items()):
        raise ValueError('Expected both unchanged original one-node phase-B tasks')
    sources = [Path(x.replace('{workspace}',str(TASK.parents[1]))) for x in specs[IDS[0]]['code_files']
               if '/src/edge_external/' in x]
    sources += [Path(__file__), HERE/'navsafe_duty_audit.py']
    if any(sha(p)!=specs[IDS[0]]['code_files'][str(p).replace(str(TASK.parents[1]),'{workspace}',1)]
           for p in sources[:-2]):
        raise ValueError('One of the immutable original physical source files changed')
    gates = [Path(x) for x in specs[IDS[0]]['required_paths'] if Path(x).is_relative_to(TASK)]
    before = [*specs[IDS[0]]['after'],PRIOR_DONE]
    command = ['{python}','-B','src/edge_external/navsafe_stage_b_shared_tail.py']
    ARCHIVE.mkdir(exist_ok=False)
    retired = []
    registered = []
    try:
        for ident in IDS:
            if not unclaimed(ident) or sha(task_file(ident))!=raw[ident]:
                raise ValueError('Original receipt changed before scoped queue transition')
            task_file(ident).rename(ARCHIVE/f'{ident}.json')
            retired.append(ident)
        # Give any worker that snapshotted the old spec time to report a claim.
        sleep(8)
        if not all(unclaimed(i) for i in IDS):
            raise ValueError('An original physical group became claimed during the transition')
        submit(IDS[0], [*command,'run'],sources,gpus=16,priority=specs[IDS[0]]['priority'],
               deps=before,gates=[ACTIVATION,PLAN,*gates],job=SECOND_DLC)
        registered.append(IDS[0])
        submit(IDS[1], [*command,'verify'],sources,gpus=0,priority=-21,
               deps=[IDS[0]],gates=[ACTIVATION,PLAN,B/GROUPS[1]/'accepted.json'],job=SECOND_DLC)
        registered.append(IDS[1])
        activation={'status':'ORIGINAL_UNCLAIMED_66_GROUP_TASKS_SHARED_WITH_INDEPENDENT_ACCEPTANCE',
                    'original_sha256':raw,'current_sha256':{i:sha(task_file(i)) for i in IDS},
                    'plan_sha256':sha(PLAN),'unchanged_inflight_previous':PRIOR_DONE,'activated_utc':utc(),
                    'B_node':SECOND_DLC,'cannot_lose_original_groups_or_duplicate_rollouts':GROUPS}
        renderer.write(ARCHIVE/'receipt.json',activation)
        renderer.write(ACTIVATION,activation)
    except BaseException:
        if ACTIVATION.is_file():
            raise
        for ident in reversed(registered):
            if not unclaimed(ident):
                raise ValueError('Unexpected claim despite the deferred activation gate; preserve both versions')
            location=task_file(ident)
            if location.exists():
                location.rename(ARCHIVE/f'{ident}.interrupted.json')
        for ident in retired:
            if not task_file(ident).exists():
                copy_exact(ARCHIVE/f'{ident}.json',task_file(ident))
                copy_exact(ARCHIVE/f'{ident}.json',SPECS/f'{ident}.json')
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('plan','validate','schedule','run','verify'))
    args=parser.parse_args()
    globals()[args.stage]()
