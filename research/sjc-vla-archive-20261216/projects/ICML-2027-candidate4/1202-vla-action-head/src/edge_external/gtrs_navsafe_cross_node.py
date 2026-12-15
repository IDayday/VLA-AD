"""Verify the exact GTRS scene/controller/actor on the other authorized physical node."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

from gtrs_teacher_source import TASK, digest, read, utc, write

HERE=Path(__file__).resolve().parent
RUNTIME=TASK/'runtime/edge-external/navsafe/gtrs-final-eligible'
PHASE_B=RUNTIME.parent/'registered-transfer/target-v2-e80-a50/matched-full/complete.json'
CONTROL=RUNTIME/'cross-node-16-prefix'
ACTOR='gtrs-joint-a20'
SECOND='dlch36bkb1sl1c3u'


def lines(path):
    return [{k:v for k,v in json.loads(line).items() if k!='elapsed_s'} for line in path.read_text().splitlines()]


def compare(token,run):
    original=RUNTIME/'paired-gate-v1/episodes'/token/ACTOR/'accepted.json'
    event=read(original)
    if event['token']!=token or event['arm']!=ACTOR or event['freeze_sha256']!=digest(RUNTIME/'freeze.json'):
        raise ValueError('The reference is not a previously accepted native GTRS scene')
    reference=Path(event['run'])
    prefix,past=lines(run/'policy.jsonl'),lines(reference/'policy.jsonl')
    if len(prefix)<4 or prefix!=past[:len(prefix)]:
        raise ValueError(f'Real GTRS camera-semantic policy prefix changed across physical nodes: {token}')
    expected, trial = [read(p/'plan_records.json') for p in (reference,run)]
    exact={}
    for source in ('predictions','executed'):
        take=len(trial[source])
        if (take<4 or expected[source][:take]!=trial[source]
                or not any(not g.get('is_warmup',False) and g['frame']>=8 for g in trial[source])):
            raise ValueError(f'Native LQR or execution prefix changed across physical nodes: {token}/{source}')
        exact[source]=take
    if digest(run/'ppu_first_frame.png')!=digest(reference/'ppu_first_frame.png'):
        raise ValueError('Physical first render changed')
    return {'token':token,'paired_frames':exact,'intermediate_actions':len(prefix),
            'short_original':digest(original),'same_first_camera':digest(run/'ppu_first_frame.png'),
            'prefix_trace_sha256':digest(run/'policy.jsonl'),'native_execution_sha256':digest(run/'plan_records.json')}


def run():
    if (not PHASE_B.is_file() or read(PHASE_B).get('scenes')!=280 or socket.gethostname()!=SECOND+'-master-0'
            or os.environ.get('COMPUTE_POOL_NODE')!=socket.gethostname()):
        raise ValueError('Run the additional 16 physical prefix proofs only when the phase-B closure leaves the authorized node free')
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    prior=RUNTIME/'paired-gate-v1/accepted.json'
    roster=read(prior)
    if len(devices)!=16 or len(set(devices))!=16 or roster['hostname']!= 'dlc1y655hnd6ohva-master-0' or len(roster['scenes'])!=16:
        raise ValueError('This explicitly compares the earlier physical first node and the approved second node')
    CONTROL.mkdir(exist_ok=True)

    def scene(item):
        rank, token, device=item
        tag=f'cross-node-frame-gate-{rank:02}-v1'
        accepted=RUNTIME/tag/'accepted.json'
        if not accepted.is_file():
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
            with (CONTROL/f'camera-{rank:02}.log').open('a') as log:
                subprocess.run([sys.executable,'-Bu',str(HERE/'gtrs_eligible_navsafe.py'),'engineering',
                                tag,'--token',token,'--arms',ACTOR],env=env,check=True,stdout=log,stderr=subprocess.STDOUT)
        obs=read(accepted)
        if obs['scenes']!=[token] or obs['devices']!=[device] or obs['freeze_sha256']!=roster['freeze_sha256']:
            raise ValueError('Cross-node physical receipt has the wrong scene or device')
        p=RUNTIME/tag/'episodes'/token/ACTOR/'accepted.json'
        return compare(token,Path(read(p)['run']))

    with ThreadPoolExecutor(16) as pool:
        result=list(pool.map(scene,[(i,t,d) for i,(t,d) in enumerate(zip(roster['scenes'],devices,strict=True))]))
    write(CONTROL/'passed.json',{'status':'EXACT_GTRS_CAMERA_ACTIONS_AND_NATIVE_LQR_BOTH_ACTUAL_NODES',
          'run_at':utc(),'new_node':socket.gethostname(),'old_node':roster['hostname'],
          'locked_actor':digest(RUNTIME/'actor.json'),'locked_physics':roster['freeze_sha256'],
          'same_16_origin':digest(prior),'phase_B_full_sha256':digest(PHASE_B),'prefix_repeats':result})


def unclaimed_primary_groups():
    from promote_navsafe_balanced import task_file, unclaimed

    groups=[f'c4-e4-navsafe-gtrs-final-eligible-balanced-{n:02}-v1' for n in range(4)]
    unstarted=[]
    for task in groups:
        path=task_file(task)
        if not path.is_file() or not unclaimed(task):
            continue
        frozen=read(path)
        if frozen['argv'][frozen['argv'].index('--job')+1]=='dlc1y655hnd6ohva':
            unstarted.append(task)
    return unstarted


def stage_gate():
    from gtrs_eligible_navsafe import ADAPTER
    from interleave_campaigns import NAV_SRC
    from promote_navsafe_balanced import task_file
    from submit_campaign import submit

    if len(unclaimed_primary_groups())<2:
        return
    if not PHASE_B.is_file() or read(PHASE_B).get('scenes')!=280:
        raise ValueError('Await actual phase B completion before requesting any GTRS second-node resources')
    ident='c4-e4-navsafe-gtrs-cross-node-16-prefix-v1'
    if not task_file(ident).is_file():
        sources=[HERE/name for name in dict.fromkeys((*NAV_SRC,*ADAPTER,
                    'gtrs_navsafe_cross_node.py','gtrs_teacher_adaptive_actor.py','gtrs_teacher_actor.py'))]
        submit(ident,['{python}','-B','src/edge_external/gtrs_navsafe_cross_node.py','run'],sources,gpus=16,
               priority=-13,job=SECOND,deps=['c4-e4-navsafe-stage-b-v2-e80-a50-matched-full-v1',
                    'c4-e4-navsafe-gtrs-final-eligible-matched-gate-v1'],
               gates=[PHASE_B,RUNTIME/'freeze.json',RUNTIME/'actor.json',RUNTIME/'paired-gate-v1/accepted.json'])


def transfer():
    from time import sleep

    from promote_navsafe_balanced import SPECS, task_file, unclaimed, copy_exact
    from submit_campaign import submit

    candidates=unclaimed_primary_groups()
    if len(candidates)<2:
        return
    proof=CONTROL/'passed.json'
    accepted=read(proof)
    if (accepted['status']!='EXACT_GTRS_CAMERA_ACTIONS_AND_NATIVE_LQR_BOTH_ACTUAL_NODES'
            or accepted['locked_actor']!=digest(RUNTIME/'actor.json')
            or accepted['locked_physics']!=digest(RUNTIME/'freeze.json')
            or accepted['phase_B_full_sha256']!=digest(PHASE_B) or len(accepted['prefix_repeats'])!=16):
        raise ValueError('Need approved actual cross node causal and physical outputs')
    # Keep the first original production index on its initial node so the
    # planned first-66 checkpoint remains independent of this throughput step.
    available=[i for i in candidates if '-balanced-00-' not in i]
    wanted=min(2,(len(candidates)+1)//2,len(candidates)-1)
    selected=available[-wanted:]
    base=TASK.parents[1]
    workspace='{workspace}'
    archive=SPECS.parent/'edge-external-navsafe-gtrs-cross-node-v1'
    archive.mkdir(exist_ok=False)
    raw={i:digest(task_file(i)) for i in selected}
    frozen={i:read(task_file(i)) for i in selected}
    retired=[]
    installed=[]
    ready=CONTROL/'transfer.json'
    try:
        for ident in selected:
            p=task_file(ident)
            if digest(SPECS/p.name)!=raw[ident] or digest(p)!=raw[ident] or not unclaimed(ident):
                raise ValueError('Original GTRS signature or claim state changed before requested transfer')
            p.rename(archive/p.name)
            retired.append(ident)
        sleep(8)
        if any(not unclaimed(i) for i in selected):
            raise ValueError('A prior worker claimed a physical GTRS group during transition')
        for ident,task in frozen.items():
            if digest(archive/f'{ident}.json')!=raw[ident]:
                raise ValueError('Original GTRS schedule signature changed')
            command=[item.replace(workspace,str(base)) for item in task['argv'][task['argv'].index('--')+1:]]
            source=[Path(p.replace(workspace,str(base))) for p in task['code_files'] if '/src/edge_external/' in p]
            old_physics=[Path(p) for p in task['required_paths'] if Path(p).is_relative_to(TASK)]
            submit(ident,command,source,gpus=16,priority=task['priority'],job=SECOND,
                   deps=[*task['after'],'c4-e4-navsafe-gtrs-cross-node-16-prefix-v1'],
                   gates=[proof,ready,*old_physics])
            installed.append(ident)
        receipt={'status':'ONLY_UNCLAIMED_ORIGINAL_GTRS_GROUPS_REBOUND','second_node':SECOND,
                 'original_group_signatures':raw,'replacement_signatures':{i:digest(task_file(i)) for i in selected},
                 'physical_cross_node_proof':digest(proof),'unchanged_actor':digest(RUNTIME/'actor.json'),
                 'fixed_original_roster_and_native_group_receipts':digest(RUNTIME/'schedule.json'),'registered_utc':utc()}
        write(archive/'receipt.json',receipt)
        write(ready,receipt)
    except BaseException:
        if ready.is_file():
            raise
        for ident in reversed(installed):
            if not unclaimed(ident):
                raise ValueError('Unexpected claim despite missing deferred transfer gate; retain both specifications')
            p=task_file(ident)
            if p.exists():
                p.rename(archive/f'{ident}.interrupted.json')
        for ident in retired:
            p=task_file(ident)
            if not p.exists():
                copy_exact(archive/p.name,p)
                copy_exact(archive/p.name,SPECS/p.name)
        raise


if __name__=='__main__':
    operation=sys.argv[1] if len(sys.argv)>1 else 'run'
    {'run':run,'stage':stage_gate,'transfer':transfer}[operation]()
