"""Launch two policy arms on the frozen AlpaSim Runtime and Evaluator."""

from __future__ import annotations

import argparse
import asyncio
from contextlib import aclosing
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import uuid

from zero_alpa_protocol import BASELINE, COMMON, NODE, NATIVE, POLICIES, PROFILE, QWEN, SEEDS, STEPS, TASK
from zero_alpa_protocol import cases, check_plan, fingerprint, local, read, scenes, write


def load_runtime():
    sys.path[:0]=[str(NATIVE),str(BASELINE/'code')]
    import native_services
    native_services.ensure_cpu_libraries()
    return native_services


def completed(output,policy=None):
    found={}
    for p in sorted(output.glob('rank-*/*/attempt-*/receipts/*.json')):
        row=read(p)
        if not row['success'] or policy is not None and row['model']!=policy:
            continue
        key=(row['model'],row['clip_id'],row['seed'])
        rollout=Path(row['rollout_directory'])
        if key in found or not rollout.is_relative_to(p.parents[1]) or rollout.name!=row['rollout_uuid']:
            raise ValueError(f'Conflicting AlpaSim rollout identity {p}')
        if any(not (rollout/name).is_file() for name in ('rollout.asl','metrics.parquet')):
            raise FileNotFoundError(f'Incomplete successful rollout artifacts {rollout}')
        found[key]=row
    return found


def expected_versions(rows):
    triplets={tuple(v[k] for k in ('runtime','renderer','physics')) for v in rows}
    if triplets!={('0.3.0','26.10.0','0.2.0')}:
        raise ValueError(f'Official Runtime/NuRec/Physics version mismatch {triplets}')


async def audit_receipt(row):
    from alpasim_utils.logs import async_read_pb_log

    asl=Path(row['rollout_directory'])/'rollout.asl'
    trace=asl.parents[3]/'inference'/f"{row['rollout_uuid']}.jsonl"
    observations=[json.loads(line) for line in trace.read_text().splitlines()]
    seeds=[]
    async with aclosing(async_read_pb_log(str(asl),raise_on_malformed=True)) as events:
        async for event in events:
            if event.WhichOneof('log_entry')=='driver_session_request':
                seeds.append(event.driver_session_request.random_seed)
            if len(seeds):
                break
    if seeds!=[row['seed']] or not observations:
        raise ValueError(f'Missing official driver session seed or observation trace {asl}')
    for n,obs in enumerate(observations):
        at=obs['camera_us']
        if (obs['policy']!=row['model'] or obs['index']!=n or obs['action_seed']!=row['seed']+n
            or obs['waypoints_us']!=[at+500_000*i for i in range(1,9)]):
            raise ValueError(f'Wrong official driver trajectory or cadence {trace}')
    return {'clip_id':row['clip_id'],'seed':row['seed'],'policy':row['model'],'turns':len(observations),
            'first_observation':observations[0]['observation_sha256']}


def worker(args):
    native=load_runtime()
    from run_batch import prepare_worker, save_yaml, simulate_cases

    parent=local(args.output)
    run=read(parent/'RUN.json')
    plan=read(run['plan']['path'])
    rank=args.rank
    policy_order=POLICIES if rank%2==0 else POLICIES[::-1]
    scoped=run['lanes'][str(rank)]
    for policy in policy_order:
        rank_dir=parent/f'rank-{rank:02d}'/policy
        prior=completed(parent,policy)
        pending=[r for r in scoped if (policy,r['clip_id'],r['seed']) not in prior]
        if not pending:
            continue
        dest=rank_dir/f'attempt-{uuid.uuid4().hex[:12]}'
        dest.mkdir(parents=True)
        native.PROJECT=QWEN
        os.environ['QWEN_DRIVE_NUREC_PROFILE']=str(PROFILE)
        os.environ['QWEN_DRIVE_RUN_CACHE']=str(dest/'cache')
        original={'model':'recog-il','navigation':'recorded','scenes':plan['scenes'],'hoods':plan['hoods'],
                  'configs':{Path(p).name:h for p,h in plan['source'].items() if Path(p).parent==BASELINE/'config/1.5'}}
        user,network,_=prepare_worker(original,pending,dest,run['port_base']+20*rank)
        if user['simulation_config']['n_sim_steps']!=STEPS:
            raise ValueError('Published AlpaSim setting must use exactly 199 steps')
        from run_batch import load_yaml
        driver=load_yaml(BASELINE/'work/recogdrive/driver-resolved.yaml')
        driver['output_dir']=str(dest/'driver')
        if policy=='action_head':
            driver['model']['checkpoint_path']=run['plan']['path']
        save_yaml(dest/'driver-config.yaml',driver)
        command=[TASK/'src/zero_alpa_driver.sh',policy,dest/'driver-config.yaml',dest/'inference']
        with native.service_stack(dest,user,network,command,hoods=dest/'hoods',cache=dest/'cache',
                                  startup_timeout=420,separate_sessions=True) as services:
            result=asyncio.run(simulate_cases({'model':policy,'navigation':'recorded'},pending,user,dest,services,1800))
        if result:
            print(f'{policy} rank {rank} has incomplete rollouts; resume with the same command',flush=True)


def layout(scope,ranks):
    rows=cases(scenes(verify_assets=False),scope,ranks)
    if scope=='full':
        clips=dict.fromkeys(row['clip_id'] for row in rows)
        assignment={clip:i%ranks for i,clip in enumerate(clips)}
        lanes={str(i):[] for i in range(ranks)}
        for row in rows:
            lanes[str(assignment[row['clip_id']])].append(row)
    else:
        lanes={str(i):rows[i::ranks] for i in range(ranks)}
    return lanes


def verify(output,*,score):
    run=read(output/'RUN.json')
    lanes=layout(run['scope'],len(run['devices']))
    if run['lanes']!=lanes:
        raise ValueError('Evaluation plan does not match the fixed scope')
    expected={(policy,c['clip_id'],c['seed']) for lane in lanes.values() for c in lane for policy in POLICIES}
    results=completed(output)
    if results.keys()!=expected:
        missing=sorted(expected-results.keys())
        raise RuntimeError(f'Completed {len(results)}/{len(expected)} rollouts. First missing {missing[:10]}')
    expected_versions(results.values())
    audit=[asyncio.run(audit_receipt(row)) for row in results.values()]
    complete={'status':'PASS_ALPASIM_ROLLOUT_COVERAGE','scope':run['scope'],'episodes':len(results),
              'plan':run['plan'],'run':fingerprint(output/'RUN.json'),'evidence':audit}
    if score:
        from aggregate_campaign import aggregate
        for policy in POLICIES:
            metrics={}
            for key,seeds in [('all-seeds',SEEDS),*((str(seed),(seed,)) for seed in SEEDS)]:
                rows=[result for (arm,clip,seed),result in results.items() if arm==policy and seed in seeds]
                if rows:
                    dest=output/'metrics'/policy/key
                    metrics[key]=read(dest/'dual-metrics.json') if (dest/'dual-metrics.json').exists() else aggregate(
                        rows,dest,BASELINE/'config/1.5/eval-config.yaml')
            complete[policy]=metrics
    write(output/'VERIFIED.json',complete,immutable=True)


def run(args):
    source=args.plan.resolve(strict=True)
    plan=read(source)
    check_plan(plan)
    cards=args.devices.split(',')
    if len(set(cards))!=len(cards) or any(not c.isdigit() for c in cards):
        raise ValueError('Expected distinct device indices')
    node=socket.gethostname()
    if args.runner=='dlc' and (len(cards)!=16 or node!=args.node or args.scope=='single'):
        raise ValueError('Use 16 distinct devices on the explicitly approved node')
    if args.runner=='dsw' and (len(cards)!=1 or args.scope!='single'):
        raise ValueError('Use one card for the DSW validation rollout')
    output=local(args.output)
    output.mkdir(parents=True,exist_ok=True)
    topology={'scope':args.scope,'node':node,'devices':cards,'plan':fingerprint(source),
              'port_base':args.port_base,'lanes':layout(args.scope,len(cards))}
    if args.scope=='full':
        if args.gate is None:
            raise ValueError('Provide the successful 16-device gate')
        gate=read(args.gate)
        prior=read(gate['run']['path'])
        if (gate['status']!='PASS_ALPASIM_ROLLOUT_COVERAGE' or gate['scope']!='gate' or gate['episodes']!=32
            or gate['run']!=fingerprint(gate['run']['path'])
            or any(prior[k]!=topology[k] for k in ('node','devices','plan'))):
            raise ValueError('Gate does not cover the same candidate, node and devices')
    write(output/'RUN.json',topology,immutable=True)
    stack=[]
    for rank,card in enumerate(cards):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=card,PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',
                 OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
        temporary=output/f'rank-{rank:02d}'/'runtime'
        temporary.mkdir(parents=True,exist_ok=True)
        env.update(TMPDIR=str(temporary),XDG_CACHE_HOME=str(temporary),HF_HOME=str(temporary))
        with (output/f'rank-{rank:02d}.log').open('a') as log:
            stack.append(subprocess.Popen([str(COMMON),'-B',str(__file__),'worker','--output',str(output),
                                           '--rank',str(rank)],env=env,stdout=log,stderr=subprocess.STDOUT))
    statuses=[p.wait() for p in stack]
    if any(statuses):
        raise RuntimeError(f'Incomplete worker exit statuses {statuses}')
    command=[str(COMMON),'-B',str(__file__),'verify','--output',str(output)]
    if args.scope=='full':
        command.append('--score')
    subprocess.run(command,check=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    s=p.add_subparsers(dest='command',required=True)
    r=s.add_parser('run')
    for name in ('output','plan','gate'):
        r.add_argument(f'--{name}',required=name!='gate',type=Path)
    r.add_argument('--scope',required=True,choices=('single','gate','full'))
    r.add_argument('--runner',required=True,choices=('dsw','dlc'))
    r.add_argument('--node',default=NODE)
    r.add_argument('--devices',required=True)
    r.add_argument('--port-base',type=int,default=27100)
    w=s.add_parser('worker')
    w.add_argument('--output',required=True,type=Path)
    w.add_argument('--rank',required=True,type=int)
    g=s.add_parser('layout')
    g.add_argument('--output',required=True,type=Path)
    g.add_argument('--scope',required=True,choices=('single','gate','full'))
    g.add_argument('--ranks',required=True,type=int,choices=(1,16))
    v=s.add_parser('verify')
    v.add_argument('--output',required=True,type=Path)
    v.add_argument('--score',action='store_true')
    a=p.parse_args()
    if a.command=='run':
        run(a)
    elif a.command=='worker':
        worker(a)
    elif a.command=='verify':
        load_runtime()
        verify(local(a.output),score=a.score)
    else:
        lanes=layout(a.scope,a.ranks)
        write(a.output,{'lanes':lanes,'episodes':2*sum(map(len,lanes.values()))})
