"""Run the frozen ReCogDrive pair through the published NavSafe v0.2 evaluator."""

from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import json
import math
import os
from pathlib import Path
import socket
import statistics
import subprocess
import sys
from time import perf_counter
import uuid

from zero_navsafe_protocol import DATA, NODE, POLICIES, RECIPE_AUDIT, SEEDS, SOURCE, TASK
from zero_navsafe_protocol import check_plan, endpoints, fingerprint, digest, local, read, roster, write

WRAPPER = SOURCE/'navsafe/benchmark/eval/run_bundle_eval.sh'
FROZEN_RECIPES = SOURCE/'navsafe/benchmark/recipes/benchmark'
MODELS = {'il_base':'zero_recogdrive_il','action_head':'zero_recogdrive_action'}
OBSERVATION = ('frame','seed','image_sha256','history_sha256','status_sha256','prefix_sha256')
KINDS = ('driving_score','success','efficiency_pct','comfort')


def cases(tokens, scope):
    if scope=='full':
        return [(token,seed) for seed in SEEDS for token in tokens]
    rows={r['token']:r['edited'] for r in read(RECIPE_AUDIT)['rows']}
    if set(rows)!=set(tokens):
        raise ValueError('Recipe audit does not cover the official 280 scenarios')
    edited=[token for token in tokens if rows[token]]
    if scope=='single':
        return [(edited[0],SEEDS[0])]
    # One edit-bearing scenario per renderer. Also probe the logged branch
    # on lane zero. Both populations depend only on official recipe metadata.
    edited_gate=[(edited[i*len(edited)//16],SEEDS[i%len(SEEDS)]) for i in range(16)]
    return [*edited_gate,(next(t for t in tokens if not rows[t]),SEEDS[0])]


def lane(args, spec, cards):
    count = len(cards)
    if args.runner=='dsw' and (count!=1 or args.scope!='single'):
        raise ValueError('DSW runs a single paired preflight on one device')
    if args.runner=='dlc' and (count!=16 or socket.gethostname()!=args.node):
        raise ValueError('DLC expects 16 device IDs on the explicitly authorized node')
    if len(set(cards))!=count or any(not card.isdigit() for card in cards):
        raise ValueError('Use one distinct numerical device ID per evaluator')
    addresses=endpoints(args.renderer,count)
    # A pod with NVIDIA devices and approved Docker may use the official
    # per-bundle renderer branch. External lanes use the very same Docker
    # command on their renderer hosts, then expose it via gRPC.
    if spec.get('mode','existing')=='docker':
        render_cards=[str(choice['gpu']) for choice in spec['endpoints']]
        if any(host!='127.0.0.1' for host,port in addresses) or len(set(render_cards))!=count:
            raise ValueError('Local renderers require unique renderer devices and loopback ports')
        if not all(Path(f'/dev/nvidia{g}').exists() for g in render_cards):
            raise RuntimeError('Local official NRE 26.04 requires accessible NVIDIA devices')
        subprocess.run(['docker','image','inspect','nvcr.io/nvidia/nre/nre-ga:26.04'],
                       check=True,stdout=subprocess.DEVNULL)
    elif spec.get('mode','existing')=='existing':
        for choice in spec['endpoints']:
            hook=choice.get('prepare_command')
            if hook is not None and (not isinstance(hook,list) or not hook or
                                     any(not isinstance(arg,str) or not arg for arg in hook)):
                raise ValueError('Renderer preparation command must be a nonempty argument list')
    else:
        raise ValueError('Expected Docker or isolated existing gRPC renderers')
    return addresses


def environment(args, spec, address, rank, card, attempt, seed):
    # Exclude inherited benchmark settings so a launcher's environment
    # cannot quietly flip the tracker, handoff, edit state or timeout.
    env={k:v for k,v in os.environ.items() if not k.startswith(('NAVSAFE_','NUREC_','WANDB_'))}
    runtime=attempt/'runtime'
    for name in ('tmp','xdg','harmonizer','docker-tmp'):
        (runtime/name).mkdir(parents=True,exist_ok=True)
    host,port=address
    python=os.path.abspath(args.eval_python)
    actor=os.path.abspath(args.actor_python)
    overlay=[os.path.abspath(item) for item in args.eval_overlay]
    env.update(PYTHONPATH=os.pathsep.join([str(SOURCE),str(TASK/'src'),*overlay]),
               PYTHONDONTWRITEBYTECODE='1',XDG_CACHE_HOME=str(runtime/'xdg'),TMPDIR=str(runtime/'tmp'),
               HF_HOME=str(runtime/'hf'),TORCH_HOME=str(runtime/'torch'),
               WANDB_MODE='disabled',CUDA_VISIBLE_DEVICES=card,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
               NAVSAFE_GPU=card,NAVSAFE_REPO=str(SOURCE),NAVSAFE_PYTHON=str(TASK/'src/zero_navsafe_python.sh'),
               NAVSAFE_DATA_ROOT=str(DATA),NAVSAFE_BUNDLES=str(DATA/'full_test'),
               NAVSAFE_RENDERER=spec.get('mode','existing'),NAVSAFE_RENDERER_WAIT_TRIES='132',
               NAVSAFE_ASSET_MOUNT=str(DATA),NAVSAFE_OUT=str(attempt/'rollout'),NAVSAFE_EVAL_LOG=str(attempt/'evaluator.log'),
               NAVSAFE_SERVE_LOG=str(attempt/'nre.log'),NAVSAFE_ENABLE_VIS='0',NAVSAFE_KEEP_ARTIFACTS='1',
               NAVSAFE_LOG_LEVEL='INFO',
               NAVSAFE_CONTROLLER='lqr',NAVSAFE_EXECUTION_MODE='controller',NAVSAFE_TRAFFIC='semi_reactive',
               NAVSAFE_ROUTE_TIME_LIMIT_S='120',NAVSAFE_EVAL_FRAMES='1200',NAVSAFE_REPLAN_RATE='5',
               NUREC_GRPC_HOST=host,NUREC_GRPC_PORT=str(port),NUREC_PORT=str(port),
               NRE_IMAGE='nvcr.io/nvidia/nre/nre-ga:26.04',ZERO_NAVSAFE_EVAL_PYTHON=python,
               ZERO_NAVSAFE_ACTOR_PYTHON=actor,ZERO_NAVSAFE_SEED=str(seed),
               ZERO_NAVSAFE_ACTOR_TRACE=str(attempt/'policy.jsonl'),ZERO_NAVSAFE_ACTOR_RUNTIME=str(runtime))
    if env['NAVSAFE_RENDERER']=='docker':
        env.update(NAVSAFE_RENDER_GPU=str(spec['endpoints'][rank]['gpu']),
                   NAVSAFE_HARMONIZER_CACHE=str(Path(args.output)/f'harmonizer-lane-{rank:02d}'),
                   NAVSAFE_CONTAINER_TMP=str(runtime/'docker-tmp'))
    return env


def episode_metrics(attempt, token, seed, policy):
    result=attempt/'rollout/navsafe_metrics.json'
    data=read(result)
    reason=data['termination']['reason']
    raw=read(attempt/'rollout/metrics.json')
    if (data.get('metric_family')!='navsafe' or data['scenario']['token']!=token or
        raw.get('termination_reason')=='infra_failure' or reason=='infra_failure'):
        raise ValueError(f'Invalid official NavSafe rollout ({reason})')
    if data['status']=='scored':
        metric=data['metrics']
        if (type(metric['success']) is not bool or not math.isfinite(metric['driving_score'])):
            raise ValueError('Official scored metrics require finite DS and boolean SR')
    elif data['status']!='excluded' or any(data['metrics'][k] is not None for k in ('driving_score','success')):
        raise ValueError('Official scoring lost a valid termination classification')
    traces=[json.loads(line) for line in (attempt/'policy.jsonl').read_text().splitlines()]
    if not traces:
        raise ValueError('No policy invocation receipt')
    if any(t['seed']!=seed or t['policy']!=policy for t in traces):
        raise ValueError('Policy trace mismatches the frozen seed or policy')
    if any(b['frame']<=a['frame'] for a,b in zip(traces,traces[1:])):
        raise ValueError('Official policy frame IDs are not increasing')
    lines=(attempt/'evaluator.log').read_text().splitlines()
    edited_lines=[line for line in lines if 'edit_assets inserted ' in line or
                  ('nurec_grpc: replaced ' in line and 'baked actor' in line)]
    official_case=next(r for r in read(RECIPE_AUDIT)['rows'] if r['token']==token)
    expected_recipe=' -> EDITED '+official_case['file'] if official_case['edited'] else ' -> UNEDITED '
    if not any(f'recipe auto-select: token={token} ' in line and expected_recipe in line for line in lines):
        raise ValueError('Official recipe selection does not match its frozen scenario')
    if official_case['edited'] and not edited_lines:
        raise ValueError('Official renderer did not attest the expected actor edit in its output')
    return {'official_result':fingerprint(result),'actor_trace':fingerprint(attempt/'policy.jsonl'),
            'status':data['status'],'termination':reason,'metrics':{k:data['metrics'][k] for k in KINDS},
            'renderer_edit_events':edited_lines,'recipe':official_case['file'],
            'warmup_frames':data['frames']['warmup_excluded'],
            'controller_steps':data['frames']['total'],'policy_steps':len(traces),
            'median_actor_ms':statistics.median(t['actor_ms'] for t in traces),
            'first_observation':{key:traces[0][key] for key in OBSERVATION}}


def launch_episode(args, spec, address, rank, card, episode, token, seed, policy):
    dst=episode/policy
    dst.mkdir(parents=True,exist_ok=True)
    errors=[]
    for _ in range(2):
        attempt=dst/uuid.uuid4().hex
        attempt.mkdir()
        env=environment(args,spec,address,rank,card,attempt,seed)
        command=['bash',str(WRAPPER),token,'policy',MODELS[policy],str(args.plan),
                 '--eval-seed',str(seed),'--recipe-dir',str(FROZEN_RECIPES)]
        write(attempt/'LAUNCH.json',{'argv':command,'address':list(address),'rank':rank,'device':card})
        started=perf_counter()
        try:
            with (attempt/'worker.log').open('w') as log:
                if env['NAVSAFE_RENDERER']=='existing':
                    hook=spec['endpoints'][rank].get('prepare_command')
                    if hook:
                        env.update(ZERO_NAVSAFE_SCENARIO=token,ZERO_NAVSAFE_BUNDLE=str(DATA/'full_test'/token),
                                   ZERO_NAVSAFE_RENDER_HOST=address[0],ZERO_NAVSAFE_RENDER_PORT=str(address[1]))
                        subprocess.run(hook,env=env,cwd=attempt,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=720)
                    subprocess.run([env['ZERO_NAVSAFE_EVAL_PYTHON'],'-B',str(__file__),'renderer-probe',
                                    '--token',token,'--host',address[0],'--port',str(address[1]),
                                    '--output',str(attempt/'renderer.json')],env=env,cwd=attempt,
                                   stdout=log,stderr=subprocess.STDOUT,check=True,timeout=30)
                subprocess.run(['timeout','--kill-after=60','45m',*command],env=env,cwd=attempt,stdout=log,
                               stderr=subprocess.STDOUT,check=True)
            receipt=episode_metrics(attempt,token,seed,policy)
            receipt.update(wall_seconds=perf_counter()-started,attempt=str(attempt))
            write(attempt/'COMPLETE.json',receipt,immutable=True)
            return receipt
        except (OSError,ValueError,KeyError,subprocess.SubprocessError) as exc:
            errors.append(f'{attempt}: {exc}')
            write(attempt/'FAILED.json',{'error':str(exc),'wall_seconds':perf_counter()-started})
    raise RuntimeError(' | '.join(errors))


def paired_run(args, spec, address, rank, card, job, output):
    failures=0
    for index,token,seed in job:
        episode=output/'pairs'/str(seed)/token
        episode.mkdir(parents=True,exist_ok=True)
        target=episode/'PAIR.json'
        with (episode/'ACTIVE.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if target.exists():
                verify_pair(target)
                continue
            try:
                order=POLICIES if (index+rank)%2==0 else POLICIES[::-1]
                result={policy:launch_episode(args,spec,address,rank,card,episode,token,seed,policy) for policy in order}
                first,second=(result[p]['first_observation'] for p in POLICIES)
                if first!=second:
                    raise ValueError(f'Unmatched initial observation or VLM prefix: {first} vs {second}')
                write(target,{'token':token,'seed':seed,'rank':rank,'order':list(order),'policies':result},immutable=True)
                print(f'PAIR {seed}/{token} rank={rank}',flush=True)
            except (OSError,RuntimeError,ValueError) as exc:
                print(f'FAILED {seed}/{token} rank={rank}: {exc}',flush=True)
                failures+=1
    return failures


def verify_pair(path):
    data=read(path)
    if path.parent.name!=data['token'] or path.parent.parent.name!=str(data['seed']):
        raise ValueError(f'Mismatched scenario identity: {path}')
    arms=data['policies']
    if set(arms)!=set(POLICIES) or arms['il_base']['first_observation']!=arms['action_head']['first_observation']:
        raise ValueError(f'Unmatched initial observation: {path}')
    for arm in arms.values():
        for key in ('official_result','actor_trace'):
            item=arm[key]
            if digest(item['path'])!=item['sha256']:
                raise ValueError(f'Modified run artifact: {item["path"]}')
    return data


def verify(output):
    population=read(output/'RUN.json')
    declared=[tuple(row) for row in population['cases']]
    if declared!=cases(roster(verify_sizes=False)[0],population['scope']):
        raise ValueError('Incomplete official scene/seed design')
    expected=set(declared)
    found=[verify_pair(p) for p in output.glob('pairs/*/*/PAIR.json')]
    covered={(r['token'],r['seed']) for r in found}
    if len(found)!=len(covered) or covered!=expected:
        miss=sorted(expected-covered,key=lambda t:(t[1],t[0]))
        raise RuntimeError(f'Found {len(covered)}/{len(expected)} valid pairs; missing {miss[:20]}')
    by_seed={}
    for seed in sorted({seed for _,seed in expected}):
        by_seed[seed]={}
        for policy in POLICIES:
            all_rows=[r['policies'][policy] for r in found if r['seed']==seed]
            values=[r['metrics'] for r in all_rows if r['status']=='scored']
            denom=len(values)
            if denom==0 and population['scope']=='full':
                raise RuntimeError(f'No scoreable official result for {policy}/{seed}')
            by_seed[seed][policy]={'coverage':len(all_rows),'scored':denom,
                'excluded':dict(Counter(r['termination'] for r in all_rows if r['status']=='excluded')),
                'DS':statistics.mean(v['driving_score'] for v in values) if values else None,
                'SR_pct':100*statistics.mean(v['success'] for v in values) if values else None,
                'episode_wall_seconds_median':statistics.median(r['wall_seconds'] for r in all_rows),
                'episode_wall_seconds_total':sum(r['wall_seconds'] for r in all_rows)}
    summary={}
    if population['scope']=='full':
        summary={p:{m:{'mean':statistics.mean(v[p][m] for v in by_seed.values()),
                       'sample_std':statistics.stdev(v[p][m] for v in by_seed.values())}
                    for m in ('DS','SR_pct')} for p in POLICIES}
    result={'status':'QUALIFIED_NAVSAFE_V0_2_0','scope':population['scope'],'run':fingerprint(output/'RUN.json'),
            'covered_pairs':len(covered),'arm_count':2*len(covered),'seeds':by_seed,'summary':summary}
    write(output/'VERIFIED.json',result,immutable=True)


def renderer_probe(args):
    import grpc
    from navsafe._vendor.nurec_grpc import common_pb2,sensorsim_pb2_grpc

    expected={row['scene_id'] for row in read(DATA/'full_test'/args.token/'manifest.json')['subclips']}
    with grpc.insecure_channel(f'{args.host}:{args.port}') as channel:
        client=sensorsim_pb2_grpc.SensorsimServiceStub(channel)
        available=set(client.get_available_scenes(common_pb2.Empty(),timeout=15).scene_ids)
        version=client.get_version(common_pb2.Empty(),timeout=5)
    if not expected<=available:
        raise ValueError(f'Renderer is missing official scene IDs: {sorted(expected-available)}')
    write(args.output,{'scene_ids':sorted(expected),'available_count':len(available),'version':str(version)})


def runtime_probe(output):
    from importlib.metadata import version
    from navsafe._vendor.nurec_grpc.sensorsim_pb2_grpc import SensorsimServiceStub
    from navsafe.benchmark.scoring.from_run import score_run
    from navsafe.engine.registry import get_registry
    from navsafe.render.nurec_grpc import NuRecGrpcSceneRenderer
    from zero_navsafe_adapter import FrozenActionHead, FrozenIL

    registry=get_registry()
    if (registry.lookup('policies',MODELS['il_base']) is not FrozenIL or
        registry.lookup('policies',MODELS['action_head']) is not FrozenActionHead):
        raise RuntimeError('Official registry did not discover the matched sensor policies')
    write(output,{'status':'PASS_STATIC_IMPORTS','python':sys.version,
                  'packages':{name:version(name) for name in ('numpy','torch','pyarrow','py123d','protobuf','grpcio')},
                  'policies':MODELS,'official_imports':[symbol.__name__ for symbol in
                      (SensorsimServiceStub,score_run,NuRecGrpcSceneRenderer)],'uses_renderer':False})


def run(args):
    args.plan=args.plan.resolve(strict=True)
    frozen=read(args.plan)
    check_plan(frozen)
    args.renderer=args.renderer.resolve(strict=True)
    spec=read(args.renderer)
    cards=args.devices.split(',')
    addresses=lane(args,spec,cards)
    output=local(args.output)
    output.mkdir(parents=True,exist_ok=True)
    probe_env=environment(args,spec,addresses[0],0,cards[0],output/'preflight',SEEDS[0])
    subprocess.run([probe_env['ZERO_NAVSAFE_EVAL_PYTHON'],'-B',str(__file__),'runtime-probe',
                    '--output',str(output/'preflight/IMPORTS.json')],env=probe_env,cwd=output,check=True)
    population=cases(frozen['tokens'],args.scope)
    identity={'scope':args.scope,'plan':fingerprint(args.plan),'renderer':fingerprint(args.renderer),
              'evaluator':fingerprint(args.eval_python),'actor':fingerprint(args.actor_python),
              'evaluator_overlay':args.eval_overlay,'cases':population,'devices':cards,'node':socket.gethostname()}
    if args.scope=='full':
        if args.gate is None:
            raise ValueError('Supply the verified 16-lane gate from the same model, renderer and node')
        gate=read(args.gate)
        gate_run=read(gate['run']['path'])
        assert_fields=('plan','renderer','evaluator','actor','evaluator_overlay','devices','node')
        if (gate['status']!='QUALIFIED_NAVSAFE_V0_2_0' or gate['scope']!='gate' or gate['covered_pairs']!=17
            or gate['run']!=fingerprint(gate['run']['path'])
            or any(gate_run[k]!=identity[k] for k in assert_fields)):
            raise ValueError('Full run does not match its 16-lane qualification')
        verify(Path(gate['run']['path']).parent)
    write(output/'RUN.json',identity,immutable=True)
    processes=[]
    for rank,card in enumerate(cards):
        args_for_rank=[sys.executable,'-B',str(__file__),'worker',*sys.argv[2:],'--rank',str(rank)]
        log=(output/f'lane-{rank:02d}.log').open('a')
        try:
            processes.append(subprocess.Popen(args_for_rank,stdout=log,stderr=subprocess.STDOUT))
        finally:
            log.close()
    try:
        failures=[p.wait() for p in processes]
    except BaseException:
        for p in processes:
            if p.poll() is None:
                p.terminate()
        for p in processes:
            p.wait()
        raise
    verify(output)
    if any(failures):
        raise RuntimeError(f'Worker exit statuses {failures}')


def worker(args):
    output=local(args.output)
    spec=read(args.renderer)
    cards=args.devices.split(',')
    addresses=endpoints(args.renderer,len(cards))
    run_manifest=read(output/'RUN.json')
    job=[(index,token,seed) for index,(token,seed) in enumerate(run_manifest['cases']) if index%len(cards)==args.rank]
    failures=paired_run(args,spec,addresses[args.rank],args.rank,cards[args.rank],job,output)
    if failures:
        raise SystemExit(1)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    subs=p.add_subparsers(dest='command',required=True)
    for name in ('run','worker'):
        s=subs.add_parser(name)
        s.add_argument('--runner',choices=('dsw','dlc'),required=True)
        s.add_argument('--scope',choices=('single','gate','full'),required=True)
        for key in ('plan','renderer','output','gate'):
            s.add_argument(f'--{key}',type=Path,required=key!='gate')
        s.add_argument('--devices',required=True)
        s.add_argument('--node',default=NODE)
        s.add_argument('--eval-python',type=Path,default=Path(sys.executable))
        s.add_argument('--actor-python',type=Path,default=Path(sys.executable))
        s.add_argument('--eval-overlay',action='append',default=[])
        if name=='worker':
            s.add_argument('--rank',type=int,required=True)
    v=subs.add_parser('verify')
    v.add_argument('--output',type=Path,required=True)
    r=subs.add_parser('runtime-probe')
    r.add_argument('--output',type=Path,required=True)
    l=subs.add_parser('layout')
    l.add_argument('--scope',choices=('single','gate','full'),required=True)
    l.add_argument('--devices',type=int,choices=(1,16),required=True)
    l.add_argument('--output',type=Path,required=True)
    b=subs.add_parser('renderer-probe')
    b.add_argument('--host',required=True)
    b.add_argument('--port',type=int,required=True)
    b.add_argument('--token',required=True)
    b.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.command=='run':
        run(a)
    elif a.command=='worker':
        worker(a)
    elif a.command=='verify':
        verify(local(a.output))
    elif a.command=='runtime-probe':
        runtime_probe(a.output)
    elif a.command=='renderer-probe':
        renderer_probe(a)
    else:
        rows=cases(roster(verify_sizes=False)[0],a.scope)
        write(a.output,{'scope':a.scope,'seeds':list(SEEDS),'pairs':len(rows),'episodes':2*len(rows),
                        'lanes':{str(rank):[list(pair) for pair in rows[rank::a.devices]] for rank in range(a.devices)}})
