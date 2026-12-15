"""Run independent AlpaSim rollouts concurrently on the assigned physical PPUs."""
import asyncio
import os
from pathlib import Path
import subprocess
import sys

import alpa as policy_entry
import alpa_runner as evaluator


evaluator.ARMS = policy_entry.few_arguments()
evaluator.weights = policy_entry.identities
evaluator.RUNTIME = policy_entry.HOME / 'results'
evaluator.SFT_PYTHON = policy_entry.HOME / 'code/alpa_driver.sh'
evaluator.__file__ = __file__
PHYSICAL_DEVICES = evaluator.selected_devices
ORIGINAL_PLAN = evaluator.make_plan


def selected_devices(mode):
    devices = PHYSICAL_DEVICES(mode)
    slots = int(os.environ.get('C4_ALPA_SCENE_SLOTS', '2'))
    if slots not in (1, 2):
        raise ValueError('Use the benchmarked number of scene slots')
    return devices * slots


def pilot_plan(root, args, devices):
    if not os.environ.get('C4_ALPA_PARITY_PILOT'):
        return ORIGINAL_PLAN(root, args, devices)
    if args.mode != 'engineering' or len(devices) > 2 or len(args.arms) != 2:
        raise ValueError('Use the two-clip engineering benchmark')
    suite = evaluator.population()
    clips = sorted(suite)[:2]
    cases = [{'clip_id': clip, 'seed': evaluator.SEED} for clip in clips]
    configs, sources = evaluator.source_bindings()
    hoods, manifests = evaluator.frozen_hoods(cases)
    plan = {'model':'edge', 'navigation':'recorded', 'cases':cases, 'seed':evaluator.SEED,
            'configs':configs, 'ranks':len(devices), 'scenes':{clip:suite[clip] for clip in clips},
            'hoods':hoods, 'hood_source_hashes':manifests, 'mode':args.mode,
            'shard':args.shard, 'shards':args.shards, 'arms':args.arms, 'source_sha256':sources,
            'frozen_weights':evaluator.weights(), 'smoke_steps':35}
    root.mkdir(exist_ok=True,parents=True)
    target=root/'plan.json'
    if target.exists() and evaluator.read(target)!=plan:
        raise ValueError('The engineering benchmark already binds different inputs')
    evaluator.write(target,plan)
    return plan


def run_arm(root, plan, rank, port, arm):
    native, prior = evaluator.prior_stack()
    native.PROJECT = evaluator.QWEN_INTEGRATION
    os.environ['PYTHONPATH'] = ''
    assigned = plan['cases'][rank::plan['ranks']]
    destination = root/f'rank-{rank:02}'/arm
    receipt = {'cases':assigned,'plan_sha256':evaluator.sha(root/'plan.json'),'arm':arm}
    if (destination/'complete.json').is_file():
        if evaluator.read(destination/'complete.json') != receipt:
            raise ValueError(f'Changed AlpaSim scenario binding at {destination}')
        return
    if destination.exists():
        index=sum(1 for _ in destination.parent.glob(f'.{arm}-attempt-*'))
        destination.rename(destination.with_name(f'.{arm}-attempt-{index:02}'))
    destination.mkdir(parents=True)
    evaluator.configure_rank(destination,evaluator.profiles())
    cache=destination/'cache'
    os.environ['QWEN_DRIVE_RUN_CACHE']=str(cache/'qwen')
    for name in ('TORCHINDUCTOR_CACHE_DIR','HF_MODULES_CACHE','TORCH_EXTENSIONS_DIR','CUDA_CACHE_PATH','WARP_CACHE_PATH'):
        location=cache/name.lower()
        location.mkdir(exist_ok=True,parents=True)
        os.environ[name]=str(location)
    user,network=evaluator.settings(destination,plan,assigned,port+rank*16)
    driver=[evaluator.SFT_PYTHON,'-B',evaluator.HERE/'alpa_policy_server.py','--config',destination/'driver-config.yaml',
            '--trace',destination/'input_trace','--arm',arm]
    if 'smoke_steps' in plan:
        driver.append('--engineering')
    with native.service_stack(destination,user,network,driver,hoods=destination/'hoods',cache=cache,startup_timeout=600) as processes:
        status=asyncio.run(prior.simulate_cases({'model':arm,'navigation':'recorded'},assigned,user,destination,processes,1800))
    if status:
        raise RuntimeError(f'Native AlpaSim failed at {destination}')
    evaluator.write(destination/'complete.json',receipt)


def run_rank(root, plan, rank, port):
    native, _ = evaluator.prior_stack()
    routines=[]
    try:
        parallel=os.environ.get('C4_ALPA_ARM_PARALLEL','1')=='1'
        for index,arm in enumerate(plan['arms']):
            child=[sys.executable,'-Bu',__file__,'arm-worker',str(root),str(rank),str(port+index*1024),arm]
            with (root/f'rank-{rank:02}'/(arm+'.console.log')).open('a') as stream:
                process=subprocess.Popen(child,stdout=stream,stderr=subprocess.STDOUT)
            routines.append(process)
            if not parallel and process.wait():
                raise RuntimeError(f'Native AlpaSim failed on sequential worker {rank}/{arm}')
        statuses=[process.wait() for process in routines]
        if any(statuses):
            raise RuntimeError(f'Native AlpaSim failed in one parallel arm at rank {rank}: {statuses}')
    finally:
        for process in routines:
            native.stop_service(process,separate_session=False)


if __name__ == '__main__':
    if sys.argv[1]=='arm-worker':
        _,_,folder,index,port,role=sys.argv
        root=Path(folder)
        plan=evaluator.read(root/'plan.json')
        if evaluator.source_bindings()[1]!=plan['source_sha256'] or role not in plan['arms']:
            raise ValueError('Unexpected frozen source for parallel AlpaSim worker')
        run_arm(root,plan,int(index),int(port),role)
    else:
        evaluator.selected_devices=selected_devices
        evaluator.make_plan=pilot_plan
        evaluator.run_worker=run_rank
        evaluator.main()
