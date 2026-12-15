"""Test or deploy two six-camera rollout lanes on each assigned physical PPU."""
import argparse
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
from time import monotonic, sleep

from alpa_runner import SEED, gather, make_plan, population, prior_stack, selected_devices, write
from alpa_two_lane import ARM_NAMES, MIXED_WITNESS, native_metrics, policy_trace, receipt, stop, streams
from alpasim_parallel_trace import requested_length
from policy import HERE, RUNTIME, read, sha


ROOT = RUNTIME / 'alpasim'
DSW = ROOT / 'two-lane-dsw-full-v1'
AUTH_TEST = ROOT / 'two-lane-gate-v1' / 'accepted.json'


def source_dsw():
    official = DSW / 'official-evaluator-comparison.json'
    measured = DSW / 'comparison.json'
    a, b = read(official), read(measured)
    if (not a['full_steps'] or not a['mixed_scenes'] or not a['same_native'] or not a['matches_all_native_score_fields']
            or b['serial_over_parallel_end_to_end'] <= 1):
        raise ValueError('Full-length two-lane DSW did not meet numerical equivalence and throughput')
    return {str(path): sha(path) for path in (official, measured)}


def source_plan(samples, arms):
    from alpa_runner import frozen_hoods, prior_stack, source_bindings, weights

    suite = population()
    cases = [{'clip_id': token, 'seed': SEED} for token in samples]
    masks, mask_sources = frozen_hoods(cases)
    layouts, sources = source_bindings()
    return {'model': 'edge', 'navigation': 'recorded', 'cases': cases, 'seed': SEED, 'configs': layouts,
            'scenes': {token: suite[token] for token in samples}, 'hoods': masks, 'hood_source_hashes': mask_sources,
            'mode': 'gate', 'ranks': 1, 'arms': arms, 'source_sha256': sources,
            'frozen_weights': weights()}


def cold_workers(root, devices, physical_ids, plan_folder, port_base, *, memcheck, timeout=None):
    available = sorted(os.sched_getaffinity(0))
    children, peak = [], []
    start = monotonic()
    try:
        for rank, physical in enumerate(physical_ids):
            cpus = ','.join(map(str, available[rank::len(physical_ids)]))
            if not cpus:
                raise ValueError('Each concurrent AlpaSim process must have host CPU affinity')
            run, logical_rank = plan_folder(rank)
            logroot = root / f'log-{rank:02}'
            logroot.mkdir(parents=True, exist_ok=True)
            env = {**os.environ, 'CUDA_VISIBLE_DEVICES': devices[physical]}
            with (logroot / 'worker.log').open('a') as log:
                command = ['taskset','-c',cpus,sys.executable,'-B',str(HERE / 'alpa_runner.py'),'worker',str(run),
                           '--rank',str(logical_rank),'--port',str(port_base + 16*(rank-logical_rank))]
                child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
                children.append(child)
        while any(child.poll() is None for child in children):
            if memcheck:
                raw = subprocess.check_output(['nvidia-smi', '--id=' + ','.join(devices),
                                               '--query-gpu=memory.used,memory.total','--format=csv,noheader,nounits'],
                                              text=True, timeout=12)
                values = [[int(n) for n in line.split(',')] for line in raw.strip().splitlines()]
                if len(values) != 16:
                    raise ValueError('Could not monitor all sixteen physical PPU capacities')
                if not peak:
                    peak = [0] * 16
                peak = [max(used, old) for (used, _), old in zip(values, peak, strict=True)]
                if any(capacity - used < 10_240 for used, capacity in values):
                    raise RuntimeError('The two-lane heap left less than 10 GiB of device memory on one card')
            if timeout is not None and monotonic() - start > timeout:
                raise TimeoutError(f'No complete native rollouts within the bounded test at {root}')
            sleep(15)
        return [child.wait() for child in children], monotonic() - start, peak
    finally:
        stop(children)


def gate(root, args):
    dsw = source_dsw()
    serial_gate = ROOT / 'paired-gate-v1' / 'native-rpc-proof.json'
    if read(serial_gate)['status'] != 'NATIVE_RPC_PLANS_VERIFIED':
        raise ValueError('Run the original single-lane physical gate first')
    devices = selected_devices('gate')
    roster = sorted(population())[:32]
    roster[-1] = MIXED_WITNESS
    if len(set(roster)) != 32:
        raise ValueError('Expected unique scene reconstruction witnesses')
    root.mkdir(parents=True, exist_ok=False)
    prepared = source_plan(roster, ARM_NAMES)
    for phase in ('serial','parallel'):
        for index, token in enumerate(roster):
            run = root / phase / f'lane-{index:02}'
            run.mkdir(parents=True)
            arm = ARM_NAMES[index//16]
            write(run / 'plan.json', {**prepared,'cases':[{'clip_id':token,'seed':SEED}], 'arms':[arm]})

    def coordinates(phase, shift):
        return lambda rank: (root / phase / f'lane-{rank + shift:02}', 0)

    serial_seconds = 0.
    for shift in (0,16):
        codes, seconds, _ = cold_workers(root / f'serial-workers-{shift:02}', devices, list(range(16)),
                                        coordinates('serial',shift), args.port+16*shift, memcheck=False, timeout=1_800)
        if any(codes):
            raise RuntimeError('One serial baseline lane failed before the parallel comparison')
        serial_seconds += seconds
    # Each logical root has rank zero, which otherwise reuses one port; every
    # process receives its own port base to prevent local endpoint collisions.
    right = lambda rank: (root / 'parallel' / f'lane-{rank:02}', 0)
    codes, parallel_seconds, peak = cold_workers(root/'parallel-workers',devices,[i%16 for i in range(32)],right,args.port,memcheck=True,timeout=1_800)
    if any(codes):
        raise RuntimeError('One loaded lane did not finish its native evaluation')
    rows = {}
    evaluations = {phase:{arm:[] for arm in ARM_NAMES} for phase in ('serial','parallel')}
    eval_config = {}
    for index, token in enumerate(roster):
        arm = ARM_NAMES[index//16]
        folders = [root/phase/f'lane-{index:02}'/'rank-00'/arm for phase in ('serial','parallel')]
        a,b = [receipt(path) for path in folders]
        if (a['clip_id'], b['clip_id']) != (token,token):
            raise ValueError('Unexpected physical lane scene pair')
        length = [requested_length(Path(row['rollout_directory'])/'rollout.asl') for row in (a,b)]
        if length[0]!=length[1] or length[0]['dt_us'] != 100_000:
            raise ValueError(f'Rendered native rollouts have incompatible full-length timing for {token}')
        decision = [policy_trace(path,row) for path,row in zip(folders,(a,b),strict=True)]
        comparisons = {'clip':token,'arm':arm,'same_policy':decision[0] == decision[1],
                       'same_native_streams':streams(a) == streams(b),'same_evaluator_data':native_metrics(a).equals(native_metrics(b))}
        rows[token] = comparisons
        for phase,path,row in zip(('serial','parallel'),folders,(a,b),strict=True):
            evaluations[phase][arm].append(row)
            eval_config[phase,arm] = path/'eval-config.yaml'
    prior_stack()
    from aggregate_campaign import aggregate

    fields = ('Scene Score (0-1)', 'At-fault Incident Distance (km)', 'rollouts_with_at_fault_incident',
              'observed_distance_km_all_repetitions')
    metrics = {}
    for phase, tables in evaluations.items():
        metrics[phase] = {}
        for arm, table in tables.items():
            summary = aggregate(table, root/'evaluator'/phase/arm, eval_config[phase,arm])
            metrics[phase][arm] = {name:summary[name] for name in fields}
    verdict = (serial_seconds > parallel_seconds and metrics['serial'] == metrics['parallel']
               and all(all(row[name] for name in ('same_policy','same_native_streams','same_evaluator_data'))
                       for row in rows.values()))
    data = {'status':'EQUIVALENT_TWO_LANE_FASTER' if verdict else 'TWO_LANE_NOT_PROMOTED', 'paired_scenes':len(rows),
            'serial_s':serial_seconds,'parallel_s':parallel_seconds,'speedup':serial_seconds/parallel_seconds,
            'actual_host':socket.gethostname(),'peak_hbm_mib':peak,'physical_devices':devices,'physical_gpu_count':16,
            'dsw_proof_sha256':dsw,'serial_gate_sha256':sha(serial_gate),'records':rows,'native_metrics':metrics}
    write(root/'comparison.json',data)
    if not verdict:
        raise RuntimeError('Two concurrent policy pipelines did not beat the single-lane end-to-end contract')
    write(root/'accepted.json',data)


def full(root,args):
    accepted=read(AUTH_TEST)
    if accepted['status'] != 'EQUIVALENT_TWO_LANE_FASTER' or accepted['physical_gpu_count'] != 16 or accepted['paired_scenes'] != 32:
        raise ValueError('No full physical two-lane speed and equivalence receipt')
    devices=selected_devices('full')
    dynamic=[i%16 for i in range(32)]
    plan=make_plan(root,args,[devices[index] for index in dynamic])
    cells=lambda index:(root,index)
    codes,wall,peak=cold_workers(root/'lane-workers',devices,dynamic,cells,args.port,memcheck=True)
    write(root/'ranks.json',{'exit_codes':codes,'devices':devices,'logical_lane_devices':dynamic,
                            'host':socket.gethostname(),'measured_wall_s':wall,'peak_hbm_mib':peak})
    if any(codes):
        raise RuntimeError('A formal AlpaSim two-lane rank failed')
    import asyncio
    data,_=asyncio.run(gather([root],args.arms,full=False))
    write(root/'accepted.json',{'status':'VERIFIED_REAL_ALPASIM_ROLLOUTS','mode':'full','scenes':len(data),
                               'arms':args.arms,'devices':devices,'plan_sha256':sha(root/'plan.json'),
                               'two_lane_gate_sha256':sha(AUTH_TEST)})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('gate','full'))
    parser.add_argument('name')
    parser.add_argument('--port',type=int,default=31800)
    parser.add_argument('--shard',type=int,default=0)
    parser.add_argument('--shards',type=int,default=4)
    parser.add_argument('--arms',nargs='+',choices=ARM_NAMES,default=list(ARM_NAMES))
    parser.add_argument('--promote-after-pass',action='store_true')
    args=parser.parse_args()
    if Path(args.name).name != args.name or not args.name.startswith(('two-lane-gate','two-lane-shard')) or not 0<=args.shard<args.shards:
        raise ValueError('Expected a named AlpaSim two-lane directory and valid shard identity')
    if args.mode=='gate':
        gate(ROOT/args.name,args)
        if args.promote_after_pass:
            from promote_alpa_two_lane import promote

            promote()
    else:
        full(ROOT/args.name,args)


if __name__=='__main__':
    signal.signal(signal.SIGTERM, lambda sig, frame: sys.exit(143))
    main()
