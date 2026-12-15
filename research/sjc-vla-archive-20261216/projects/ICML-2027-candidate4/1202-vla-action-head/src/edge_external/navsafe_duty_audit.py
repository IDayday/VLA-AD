"""Attribute a finished physical NavSafe shard's minutes to phase and lane activity."""

from collections import defaultdict
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
from statistics import mean, median

from gtrs_teacher_source import TASK, digest, read, write

ROOT = TASK / 'runtime/edge-external/navsafe'
AUDIT = ROOT / 'duty-audit'
RUN = ROOT / 'registered-transfer/target-v2-e80-a50/balanced-shard-00-v1'
TEAM = '/mnt/workspace/compute-pool/pools/main'
TASK_ID = 'c4-e4-navsafe-stage-b-v2-e80-a50-balanced-00-v1'
ENGINEERING = AUDIT / 'dsw-stage-b-22'
BASELINE = ROOT / 'registered-transfer/target-v2-e80-a50/dsw-v1'
DEVICE_COUNT = 16


def stamp(s):
    return datetime.fromtimestamp(s, tz=timezone.utc).isoformat()


def overlap(a, b, c, d):
    return max(0., min(b, d)-max(a, c))


def cloud_metrics(job):
    sample = AUDIT / 'metrics' / (job+'.json.gz')
    with gzip.open(sample,'rt') as f:
        rows = json.load(f)
    if not rows['complete'] or rows['query']['JobId'] != job or rows['query']['MetricName'] != 'JOB_GPU_ACCELERATOR_DUTTY_UTIL':
        raise ValueError('Cloud minute data and actual released JobId disagree')
    return [(t/1000, value) for t, value in rows['points']]


def cloud_integral(cloud, a, b):
    seen = sum(overlap(a,b,t-60,t) for t,_ in cloud)
    gpu = sum(overlap(a,b,t-60,t)*duty for t,duty in cloud)
    return {'mean_ppu_duty_percent':gpu/seen if seen else None,'sampled_coverage_fraction':seen/(b-a),'seconds_covered':seen}


def episode_records():
    proof = read(RUN/'accepted.json')
    episodes = []
    for token in proof['scenes']:
        receipt = RUN / 'episodes' / token / proof['arms'][0] / 'accepted.json'
        signed = read(receipt)
        run = Path(signed['run'])
        if (signed['state']!='SCORED' or signed['metric_sha256']!=digest(run/'navsafe_metrics.json')
                or signed['observed']['trace_sha256']!=digest(run/'policy.jsonl')):
            raise ValueError('Timing scope no longer matches accepted executed episode')
        finished = receipt.stat().st_mtime
        started = finished-signed['elapsed_s']
        first = (run/'ppu_first_frame.png').stat().st_mtime
        last_action = (run/'policy.jsonl').stat().st_mtime
        if not started < first < last_action < finished:
            raise ValueError('Invalid cloud-timestamped rollout timing')
        with (run/'policy.jsonl').open('rb') as f:
            policy = [json.loads(line)['elapsed_s'] for line in f]
        with (run/'run.log').open('rb') as f:
            renders = sum(line.startswith(b'[PPU_RENDER] rendered step=') for line in f)
        episodes.append(dict(token=token, device=int(signed['device']), start=started, first=first, end=finished,
                             frames=read(run/'navsafe_metrics.json')['frames']['total'], real_camera_renders=renders,
                             first_response_s=policy[0], timed_policy_calls_s=sum(policy), timed_policy_calls=len(policy),
                             last_action_to_accept_s=finished-last_action, actual_s=signed['elapsed_s']))
    return episodes


def dsw_accept():
    baseline = next(BASELINE.glob('episodes/*/*/attempt-*/policy.jsonl')).parent
    if not (ENGINEERING/'plan_records.json').is_file() or not (ENGINEERING/'performance.jsonl').is_file():
        return None
    def trace(path):
        return [{k:v for k,v in json.loads(line).items() if k!='elapsed_s'} for line in path.read_text().splitlines()]

    expected, current = trace(baseline/'policy.jsonl'), trace(ENGINEERING/'policy.jsonl')
    if expected!=current or digest(baseline/'plan_records.json')!=digest(ENGINEERING/'plan_records.json'):
        raise ValueError('Instrumented DSW run changed exact real actions or native command trace')
    physical = {}
    for name in ('vehicle_states.npy','trajectory.npy','ppu_first_frame.png'):
        previous, after = baseline/name, ENGINEERING/name
        if not previous.is_file() or not after.is_file():
            raise ValueError(f'Missing trace for physical instrumentation acceptance {name}')
        physical[name] = digest(after)
        if physical[name]!=digest(previous):
            raise ValueError(f'Changed native measured trajectory or first frame {name}')
    groups = defaultdict(list)
    for line in (ENGINEERING/'performance.jsonl').read_text().splitlines():
        phase = json.loads(line)
        groups[phase['phase']].append(phase)
    totals = {}
    for name, runs in groups.items():
        totals[name] = {'calls':len(runs),'total_wall_s':sum(r['wall_s'] for r in runs),
                        'total_simulator_cpu_s':sum(r['cpu_s'] for r in runs),
                        'first_s':runs[0]['wall_s'],
                        'median_after_first_s':median(r['wall_s'] for r in runs[1:]) if len(runs)>1 else None}
    captures = (ENGINEERING/'ppu-samples.csv').read_text().splitlines()[1:]
    hbm = [float(row.split(',')[2]) for row in captures if len(row.split(','))==4 and row.split(',')[2].strip().isdigit()]
    return {'status':'ONE_REAL_ORIGINAL_PPU_EPISODE_NUMERICALLY_IDENTICAL','decisions':len(current),
            'native_trajectory_sha256':physical,'timing':totals,
            'short_hbm_sample_peak_mib':max(hbm) if hbm else None,
            'resource_definition':'Per-call wall time, process CPU time for evaluator only. Calls may nest inside native environment step.'}


def main():
    cloud = cloud_metrics('dlch36bkb1sl1c3u')
    control = Path(TEAM)
    start = datetime.fromisoformat(read(control/'claims'/TASK_ID/'STARTED.json')['time']).timestamp()
    done = datetime.fromisoformat(read(control/'results'/(TASK_ID+'.json'))['time']).timestamp()
    rows = episode_records()
    groups=defaultdict(list)
    for row in rows:
        groups[row['device']].append(row)
    if len(groups)!=DEVICE_COUNT or len(rows)!=66:
        raise ValueError('Use the complete first 66-case phase B shard only')
    for jobs in groups.values():
        jobs.sort(key=lambda j:j['start'])
        if any(a['end']>b['start']+.25 for a,b in zip(jobs,jobs[1:])):
            raise ValueError('Measured episode spans overlap on one reported single lane')
    cold = max(jobs[0]['first'] for jobs in groups.values())
    tail = max(row['start'] for row in rows)
    if not start < cold < tail < done:
        raise ValueError('Unexpected shard phase ordering')
    phases = {}
    for label,a,b in [('initial_fanout',start,cold),('dispatching_to_16_lanes',cold,tail),('last_dispatch_to_shard_complete',tail,done)]:
        busy = sum(overlap(a,b,x['start'],x['end']) for x in rows)
        phases[label] = dict(start=stamp(a),end=stamp(b),seconds=b-a,wall_fraction=(b-a)/(done-start),
                             mean_lanes_with_live_episode=busy/(b-a),
                             physical_gpu_seconds_allocated=DEVICE_COUNT*(b-a),
                             active_episode_fraction=busy/(DEVICE_COUNT*(b-a)),**cloud_integral(cloud,a,b))
    card_span=sum(r['actual_s'] for r in rows)
    predictions=sum(r['timed_policy_calls_s'] for r in rows)
    cold_per_round=[r['first']-r['start'] for r in rows]
    peak = read(ROOT/'two-lane-physical-reuse-v2/accepted.json')
    o=dict(
        status='PHYSICAL_PPU_PRODUCTION_SHARD_DUTY_ATTRIBUTION', captured_utc=stamp(datetime.now(timezone.utc).timestamp()),
        task_id=TASK_ID, real_cases=len(rows), cloud_resource='dlch36bkb1sl1c3u',
        observation_method='Queue actual claim and process-return wall timestamps; start inferred from CPFS receipt mtime minus measured episode elapsed. First physical PNG and policy writes locate causal phase boundaries. Node cloud samples describe the preceding sampled minute.',
        all_shard_seconds=done-start, all_shard_duty=cloud_integral(cloud,start,done),
        # This first-render measure includes environment startup, first raster and its PNG.
        repeated_episode_setup=dict(median_s=median(cold_per_round),min_s=min(cold_per_round),max_s=max(cold_per_round),
                                    total_device_seconds=sum(cold_per_round),fraction_of_live_episode_wall=sum(cold_per_round)/card_span),
        actual_policy_server=dict(seconds=predictions,mean_request_wall_s=predictions/sum(r['timed_policy_calls'] for r in rows),
                                  requests=sum(r['timed_policy_calls'] for r in rows),fraction_of_episode_wall=predictions/card_span,
                                  includes='Complete existing policy server timer, causal history/image loads plus G2; does not alone measure PPU kernels.'),
        allocated_physical_lane_occupancy=card_span/(DEVICE_COUNT*(done-start)), frames=sum(r['frames'] for r in rows),
        physical_renders=sum(r['real_camera_renders'] for r in rows), phases=phases,
        cards=[dict(device=i,scenes=len(groups[i]),frames=sum(e['frames'] for e in groups[i]),seconds=sum(e['actual_s'] for e in groups[i]),
                    last_episode_end=stamp(groups[i][-1]['end'])) for i in sorted(groups)],
        prior_exact_dual_lane_gate=dict(arms=peak['arms'],speedup_lower_bound=peak['speedup'],
                                       hbm_peak_mib=max(peak['peak_hbm_mib']),phase_b_actor_in_gate='target-v2-e80-a50' in peak['arms'],
                                       scope='Authentic full 32 matched scenes on same physical class; stage B and GTRS actors require own gate before runtime promotion.'),
        observed_dsw_breakdown=dsw_accept(), episodes=[{**row,**{s:stamp(row[s]) for s in ('start','first','end')}} for row in rows],
    )
    write(AUDIT/'production-duty-decomposition.json',o)
    print({k:phases[k] for k in phases})
    print({k:o[k] for k in ('all_shard_seconds','all_shard_duty','repeated_episode_setup','actual_policy_server','allocated_physical_lane_occupancy','physical_renders','frames')})

if __name__=='__main__':
    main()
