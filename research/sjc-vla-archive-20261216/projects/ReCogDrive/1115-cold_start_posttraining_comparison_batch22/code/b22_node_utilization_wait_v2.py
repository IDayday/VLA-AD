"""Nodewise public telemetry/fill watchdog. No release, scheduling or GPU work."""
from b22_common_v1 import *
import gzip, statistics

POOL = Path('/mnt/workspace/compute-pool/pools/main')
JOBS = ['dlcmyvwgby7htj51','dlc116atxnd38aew','dlc15m4c2309jj0m',
        'dlc1840oi3immu3h','dlc1ehrcazodele4','dlc1h9na4r4joe5k']
STATE = ROOT/'resources/utilization_control/watch_v1'


def main():
    STATE.mkdir(parents=True,exist_ok=True)
    prior = {}
    needs_fill_since = {}
    while True:
        rows = []
        for job in JOBS:
            d = read(POOL/'nodes'/(job+'-master-0')/'LIVE.json')
            a = d.get('lifetime_utilization',{})
            fill = d.get('idle_fill',{})
            GPU_tasks = [t['id'] for t in d.get('tasks',[]) if t.get('allocation',{}).get('devices')]
            if not GPU_tasks and fill.get('status') != 'RUNNING':
                needs_fill_since.setdefault(job,time.time())
            else:
                needs_fill_since.pop(job,None)
            alerts = []
            if not GPU_tasks and fill.get('status') != 'RUNNING' and time.time()-needs_fill_since[job] > 180:
                alerts.append('idle_or_CPU_only_node_fill_not_running_after_grace')
            if time.time()-datetime.datetime.fromisoformat(d['time']).timestamp() > 120:
                alerts.append('worker_heartbeat_stale')
            if a.get('status') not in ['OK','FINAL']:
                alerts.append('lifetime_measurement_not_current')
            with gzip.open(POOL/'services/lifetime/jobs'/job/'points.json.gz','rt') as f:
                points = json.load(f)['points']
            last = max(v[0] for v in points)
            recent = [v[1] for v in points if last-900 < v[0] <= last]
            mean = a.get('average_percent')
            band = 'below_75' if mean is None or mean < 75 else '75_to_80' if mean < 80 else 'at_least_80'
            row = dict(job=job,cumulative_mean_percent=mean,coverage_percent=a.get('coverage_percent'),
                occupied_start=a.get('occupied_start'),occupied_hours=a.get('occupied_seconds',0)/3600,
                as_of=a.get('as_of'),recent15min_mean_percent=statistics.mean(recent),
                fill_status=fill.get('status'),GPU_tasks=GPU_tasks,band=band,alerts=alerts)
            rows.append(row)
            key = (band,tuple(alerts))
            if prior.get(job) != key:
                print(json.dumps(dict(event='B22_NODE_UTILIZATION_NEEDS_REVIEW' if alerts else 'B22_NODE_UTILIZATION_BAND_CHANGED',
                    time=stamp(),**row)),flush=True)
                prior[job] = key
        save(STATE/'LIVE.json',dict(status='ACTIVE_NODEWISE_UTILIZATION_AND_FILL_WATCH',time=stamp(),pid=os.getpid(),
            rows=rows,watcher_version='v2_continuous_nonrunning_fill_timer',minimum75_target80_each_node=True,no_average_window_reset=True,
            no_scheduling_release_or_public_service_changes=True,no_GPU_work=True),replace=True)
        time.sleep(60)


if __name__ == '__main__':
    main()
