"""Foreground clock/progress notifications, no early cloud stop or queue edits."""
from b19_common import *

def main():
    proofs=sorted((ROOT/'resources/resource_release_v1').glob('PREFLIGHT_*.json'))
    identities=read(proofs[-1])['nodes'];deadlines={r['JobId']:datetime.datetime.fromisoformat(r['GmtCreateTime'].replace('Z','+00:00')).timestamp()+r['JobMaxRunningTimeMinutes']*60 for r in identities}
    folder=ROOT/'resources/deadline_watch';emitted=set()
    while True:
        if (ROOT/'acceptance/RESOURCE_CLOUD_STOPPED_V2.json').exists():
            p=folder/'NORMAL_END_V1.json'
            if not p.exists():save(p,dict(status='NORMAL_AUTHORIZED_CLOUD_NODES_ALREADY_STOPPED',time=stamp(),no_early_stop_or_global_queue_edit=True))
            return
        remaining=min(deadlines.values())-time.time()
        for seconds,label in [(7200,'TWO_HOURS'),(1800,'THIRTY_MINUTES'),(300,'FIVE_MINUTES'),(0,'LIMIT_REACHED')]:
            if remaining<=seconds and label not in emitted:
                # Snapshot only. Scientific candidates/checkpoints were already
                # independently committed throughout their real computation.
                p=ROOT/'resources/public_observer_v1/LIVE.json';state=read(p) if p.exists() else {}
                metric=ROOT/'resources/utilization_watch/LIFETIME_LATEST_V3.json'
                data=dict(status='RESOURCE_LIMIT_ACTION_REQUIRED_WITH_PROGRESS_SNAPSHOT',time=stamp(),remaining_seconds=remaining,
                    label=label,deadlines_UTC={k:datetime.datetime.fromtimestamp(v,datetime.timezone.utc).isoformat() for k,v in deadlines.items()},
                    public_snapshot=state,per_node_mean_snapshot=read(metric) if metric.exists() else None,
                    active_release_still_requires_each_node_mean_at_least75=True,
                    cannot_stop_under75_just_because_unreachable=True,
                    natural_expiry_under75_must_be_truthfully_reported=True,no_task_was_stopped_or_modified=True)
                name=folder/(label+'_EVENT_V1.json')
                if not name.exists():save(name,data)
                print('B19_RESOURCE_DEADLINE_ACTION_DUE '+json.dumps(dict(label=label,seconds=remaining,snapshot=str(name))),flush=True);emitted.add(label)
        save(folder/'LIVE.json',dict(status='ACTIVE_CLOCK_AND_SAVED_PROGRESS_DEADLINE_WATCH',pid=os.getpid(),time=stamp(),remaining_seconds=remaining,no_cloud_stop=True),replace=True)
        time.sleep(60)

if __name__=='__main__':main()
