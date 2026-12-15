"""Own monitor freshness/liveness alarms only; never signal processes or change public state."""
from vp_common_v2 import *

def main():
    previous=None
    while True:
        if (ROOT/'acceptance/ALL_18_AND_REPORT_COMPLETE.json').exists():return
        specs=read(ROOT/'resources/monitor_health_v1/EXPECTED.json')['monitors'];issues=[];rows=[]
        for spec in specs:
            proof=spec.get('normal_completion_receipt')
            if proof and (ROOT/proof).exists():
                rows.append(dict(role=spec['role'],status='COMPLETED_WITH_RECEIPT'));continue
            pid=spec['pid'];process=Path('/proc')/str(pid);live=ROOT/spec['live']
            try:
                command=(process/'cmdline').read_bytes().replace(bytes([0]),b' ').decode()
                assert (process/'cwd').resolve()==ROOT and spec['script'] in command
                data=read(live);age=(datetime.datetime.now(datetime.timezone.utc)-datetime.datetime.fromisoformat(data['time'])).total_seconds()
                row=dict(role=spec['role'],status='ACTIVE',pid=pid,age_seconds=age,last_time=data['time']);rows.append(row)
                if age>spec['max_age_seconds']:issues.append(dict(role=spec['role'],kind='STALE_MONITOR_HEARTBEAT',age_seconds=age,limit=spec['max_age_seconds']))
            except (OSError,ValueError,AssertionError,KeyError) as error:
                issues.append(dict(role=spec['role'],kind='OWN_MONITOR_IDENTITY_OR_STATE_ERROR',error=repr(error)))
        save(ROOT/'resources/monitor_health_v1/LIVE.json',dict(status='ACTIVE_OWN_MONITOR_HEALTH_OBSERVER',time=stamp(),pid=os.getpid(),rows=rows,issues=issues,no_process_task_or_node_mutations=True),replace=True)
        signature=json.dumps([(x['role'],x['kind']) for x in issues])
        if issues and signature!=previous:print(json.dumps(dict(kind='OWN_MONITOR_HEALTH_ATTENTION',issues=issues,time=stamp()),ensure_ascii=False),flush=True)
        if not issues and previous not in [None,'[]']:print(json.dumps(dict(kind='OWN_MONITOR_HEALTH_RECOVERED',time=stamp())),flush=True)
        previous=signature;time.sleep(60)

if __name__=='__main__':main()
