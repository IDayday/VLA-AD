"""Only private stage2 monitor identities and freshness; never restart a worker."""
from b19_common import *

def main():
    previous=None
    while True:
        issues=[];rows=[]
        for spec in read(ROOT/'resources/monitor_health/EXPECTED.json')['monitors']:
            if spec.get('completed_when_all_results') and all((branch_root(b)/'acceptance/FULL_RESULTS_V1.json').exists() for b in BRANCHES):continue
            proof=spec.get('normal_receipt')
            if proof and (ROOT/proof).exists() and read(ROOT/proof).get('status')==spec.get('normal_status'):continue
            try:
                process=Path('/proc')/str(spec['pid']);cmd=(process/'cmdline').read_bytes().replace(b'\0',b' ').decode()
                assert process.joinpath('cwd').resolve()==ROOT and spec['script'] in cmd
                d=read(ROOT/spec['live']);age=(datetime.datetime.now(datetime.timezone.utc)-datetime.datetime.fromisoformat(d['time'])).total_seconds()
                assert d['pid']==spec['pid']
                if age>spec.get('max_age',300):issues.append(dict(role=spec['role'],reason='stale_heartbeat',seconds=age))
                rows.append(dict(role=spec['role'],pid=spec['pid'],seconds=age))
            except (OSError,KeyError,AssertionError,ValueError) as e:issues.append(dict(role=spec['role'],reason='private_observer_unavailable',error=type(e).__name__))
        save(ROOT/'resources/monitor_health/LIVE.json',dict(status='ACTIVE_B19_S2_OWN_MONITOR_HEALTH',pid=os.getpid(),time=stamp(),rows=rows,issues=issues),replace=True)
        signature=json.dumps(issues,sort_keys=True)
        if issues and signature!=previous:print(json.dumps(dict(kind='B19_OWN_MONITOR_HEALTH_ATTENTION',issues=issues)),flush=True)
        if not issues and previous not in [None,'[]']:print('B19_OWN_MONITOR_HEALTH_RECOVERED',flush=True)
        previous=signature
        if (ROOT/'acceptance/STAGE2_COMPLETE.json').exists():return
        time.sleep(60)

if __name__=='__main__':main()
