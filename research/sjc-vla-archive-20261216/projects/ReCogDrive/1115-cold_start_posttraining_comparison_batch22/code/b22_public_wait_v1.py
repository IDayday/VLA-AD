"""Foreground wrapper around public pool snapshot; survives transient shared-FS errors."""
from b22_common_v1 import *
sys.path.insert(0,'/mnt/workspace/compute-pool')
from poollib.common import Pool
from poollib.monitor import snapshot
STATE=ROOT/'resources/public_wait_v1';STATE.mkdir(parents=True,exist_ok=True)

def main():
    pool=Pool('/mnt/workspace/compute-pool/pools/main');prior={};errors=0
    groups=['b22_v1','b22_recovery_v2','b22_anchor_efficiency_v1','b16_s255_v1']
    while True:
        try:
            states=[]
            for group in groups:
                state=snapshot(pool,group);states.append(state)
                slim=dict(group=group,tasks=[dict(task=t['id'],status=t['status']) for t in state['tasks']],alerts=state['alerts'])
                if prior.get(group)!=slim:
                    old={t['task']:t['status'] for t in prior.get(group,{}).get('tasks',[])}
                    changes=[t for t in slim['tasks'] if old.get(t['task'])!=t['status']]
                    print(json.dumps(dict(event='PUBLIC_POOL_EVENT',time=stamp(),group=group,changes=changes,alerts=state['alerts'])),flush=True)
                    prior[group]=slim
            nodes=[dict(node=n.get('node'),status=n.get('status'),time=n.get('time')) for n in states[0]['nodes']]
            save(STATE/'LIVE.json',dict(status='ACTIVE_FOREGROUND_PUBLIC_MONITOR',time=stamp(),pid=os.getpid(),groups=groups,nodes=nodes,
                tasks={g:len(prior[g]['tasks']) for g in groups},transient_failure_streak=0),replace=True)
            if errors:print('PUBLIC_MONITOR_READ_RECOVERED',errors,stamp(),flush=True)
            errors=0
        except Exception as e:
            errors+=1
            save(STATE/'LAST_READ_ERROR.json',dict(time=stamp(),streak=errors,error=repr(e)),replace=True)
            print('PUBLIC_MONITOR_READ_NEEDS_REVIEW',errors,repr(e),stamp(),flush=True)
        time.sleep(60)

if __name__=='__main__':main()
