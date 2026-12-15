"""Foreground wrapper around public pool snapshot; survives transient shared-FS errors."""
from b22_common_v1 import *
sys.path.insert(0,'/mnt/workspace/compute-pool')
from poollib.common import Pool
from poollib.monitor import snapshot
STATE=ROOT/'resources/public_wait_v10';STATE.mkdir(parents=True,exist_ok=True)

def main():
    pool=Pool('/mnt/workspace/compute-pool/pools/main');prior={};errors=0
    groups=['b22_v1','b22_recovery_v2','b22_anchor_efficiency_v1','b16_s255_v1','b22_parallel_LRscore_v3','b22_BAL_path_recovery_v4','b22_recovery_checkpoint_engineering_v1','b22_signal_analysis_v1','b22_s0_v1','b22_optsft_v1','b22_user_RL_pause_v1']
    while True:
        try:
            states=[]
            for group in groups:
                state=snapshot(pool,group);states.append(state)
                paused=ROOT/'resources/USER_RL_PAUSE_DELIVERY_V1.json'
                expected_pause_tasks={r['group'].lower().replace('-','_')+'_formal_train_v1' for r in read(paused)['rows']} if paused.exists() else set()
                sft_ack=ROOT/'stage3_optimized_sft_v1/resources/SFT_STOP_ACK_V1.json'
                if sft_ack.exists():expected_pause_tasks.add(read(sft_ack)['task'])
                state['expected_user_paused_tasks']=sorted(expected_pause_tasks)
                expected=[];active=[]
                for alert in state['alerts']:
                    if alert.get('subject') in expected_pause_tasks and alert.get('code') in ['TASK_FAILED','TASK_REQUIRES_REVIEW','TASK_NONZERO_EXIT','FAILED_TASK']:expected.append(alert)
                    else:active.append(alert)
                state['expected_user_pause_receipts']=expected;state['alerts']=active
                slim=dict(group=group,tasks=[dict(task=t['id'],status=t['status'],phase=t.get('progress',{}).get('phase')) for t in state['tasks']],alerts=state['alerts'])
                if prior.get(group)!=slim:
                    old={t['task']:(t['status'],t.get('phase')) for t in prior.get(group,{}).get('tasks',[])}
                    changes=[t for t in slim['tasks'] if old.get(t['task'])!=(t['status'],t.get('phase'))]
                    payload=dict(event='PUBLIC_POOL_EVENT',time=stamp(),group=group,changes=changes if group in prior else [],alerts=state['alerts'])
                    if group not in prior:
                        import collections
                        payload['initial_counts']=dict(collections.Counter(t['status'] for t in slim['tasks']))
                    print(json.dumps(payload),flush=True)
                    prior[group]=slim
            controls=[]
            for label,live,completion in [
                ('B22_admin',Path(read(ROOT/'resources/CURRENT_ADMIN.json')['LIVE']),None),
                ('B22_optimized_SFT',Path(read(ROOT/'stage3_optimized_sft_v1/resources/CURRENT_ADMIN.json')['LIVE']),None),
                ('B22_S0_stage',ROOT/'stage2_s0_feedback_v1/resources/monitor_v1/LIVE.json',None),
                ('B22_budget_delivery',ROOT/'resources/budget_controller_v2/LIVE.json',None),
                ('B22_readonly_content',ROOT/'resources/evaluation_content_wait_v2/LIVE.json',None),
                ('B22_nodewise_utilization',ROOT/'resources/utilization_control/watch_v1/LIVE.json',None),
                ('B16_admin',B16/'stage2_learned_d48_random_directions_v1/resources/monitor/LIVE.json',B16/'stage2_learned_d48_random_directions_v1/acceptance/FULL_WORKFLOW_COMPLETE_V2.json')]:
                if completion and completion.exists():controls.append(dict(service=label,status='SCIENTIFICALLY_COMPLETE'));continue
                if label=='B22_optimized_SFT' and (ROOT/'stage3_optimized_sft_v1/resources/SFT_HOLD_USER_V1.json').exists():
                    controls.append(dict(service=label,status='USER_HELD_NOT_SCIENTIFICALLY_COMPLETE'));continue
                d=read(live);age=time.time()-datetime.datetime.fromisoformat(d['time']).timestamp()
                try:os.kill(d['pid'],0);alive=True
                except ProcessLookupError:alive=False
                health='ACTIVE' if alive and age<240 else 'ATTENTION_REQUIRED'
                controls.append(dict(service=label,status=health,age_seconds=age,pid=d['pid']))
                if health!='ACTIVE':print('PRIVATE_ADMIN_HEALTH_ATTENTION',json.dumps(controls[-1]),flush=True)
            nodes=[dict(node=n.get('node'),status=n.get('status'),time=n.get('time')) for n in states[0]['nodes']]
            save(STATE/'LIVE.json',dict(status='ACTIVE_FOREGROUND_PUBLIC_MONITOR',time=stamp(),pid=os.getpid(),groups=groups,nodes=nodes,administrative_services=controls,
                tasks={g:len(prior[g]['tasks']) for g in groups},transient_failure_streak=0),replace=True)
            if errors:print('PUBLIC_MONITOR_READ_RECOVERED',errors,stamp(),flush=True)
            errors=0
        except Exception as e:
            errors+=1
            save(STATE/'LAST_READ_ERROR.json',dict(time=stamp(),streak=errors,error=repr(e)),replace=True)
            print('PUBLIC_MONITOR_READ_NEEDS_REVIEW',errors,repr(e),stamp(),flush=True)
        time.sleep(60)

if __name__=='__main__':main()
