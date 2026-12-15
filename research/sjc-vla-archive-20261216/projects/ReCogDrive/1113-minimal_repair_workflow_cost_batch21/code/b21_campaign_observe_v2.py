"""Read-only public-pool snapshot observer with compact changes and reviewed failure history."""
from b21_common_v1 import *
from collections import Counter

def main():
    sys.path.insert(0,'/mnt/workspace/compute-pool')
    from poollib.common import Pool
    from poollib.monitor import snapshot
    pool=Pool(POOL);folder=ROOT/'resources/campaign_observer_v2';folder.mkdir(parents=True,exist_ok=True)
    reviewed={('TASK_FAILED','b16_cpt_eval_parallel_true16_v1'),('TASK_FAILED','b21_training_counter_true16_v1_dispatch2')}
    groups=['b16_core_posttraining_long_budget_v1',GROUP];previous=None
    while True:
        states=[snapshot(pool,group,heartbeat_seconds=120) for group in groups]
        if (ROOT/'resources/Base_CPU_recovery_v1/STOPPED.json').exists():
            proof=read(ROOT/'resources/Base_CPU_recovery_v1/STOPPED.json')
            if proof.get('all_owned_processes_stopped'):reviewed.add(('TASK_FAILED','b21_independent_Base_official_score_cost_v2'))
        if (ROOT/'resources/preprocessing_recovery_v4/COMPLETE.json').exists():
            reviewed.add(('TASK_FAILED','b21_warm_gt_merge_v1_dispatch2_progress3_fence4'))
        alerts={json.dumps(a,sort_keys=True) for s in states for a in s['alerts'] if (a['code'],a['subject']) not in reviewed}
        current={};tasks=[]
        for group,s in zip(groups,states):
            counts=Counter(t['status'] for t in s['tasks']);tasks.extend(s['tasks'])
            current[group]=dict(counts=dict(counts),running=[dict(id=t['id'],node=t.get('node')) for t in s['tasks'] if t['status']=='RUNNING'])
        nodes=[]
        for node in states[0]['nodes']:
            ids=[t['id'] for t in node.get('tasks',[])];B21=any(i.startswith('b21_') for i in ids);fill=any(i.startswith('idlefill_') for i in ids)
            fence=ROOT/'resources/no_fill_measurements_v1'/node['node']
            measuring=fence.exists() and any(read(p).get('status')=='ACTIVE' and read(p).get('phase')=='MEASURING_WITHOUT_FILL' for p in fence.glob('*.json'))
            if measuring and fill:alerts.add(json.dumps(dict(code='B21_COST_MEASUREMENT_FILL_OVERLAP',subject=node['node'],tasks=ids),sort_keys=True))
            node_age=(datetime.datetime.now(datetime.timezone.utc)-datetime.datetime.fromisoformat(node['time'])).total_seconds()
            if ids and node_age<120:nodes.append(dict(node=node['node'],status=node['status'],tasks=ids,B21=B21,fill=fill))
        signature=json.dumps(dict(groups=current,nodes=nodes,alerts=sorted(alerts)),sort_keys=True)
        if signature!=previous:
            print(json.dumps(dict(event='B21_CPT_POOL_CHANGE',time=stamp(),groups={g:v['counts'] for g,v in current.items()},running=[r['id'] for v in current.values() for r in v['running']],alerts=[json.loads(a) for a in sorted(alerts)])),flush=True)
            previous=signature
        save(folder/'LIVE.json',dict(status='ATTENTION' if alerts else 'HEALTHY_PUBLIC_POOL_READONLY_OBSERVER',time=stamp(),pid=os.getpid(),
            groups=current,nodes=nodes,alerts=[json.loads(a) for a in sorted(alerts)],
            reviewed_old_failed_tasks_retained_in_queue=[dict(code=c,task=t) for c,t in sorted(reviewed)]),replace=True)
        # Alerts remain in LIVE and are emitted on change; observer stays alive.
        if (ROOT/'acceptance/FINAL_DELIVERY_V1.json').exists() and (W/'1106-il_v2_core_ablations_batch16/stage2_core_posttraining_long_budget_v1/acceptance/ALL_FOUR_REQUIRED_EXPERIMENTS_COMPLETE_V1.json').exists():
            print('B21_CPT_SCIENCE_ACCEPTED_RESOURCE_OBSERVERS_CONTINUE_SEPARATELY',flush=True);return
        time.sleep(60)

if __name__=='__main__':main()
