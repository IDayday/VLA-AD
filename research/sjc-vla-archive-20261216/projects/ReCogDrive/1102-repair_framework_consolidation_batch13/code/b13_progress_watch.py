"""Quiet progress watchdog; no process, registration or queue mutation."""
from b13_common import *

DEST=ROOT/'resources/progress_watch_v1'
B15=W/'1105-expert_commonality_analysis_batch15'


def inspect_progress(task):
    import re
    spec=read(POOL/'tasks'/(task+'.json'));progress=[]
    original_task=spec.get('authorized_two_node_source',task)
    match=re.fullmatch(r'b13_sup_il_full384_pool(\d+)',original_task)
    if match:
        pool=int(match.group(1));folder=ROOT/'supplement_20261106_e2e/IL_v2_full384/feedback/K10/formal/workers'
        for rank in range(pool*64,pool*64+64):
            root=folder/f'rank{rank:03d}'
            if (root/'COMPLETE.json').exists():continue
            path=root/'LIVE.json'
            if path.exists():progress.append(dict(source=str(path),**read(path)))
    elif re.fullmatch(r'b13_r165_globalcenter_pool[0-3]',original_task):
        pool=int(original_task[-1]);folder=ROOT/'supplement_20261106_e2e/IL_v2_global_center_v2/feedback/K1/formal/workers'
        for rank in range(pool*64,pool*64+64):
            root=folder/f'rank{rank:03d}'
            if (root/'COMPLETE.json').exists():continue
            if (root/'LIVE.json').exists():progress.append(dict(source=str(root/'LIVE.json'),**read(root/'LIVE.json')))
    elif original_task=='b13_r165_globalcenter_merge':
        path=ROOT/'supplement_20261106_e2e/IL_v2_global_center_v2/feedback/K1/merged/v1/LIVE.json'
        if path.exists():progress.append(dict(source=str(path),**read(path)))
    elif original_task=='b13_r165_globalcenter_FH' or original_task in ['b13_r175_globalcenter_FH_first2','b13_r175_globalcenter_FH_last1']:
        base=ROOT/'supplement_20261106_e2e/IL_v2_global_center_v2'
        for config in sorted((base/'configs').glob('*.json')):
            cfg=read(config);folder=Path(cfg['workflow_root'])/'scorers'/cfg['name']/'formal'
            if (folder/'COMPLETE.json').exists():continue
            if (folder/'LIVE.json').exists():progress.append(dict(source=str(folder/'LIVE.json'),**read(folder/'LIVE.json')))
    elif original_task=='b13_sup_il_full384_merge':
        path=ROOT/'supplement_20261106_e2e/IL_v2_full384/feedback/K10/merged/v1/LIVE.json'
        if path.exists():progress.append(dict(source=str(path),**read(path)))
    elif original_task in ['b13_sup_il_full384_FH','b13_sup_il_k1best_FH']:
        name='IL_v2_full384' if 'full384' in original_task else 'IL_v2_best_single'
        base=ROOT/'supplement_20261106_e2e'/name
        for config in sorted((base/'configs').glob('*.json')):
            cfg=read(config);folder=Path(cfg['workflow_root'])/'scorers'/cfg['name']/'formal'
            if (folder/'COMPLETE.json').exists():continue
            path=folder/'LIVE.json'
            if path.exists():progress.append(dict(source=str(path),**read(path)))
    elif re.fullmatch(r'b13_(?:r\d+_)?native_score_(il|rl)_(formal|real16)',original_task):
        family,scope=re.fullmatch(r'b13_(?:r\d+_)?native_score_(il|rl)_(formal|real16)',original_task).groups()
        args=spec.get('arguments',[])
        if '--scope' in args:scope=args[args.index('--scope')+1]
        folder=ROOT/'supplement_20261106_e2e/native_scorer_transfer'/family.upper()/scope
        for rank in range(16):
            root=folder/f'rank{rank:02d}'
            if (root/'COMPLETE.json').exists():continue
            path=root/'LIVE.json'
            if path.exists():progress.append(dict(source=str(path),**read(path)))
    elif original_task=='b13_r169_no_score_scene_FH':
        base=ROOT/'supplement_20261106_e2e/no_scorer_visual_memory'
        for family in ['IL','RL']:
            for m in read(base/family/'CONFIG.json')['models']:
                cfg=read(m['own_config']['path']);folder=Path(cfg['workflow_root'])/'scorers'/cfg['name']/'formal'
                if (folder/'COMPLETE.json').exists():continue
                if (folder/'LIVE.json').exists():progress.append(dict(source=str(folder/'LIVE.json'),**read(folder/'LIVE.json')))
    elif original_task=='b13_r172_candidate_order_full16':
        base=ROOT/'supplement_20261106_e2e/candidate_order_check/FORMAL'
        for rank in range(16):
            root=base/f'rank{rank:02d}'
            if (root/'COMPLETE.json').exists():continue
            if (root/'LIVE.json').exists():progress.append(dict(source=str(root/'LIVE.json'),**read(root/'LIVE.json')))
    elif original_task=='b13_untrained_aux_FH':
        base=ROOT/'supplement_20261106_e2e/RL_untrained_auxiliary'
        for config in read(base/'PREPARATION.json')['scorer_configs']:
            cfg=read(config);folder=Path(cfg['workflow_root'])/'scorers'/cfg['name']/'formal'
            if (folder/'COMPLETE.json').exists():continue
            path=folder/'LIVE.json'
            if path.exists():progress.append(dict(source=str(path),**read(path)))
    elif '--config' in spec.get('arguments',[]):
        args=spec['arguments'];cfg=read(args[args.index('--config')+1]);wf=Path(cfg['workflow_root'])
        if task.endswith('_A'):
            folder=wf/'runs'/cfg['name']/'formal'
            for epoch in range(1,5):
                if (folder/f'epoch{epoch}/COMPLETE.json').exists():continue
                path=folder/f'epoch{epoch}/LIVE.json'
                if path.exists():progress.append(dict(source=str(path),**read(path)))
        elif task.endswith('_pred'):
            for rank in range(16):
                root=wf/'predictions'/cfg['name']/f'formal/rank{rank:02d}'
                if (root/'COMPLETE.json').exists():continue
                if (root/'LIVE.json').exists():progress.append(dict(source=str(root/'LIVE.json'),**read(root/'LIVE.json')))
    return progress


def main():
    alerted=set()
    while True:
        now=datetime.datetime.now(datetime.timezone.utc);nodes=[];events=[]
        allowed=read(W/'1102-single_front_repair_advancement_batch12/resources/POOL_EFFECTIVE.json')['allowed_pods']
        for pod in allowed:
            path=POOL/'nodes'/pod/'LIVE.json'
            if not path.exists():continue
            node=read(path);task=node.get('task');rows=[]
            if node.get('status')=='COMPUTING' and task and task.startswith('b13_'):
                rows=inspect_progress(task)
                for row in rows:
                    age=(now-datetime.datetime.fromisoformat(row['time'])).total_seconds()
                    if age>900:events.append(dict(type='COMPUTE_PROGRESS_STALE',task=task,pod=pod,source=row['source'],age_seconds=age))
            nodes.append(dict(pod=pod,status=node.get('status'),task=task,observed_progress_records=len(rows),
                minimum_done=min([r.get('done',r.get('step',0)) for r in rows],default=None)))
        batch15=None;parent=B15/'logs/PREPARATION_LIVE.json'
        if parent.exists() and not (B15/'acceptance/FINAL_ACCEPTANCE.json').exists():
            state=read(parent);paths=[parent,Path(state['log'])]
            stage=state['stage']
            if stage=='neutral_features':paths.append(B15/'cache/neutral_v1/shard00/LIVE.json')
            if stage=='discovery':paths.append(B15/'logs/SEARCH_LIVE.json')
            paths=[p for p in paths if p.exists()]
            newest=max(p.stat().st_mtime for p in paths);age=now.timestamp()-newest
            batch15=dict(stage=stage,pid=state['pid'],last_progress_age_seconds=age,log=state['log'])
            if age>1800:events.append(dict(type='B15_PROGRESS_STALE',stage=stage,age_seconds=age,log=state['log']))
        atomic(DEST/'CURRENT.json',dict(status='MONITORING_REAL_PROGRESS',time=stamp(),pid=os.getpid(),nodes=nodes,B15=batch15))
        fresh=[event for event in events if json.dumps(event,sort_keys=True).split('age_seconds')[0] not in alerted]
        if fresh:
            atomic(DEST/'EVENT.json',dict(time=stamp(),events=fresh));print('RESEARCH_PROGRESS_REVIEW_REQUIRED',json.dumps(fresh),flush=True);return
        time.sleep(60)


if __name__=='__main__':main()
