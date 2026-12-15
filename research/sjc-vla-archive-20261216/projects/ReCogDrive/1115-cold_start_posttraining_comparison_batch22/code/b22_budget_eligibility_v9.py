"""Freeze budget eligibility using costs/update only. Never reads any TUNE scores."""
from b22_common_v1 import *
import argparse
POOL=Path('/mnt/workspace/compute-pool/pools/main')

def first_over_flags(costs,budget):
    assert all(a<=b+1e-8 for a,b in zip(costs,costs[1:]))
    first=next((j for j,v in enumerate(costs) if v>budget),None)
    return [first is None or j<=first for j in range(len(costs))],first

def actual_cost(task_id,end_time=None):
    started=read(POOL/'claims'/task_id/'STARTED.json')
    if end_time is None:
        result=read(POOL/'results'/(task_id+'.json'));assert result['status'] in ['COMPLETE','FAILED','LOST'],('unknown_end_time',task_id,result['status'])
        end_time=result['time']
    seconds=(datetime.datetime.fromisoformat(end_time)-datetime.datetime.fromisoformat(started['time'])).total_seconds()
    assert seconds>=0
    return len(started['allocation']['devices'])*seconds/3600

def main(group,output=None):
    slug=group.lower().replace('-','_');folder=ROOT/'runs'/group/'FORMAL_V1/formal/checkpoints'
    points=[]
    for p in folder.glob('*.json'):
        d=read(p);points.append((d['completed_updates'],d,p))
    points.sort(key=lambda v:v[0]);assert points
    curve=[];cumulative_validation=0.;training_tasks=[]
    for p in (ROOT/'resources/submissions').glob('*.json'):
        ident=p.stem
        definition=POOL/'tasks'/(ident+'.json')
        if not definition.exists():
            candidates=[v for v in read(ROOT/'resources/SUPERSEDED_TASKS_V6.json')['records'] if v['old']==ident]
            assert len(candidates)==1,('missing_definition',ident)
            archive=candidates[0]['archive'];definition=Path(archive['path']);assert sha(definition)==archive['sha256']
        task=read(definition);args=task['argv']
        if '--group' not in args or args[args.index('--group')+1]!=group:continue
        if '--trial' in args and args[args.index('--trial')+1]=='FORMAL_V1' and '--scope' in args and args[args.index('--scope')+1]=='formal':
            s=POOL/'claims'/ident/'STARTED.json'
            if s.exists():training_tasks.append((read(s)['time'],ident))
    training_tasks.sort()
    initial=next(v for v in read(ROOT/'resources/INITIAL_TASK_GRAPH_V1.json')['routes'] if v['group']==group)
    prep=actual_cost(initial['cold_formal']);first_over=None;budget=read(ROOT/'manifests/G1_REFERENCE_V1.json')['budget_GPU_hours']
    for update,checkpoint,path in points:
        infer=slug+f'_formal_TUNE_U{update:08d}_predictions_v1'
        score=slug+f'_formal_TUNE_U{update:08d}_scores_v1'
        mapping=read(ROOT/'resources/SUPERSEDED_TASKS_V6.json')['mapping']
        score=mapping.get(score,score)
        if not (POOL/'tasks'/(score+'.json')).exists():
            score=next((v for v in [score[:-2]+'v3',score[:-2]+'v2',score] if (POOL/'tasks'/(v+'.json')).exists()),None)
        if score is None:break
        if not (POOL/'results'/(infer+'.json')).exists() or not (POOL/'results'/(score+'.json')).exists():break
        assert read(POOL/'results'/(infer+'.json'))['status']=='COMPLETE'
        assert read(POOL/'results'/(score+'.json'))['status']=='COMPLETE'
        # No official score artifact is opened here. Process completion alone is
        # not scientific acceptance; the separate selection program checks it.
        cumulative_validation+=actual_cost(infer)
        source_task=Path(checkpoint['weights']['path']).stem[10:]
        assert any(ident==source_task for _,ident in training_tasks)
        source_start=next(t for t,ident in training_tasks if ident==source_task)
        previous=[ident for t,ident in training_tasks if t<source_start]
        for ident in previous:
            assert read(POOL/'results'/(ident+'.json'))['time']<=source_start,('overlapping_formal_segments',ident,source_task)
        before=sum(actual_cost(ident) for ident in previous)
        receipt=ROOT/'runs'/group/'FORMAL_V1/formal/attempts'/source_task/'COMPLETE.json'
        endpoint=read(receipt)['completed_updates'] if receipt.exists() else None
        tail=actual_cost(source_task) if endpoint==update and (POOL/'results'/(source_task+'.json')).exists() else actual_cost(source_task,checkpoint['time'])
        cost=prep+before+tail+cumulative_validation
        if first_over is None and cost>budget:first_over=update
        eligible=first_over is None or update<=first_over
        curve.append(dict(update=update,checkpoint=ref(path),weights=checkpoint['weights'],preparation_GPU_hours=prep,
            training_prefix_GPU_hours=before+tail,previous_formal_segments_including_failed=previous,
            all_prescribed_TUNE_prefix_GPU_hours=cumulative_validation,
            cumulative_construction_GPU_hours=cost,eligible=eligible,first_over_boundary=update==first_over))
        if first_over is not None:break
    if not curve:
        print('BUDGET_PREFIX_NOT_YET_READY',group,flush=True);return
    cfg=read(ROOT/'configs'/group/'FORMAL_V1.json')
    expected={u for u in set(cfg['checkpoints'])|set(range(cfg['updates_per_epoch'],curve[-1]['update']+1,cfg['updates_per_epoch'])) if u<=curve[-1]['update']}
    assert expected=={r['update'] for r in curve}
    assert all(a['cumulative_construction_GPU_hours']<=b['cumulative_construction_GPU_hours']+1e-8 for a,b in zip(curve,curve[1:]))
    flags,index=first_over_flags([v['cumulative_construction_GPU_hours'] for v in curve],budget)
    assert flags==[v['eligible'] for v in curve]
    save(Path(output) if output else ROOT/'selection'/group/'BUDGET_ELIGIBILITY_V1.json',dict(status='FROZEN_B22_BUDGET_FIRST_OVER_PREFIX' if first_over is not None else 'SNAPSHOT_B22_BUDGET_COST_PREFIX',time=stamp(),group=group,
        permanent_budget_candidate_set=first_over is not None,independent_of_sufficient_course_completion=True,budget_GPU_hours=budget,points=curve,first_over_update=first_over,E0_allowed=True,
        read_TUNE_scores=False,read_TEST_scores=False,no_overrun_percentage_cap=True,
        failed_or_archived_formal_segment_actual_cost_not_discarded=True,
        later_points_after_first_over_never_eligible=True,
        checkpoint_prefix_excludes_future_training_but_full_course_cost_reported_separately=True))
    print('B22_BUDGET_ELIGIBILITY_FROZEN',group,first_over,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--group',required=True);p.add_argument('--output',required=True);a=p.parse_args();main(a.group,a.output)
