"""Local CPU pilot and resumable selection of verified experts."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor,as_completed
from functools import lru_cache
from itertools import islice,zip_longest
import argparse,traceback,os,time
from common import *
import geometry
from templates import Host
from geometry import Scene
from native import NativeVerifier
from planner import search
from inventory import stats

@lru_cache(1)
def native():
    geometry.road_map=lru_cache(4)(geometry.road_map.__wrapped__)
    return NativeVerifier(ROOT/'metric-cache')

def evaluate(case):
    s=Scene(case['log'],case['index'])
    if s.origin['token']!=case['token'] or s.time_us!=case['t0_us']:raise RuntimeError('Misaligned source')
    source=case['stage3_source']
    h=Host(s)
    if not s.origin.get('roadblock_ids') and not case.get('inferred_roadblock'):
        return None,dict(reason='missing_navigation')
    model=native()
    ref,score=model.context(case)
    old=case.get('poses_local')
    picked,report=search(h,case,ref,score,real=source=='real')
    if picked is None and source=='real' and report['reason'] in ('no_verified_path','no_kinematics') and case.get('allow_relabel'):
        # Only use the same visible data. Re-label if a safer feasible plan exists.
        modified=dict(case,relabel_only=True,stage3_source='relabel')
        revised,alt=search(h,modified,ref,score)
        alt['human_rejection']=report
        if revised is not None:picked,report=revised,alt
    if picked:
        report['before']=stats(old) if old is not None else None
        report['after']=stats(picked['poses_local'])
        report['source']=stats(picked['original_poses_local'])
    return picked,report

def run(task):
    root,number,batch,version=task
    shard=root/'shards'/f'{number:05d}.json'
    signature=hashlib.sha256((version+json.dumps(batch,sort_keys=True)).encode()).hexdigest()
    if shard.exists():
        result=read(shard)
        if signature!=result['signature']:raise ValueError('Do not mix different runs in '+str(shard))
        return len(batch),len(result['ok']),len(result['errors'])
    accepted=[];checks=[];errors=[]
    for c in batch:
        try:
            picked,report=evaluate(c)
        except (ValueError,AssertionError,RuntimeError,IndexError,OSError,KeyError,ArithmeticError) as e:
            errors.append(dict(key=c['sample_id'],message=str(e)[:300],trace=traceback.format_exc()[-600:]))
            picked=None;report={'reason':'error_'+type(e).__name__}
        if picked:accepted.append(picked)
        checks.append(dict(key=c['sample_id'],category=c['event']['kind'],source_type=c['stage3_source'],**report))
    save_json(shard,dict(signature=signature,ok=accepted,checks=checks,errors=errors))
    return len(batch),len(accepted),len(errors)

def collect(root):
    totals=Counter();rejections=Counter();modes=Counter();by=defaultdict(list);errors=[];source=Counter()
    accepted=[];checks=[]
    for file in sorted((root/'shards').glob('*.json')):
        job=read(file)
        errors.extend(job['errors'])
        accepted.extend(job['ok'])
        for r in job['checks']:
            checks.append(r);totals[r['category']]+=1
            if 'winner' not in r:rejections[r['reason']]+=1
            else:by[r['category']].append(r)
    for row in accepted:
        modes[row['selected']['family']]+=1;source[row['stage3_source']]+=1
    emit(root/'accepted.jsonl',accepted)
    emit(root/'checks.jsonl',checks)
    points=[r for r in checks if r.get('winner')]
    def brief(values):
        old=[r for r in values if r['before'] is not None]
        return dict(accepted=len(values),paired=len(old),prior_stopped=sum(r['before']['stopped'] for r in old),
          now_stopped_paired=sum(r['after']['stopped'] for r in old),stopped=sum(r['after']['stopped'] for r in values),
          raw_turns=sum(abs(r['source']['turn'])>30 for r in values),turns=sum(abs(r['after']['turn'])>30 for r in values),
          winners=Counter(r['winner'].split('_')[0] for r in values))
    summary=dict(examined=len(checks),accepted=len(points),rejected=rejections,source=source,winners=modes,
                 overall=brief(points),by_category={c:dict(examined=totals[c],**brief(by[c])) for c in totals},errors=len(errors))
    save_json(root/'summary.json',summary);save_json(root/'errors.json',errors)
    print('DONE',summary['overall'],source,'reasons',rejections,'errors',len(errors),flush=True)
    return summary

def main():
    p=argparse.ArgumentParser()
    p.add_argument('name');p.add_argument('--input',type=Path);p.add_argument('--workers',type=int,default=3)
    p.add_argument('--chunk',type=int,default=10);p.add_argument('--collect',action='store_true')
    args=p.parse_args()
    root=ROOT/args.name;root.mkdir(exist_ok=True,parents=True)
    if args.collect:collect(root);return
    rows=list(lines(args.input))
    if not rows or len({r['sample_id'] for r in rows})!=len(rows):raise ValueError('Duplicate or empty job')
    versions={f:digest(TASK/'code/phase3'/f) for f in ['native.py','planner.py','solve.py','parking.py']}
    meta=dict(script=versions,inputs=digest(args.input),n=len(rows),chunk=args.chunk)
    if (root/'config.json').exists() and read(root/'config.json')!=meta:raise ValueError('Run specification changed')
    save_json(root/'config.json',meta)
    order=sorted(rows,key=lambda r:(r['map'],r['log'],r['index']))
    jobs=[(root,k//args.chunk,order[k:k+args.chunk],json.dumps(versions,sort_keys=True)) for k in range(0,len(order),args.chunk)]
    seen=passed=failed=0;start=time.monotonic()
    with ProcessPoolExecutor(args.workers) as pool:
        futures=[pool.submit(run,task) for task in jobs]
        for f in as_completed(futures):
            n,ok,bad=f.result()
            seen+=n;passed+=ok;failed+=bad
            if seen%50<args.chunk or seen<=50 or seen==len(rows):
                print('SOLVED',seen,len(rows),'ACCEPTED',passed,'ERRORS',failed,'SECONDS',round(time.monotonic()-start,1),flush=True)
            if seen>=20 and failed>seen*.7:
                for left in futures:left.cancel()
                raise RuntimeError('Systematic scorer errors')
    collect(root)
if __name__=='__main__':main()
