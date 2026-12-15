"""Replay additional expert responses against the same accepted edit and source history."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

from geometry import EGO_FRONT, Scene, save_json
from native_eval import NativeVerifier
from plan_expert import choose
from prepare_inputs import TASK
from templates import Host


@lru_cache(maxsize=1)
def scorer():
    return NativeVerifier(TASK/'work/metric-cache')


def refine(case):
    prior=case['selected']
    record=dict(sample_id=case['sample_id'],category=case['event']['kind'],
                status='RETAINED',previous=prior['name'],previous_progress_m=prior['progress_m'],
                previous_score=prior['native_metrics']['pdm_score'])
    if case['event']['choice']=='bypass':
        return case,dict(record,reason='existing_legal_bypass')
    try:
        host=Host(Scene(case['log'],case['index']))
        constraints=dict(case['event'])
        stations=[s for s in host.stop_control_stations if 0.<=s<=constraints['distance']+1.]
        if stations:
            first=min(stations)
            record['mapped_stop_control_station_m']=first
            if first<=EGO_FRONT+.4:
                return case,dict(record,reason='already_at_mapped_control')
            constraints['rule_stop_distance']=min(constraints.get('rule_stop_distance',float('inf')),
                                                  first-EGO_FRONT-.4)
        geometry,reason=choose(host,constraints,case['actors'],approach=True)
        if geometry is None:
            return case,dict(record,reason=reason)
        if max(row['progress_m'] for row in geometry['candidates'])<prior['progress_m']+1.:
            return case,dict(record,reason='no_material_progress_change')
        proposed=dict(case,**geometry)
        chosen,native=scorer().evaluate(proposed)
    except (OSError,ValueError,LookupError,AssertionError) as error:
        return case,dict(record,reason=type(error).__name__,details=str(error))
    if chosen is None:
        return case,dict(record,reason=native.get('reason'),native=native)
    updated=chosen['selected']
    score=updated['native_metrics']['pdm_score']
    if score+1e-8<record['previous_score'] or updated['progress_m']<prior['progress_m']+1.:
        return case,dict(record,reason='no_native_safe_label_improvement',native=native)
    # Keep the render and provenance identical. Only the trajectory supervision changes.
    result=dict(case,selected=updated,poses_local=chosen['poses_local'])
    return result,dict(record,status='UPDATED',selected=updated['name'],progress_m=updated['progress_m'],
                       score=score,native=native)


def refine_resumable(job):
    case,directory,policy=job
    path=directory/f'{case["sample_id"]}.json'
    signature=sha256(json.dumps([case,policy],sort_keys=True).encode()).hexdigest()
    if path.is_file():
        previous=json.loads(path.read_text())
        if previous['signature']==signature:
            return dict(case,**previous['changes']),previous['review']
    updated,review=refine(case)
    changes={key:updated[key] for key in ('selected','poses_local')} if review['status']=='UPDATED' else {}
    if 'details' not in review:
        save_json(path,dict(signature=signature,changes=changes,review=review))
    return updated,review


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('selection',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    cases=json.loads(args.selection.read_text())
    if not cases or len({case['sample_id'] for case in cases})!=len(cases):
        raise ValueError('Expected a nonempty cohort with unique edit identities')
    code=Path(__file__).resolve().parent
    policy=[sha256((code/file).read_bytes()).hexdigest() for file in
            ('refine_expert.py','plan_expert.py','native_eval.py','recorded_route.py','templates.py')]
    directory=args.output.parent/(args.output.stem+'-checks')
    directory.mkdir(parents=True,exist_ok=True)
    jobs=((case,directory,policy) for case in cases)

    def collect(results):
        updated=[]; reviews=[]
        for row,review in results:
            updated.append(row); reviews.append(review)
            if len(reviews)%50==0:
                print(f'EXPERT_REPLAY {len(reviews)}/{len(cases)}',flush=True)
        return updated,reviews

    if args.workers==1:
        updated,reviews=collect(map(refine_resumable,jobs))
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            updated,reviews=collect(pool.map(refine_resumable,jobs,chunksize=2))
    save_json(args.output,updated)
    save_json(args.output.with_suffix('.summary.json'),dict(
        status='PASS',samples=len(cases),disposition=Counter(row['status'] for row in reviews),
        updated_by_category=Counter(row['category'] for row in reviews if row['status']=='UPDATED'),
        reviews=reviews))
    print(f'REFINED {sum(row["status"]=="UPDATED" for row in reviews)}/{len(cases)} expert labels',flush=True)


if __name__=='__main__':
    main()
