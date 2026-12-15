"""Audit full corrected-heading policies and selection uncertainty on a common 436-episode roster."""
import csv
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
from pathlib import Path
import sys
import numpy as np

TASK=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(TASK/'src/edge_evening'))
from hug_pairs import episode

OUT=TASK/'results/evening-scorecard/closed-deployment'
ROOT=TASK/'runtime/edge-evening/hugsim/corrected_heading_v1'
REPEATS=TASK/'runtime/edge-target-explore/six-hard-closure/same-hardware/four-runs.json'
JOINT='proposal-ensemble-se2-mean'
CONTROL='six-hard-mean'


def hash_file(path):
    with path.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def run(path):
    raw=read(path);arm=raw['arm']
    if (raw['controller'],raw['scenes'],raw['reconstructions'],raw['devices'])!=('corrected_heading_v1',436,81,16):
        raise ValueError('Full family requires an exact corrected-heading native population')
    rows=dict(episode(p) for p in sorted((path.parent/'episodes'/arm).glob('*/*/accepted.json')))
    names=sorted(rows)
    identity=[tuple(rows[t][k] for k in ('first','seed','session_seed','controller','reconstruction','scenario')) for t in names]
    scores=np.array([rows[t]['metrics']['hdscore'] for t in names])
    if len(names)!=436 or abs(scores.mean()-raw['scores']['hdscore'])>1e-11:
        raise ValueError(f'Incorrect native HD aggregate for {arm}')
    return arm,names,identity,scores,{'arm':arm,'native':str(path.relative_to(TASK)),'sha256':hash_file(path),'mean':float(scores.mean())}


def main():
    original=sorted(ROOT.glob('*/full/complete.json'))
    registered=read(REPEATS)['complete_native_executions']
    additional=[(TASK/registered[k]['path']) for k in ('B_repeat','hard_same_node')]
    assert all(hash_file(p)==registered[k]['sha256'] for p,k in zip(additional,('B_repeat','hard_same_node'),strict=True))
    n=len(original)
    assert n>=28 and len(set(original+additional))==n+2
    with ThreadPoolExecutor(max_workers=6) as pool:
        results=list(pool.map(run,original+additional))
    primary=results[0]
    traces={};evidence=[]
    for i,(arm,names,identity,score,record) in enumerate(results):
        assert names==primary[1] and identity==primary[2]
        traces.setdefault(arm,[]).append(score)
        record['execution']='initial' if i<n else 'registered repeat'
        evidence.append(record)
    assert len(traces)==n and {k for k,v in traces.items() if len(v)==2}=={JOINT,CONTROL}
    ids=primary[1];groups,index,count=np.unique([v[4] for v in primary[2]],return_inverse=True,return_counts=True)
    assert len(groups)==81
    samples=np.random.default_rng(271160).multinomial(81,np.full(81,1/81),size=10000)
    names=sorted(traces)
    matrix=np.stack([np.mean(traces[k],axis=0) for k in names])
    delta=matrix-matrix[names.index(CONTROL)]
    tilt=np.column_stack([np.bincount(index,weights=x) for x in delta])
    point=delta.mean(1)
    boot=(samples@tilt)/(samples@count)[:,None]
    critical=float(np.quantile(np.abs(boot-point).max(1),.95))
    candidate={}
    for i,arm in enumerate(names):
        candidate[arm]={'full_mean':float(matrix[i].mean()),'executions':len(traces[arm]),
                        'difference_from_same_six_joint_hard':float(point[i]),'pointwise_ci95':np.quantile(boot[:,i],[.025,.975]).tolist(),
                        'finite_family_ci95':([float(point[i]-critical),float(point[i]+critical)] if arm!=CONTROL else [0.,0.])}
    sheet=OUT/'complete-hug-family.csv'
    with sheet.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=evidence[0].keys())
        writer.writeheader();writer.writerows(evidence)
    result={'scope':'Full corrected-heading G2 runs in the primary native archive plus the two separately registered joint-score repeats. The roster contains controls and previously screened or target-informed readouts. Each policy is averaged over all its available registered executions before comparison.',
            'episodes':len(ids),'reconstructions':len(groups),'policies':len(names),'executions':len(results),'bootstrap_draws':10000,'seed':271160,
            'reference':CONTROL,'pointwise_and_finite_family_are_conditional_on_fitted_policies_and_observed_runs':True,
            'simultaneous_radius':critical,'exposure_list_sha256':hash_file(sheet),'scores':candidate}
    (OUT/'complete-hug-family.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(n,len(results),critical,candidate[JOINT],[(k,v['full_mean']) for k,v in candidate.items() if v['full_mean']>=.45])
    
if __name__=='__main__':
    main()
