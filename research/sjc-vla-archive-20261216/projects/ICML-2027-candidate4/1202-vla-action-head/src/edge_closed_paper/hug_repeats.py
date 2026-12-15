"""Estimate reconstruction-paired effects for every completed, registered full HUG repeat."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
from pathlib import Path
import sys
import numpy as np

TASK=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(TASK/'src/edge_evening'))
from hug_pairs import episode

def metadata(path):
    with path.open('rb') as f:
        checksum=file_digest(f,'sha256').hexdigest()
    return {'path':str(path.relative_to(TASK)),'sha256':checksum}

def read(path):
    return json.loads(path.read_bytes())

def main():
    root=TASK/'runtime/edge-target-explore/six-hard-closure'
    receipts=read(root/'closed-loop-paired.json')['three_native_runs']
    common=root/'same-hardware/hard-replay/corrected_heading_v1/six-hard-mean/full/complete.json'
    if common.is_file():
        receipts['same_node_hard']=metadata(common)
    runs={}
    for name,stamp in receipts.items():
        p=TASK/stamp['path'];assert metadata(p)==stamp
        n=read(p);assert (n['scenes'],n['reconstructions'],n['devices'])==(436,81,16)
        with ThreadPoolExecutor(8) as pool:
            rows=dict(pool.map(episode,sorted((p.parent/'episodes'/n['arm']).glob('*/*/accepted.json'))))
        assert len(rows)==436;runs[name]=rows
    ids=sorted(runs['original_B']);base=runs['original_B']
    ids_match=('first','seed','reconstruction','scenario','controller')
    for run in runs.values():
        assert set(run)==set(ids) and all(run[t][k]==base[t][k] for t in ids for k in ids_match)
    names,ind,size=np.unique([base[k]['reconstruction'] for k in ids],return_inverse=True,return_counts=True)
    assert len(names)==81
    rnd=np.random.default_rng(271160).multinomial(81,np.full(81,1/81),size=10000)
    def est(x):
        draws=rnd@np.bincount(ind,weights=x)/(rnd@size)
        return {'mean':float(x.mean()),'ci95':np.quantile(draws,[.025,.975]).tolist()}
    scores={tag:np.array([run[t]['metrics']['hdscore'] for t in ids]) for tag,run in runs.items()}
    b=(scores['original_B']+scores['independent_B'])/2
    baseline_file=TASK/'runtime/edge-target-explore/hug-native-quality/scenes.json'
    baseline=read(baseline_file)['actual_scenes']
    for name in ('anchor-bc-mean-joint-a33','anchor-bc-mean-pure-control','expert'):
        rated=baseline[name]
        assert set(rated)==set(ids) and all(rated[t]['identity'][k]==base[t][k] for t in ids for k in ids_match)
        scores[name]=np.array([rated[t]['hd'] for t in ids])
    contrasts={k:est(b-s) for k,s in scores.items() if k not in ('original_B','independent_B')}
    if 'same_node_hard' in scores:
        contrasts['two_B_mean_minus_two_hard_mean']=est(b-(scores['hard']+scores['same_node_hard'])/2)
        contrasts['hard_same_node_minus_hard_other_node']=est(scores['same_node_hard']-scores['hard'])
    delta=scores['independent_B']-scores['original_B']
    data={'scope':'The same 436 episodes and 81 reconstructions. Intervals are conditional on the available fixed-seed executions.',
          'runs':receipts,'baseline_episode_archive':metadata(baseline_file),'draws':10000,'seed':271160,
          'first_B':est(scores['original_B']),'repeated_B':est(scores['independent_B']),'mean_B':est(b),
          'repeat_minus_first_B':est(delta),'B_repeat_variation':{'mean_episode_absolute_HD_difference':float(np.abs(delta).mean()),
          'episodes_differing_by_more_than_0.02':int((np.abs(delta)>.02).sum())},
          'B_mean_minus_each_reference':contrasts}
    dest=TASK/'results/evening-scorecard/closed-deployment/hug-registered-repeat-effects.json'
    dest.write_text(json.dumps(data,indent=2)+'\n');print(data['mean_B'],data['B_repeat_variation'],contrasts)
if __name__=='__main__':main()

