"""Quantify recording-level selection sensitivity across the enumerated native trials."""
import csv
from hashlib import file_digest
import json
from pathlib import Path
import numpy as np
from six_components import T, rows

LEDGER=T/'results/evening-scorecard/target-selection'
OUT=T/'results/evening-scorecard/closed-deployment/target-family-sensitivity.json'

def main():
    with (LEDGER/'official-navtest.csv').open() as f:
        trials=list(csv.DictReader(f))
    with (LEDGER/'official-navtest.csv').open('rb') as f:
        ledger_sha=file_digest(f,'sha256').hexdigest()
    assert ledger_sha==json.loads((LEDGER/'summary.json').read_bytes())['table_sha256']
    place=T/'runtime/edge-local-consensus/official/TEST'
    roster,_,_=rows(place/'native-v2','behavior-pull-e80-r400')
    tokens=sorted(roster)
    keys,index,counts=np.unique([roster[t]['log_name'].rsplit('_',2)[0] for t in tokens],return_inverse=True,return_counts=True)
    assert len(keys)==44 and len(tokens)==12146
    boot=np.random.default_rng(271718).multinomial(len(keys),np.full(len(keys),1/len(keys)),size=10000)
    results={};deviations=[]
    for protocol in ('v1','v2'):
        reference,baseline,base_hash=rows(place/f'native-{protocol}','behavior-pull-e80-r400')
        base=np.array([100*float(reference[t]['score']) for t in tokens])
        subset=[k for k in trials if k['protocol']==protocol];by_prediction={}
        for it in subset:
            by_prediction.setdefault(it['forecast_sha256'],it)
        names=[];scores=[];indices=[]
        for pred,stratum in sorted(by_prediction.items()):
            directory=(T/stratum['receipt']).parent
            d,expected,actual=rows(directory,stratum['arm'])
            if set(d)!=set(roster) or actual!=pred:
                raise ValueError(f"Native forecast membership changed for {stratum['arm']}")
            if protocol=='v2':
                assert all(d[t]['log_name']==roster[t]['log_name'] for t in tokens)
            val=np.array([100*float(d[t]['score']) for t in tokens])
            assert np.isclose(expected,val.mean(),atol=1e-8,rtol=0)
            names.append(stratum['family']+' / '+stratum['arm']);scores.append(val.mean());indices.append(np.bincount(index,weights=val-base))
        totals=np.column_stack(indices)
        differences=totals.sum(0)/len(tokens)
        assert np.allclose(differences,np.array(scores)-baseline,atol=1e-8,rtol=0)
        picked=np.argmax(totals.sum(0)-totals,axis=1)
        hold=baseline+totals[np.arange(len(keys)),picked].sum()/len(tokens)
        ratio=(boot@totals)/(boot@counts)[:,None]
        deviations.append(np.abs(ratio-differences).max(1))
        best=int(np.argmax(scores))
        results[protocol]={'enrolled_arm_evaluations':len(subset),'distinct_predictions':len(scores),
                           'baseline_source_gated':baseline,'source_gated_hash':base_hash,'highest':{'arm':names[best],'score':scores[best],
                           'difference':differences[best],'pointwise_ci95':np.quantile(ratio[:,best],[.025,.975]).tolist()},
                           'leave_one_recording_out_score':float(hold),'observed_max_minus_leave_one_out':float(scores[best]-hold),
                           'selected_on_other_43_recordings':{names[int(i)]:int(n) for i,n in zip(*np.unique(picked,return_counts=True))},
                           'bootstrap_names':names}
    critical=float(np.quantile(np.maximum.reduce(deviations),.95))
    for v in results.values():
        delta=v['highest']['difference'];v['highest']['simultaneous_ci_against_pre_target_source_gate']=[delta-critical,delta+critical]
    OUT.write_text(json.dumps({'scope':'Retrospective stability of a finite already-observed adaptive collection. No new independent test set or physical scene-mixing policy.',
                   'table_sha256':ledger_sha,'recordings':len(keys),'scenes':len(tokens),'draws':10000,'seed':271718,
                   'simultaneous_unstudentized_radius':critical,'protocols':results},indent=2)+'\n')
    print(json.dumps({k:{a:b for a,b in v.items() if a!='bootstrap_names'} for k,v in results.items()},indent=2))
if __name__=='__main__':
    main()

