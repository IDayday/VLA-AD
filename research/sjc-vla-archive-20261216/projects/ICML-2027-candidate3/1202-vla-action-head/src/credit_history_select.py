"""Freeze the history weight of each frame-local VLA on the complete six-recording development set."""
from datetime import datetime,timezone
import sys
import numpy as np
from credit_action_scores import FAMILIES
from credit_history_combine import GRID,PATHS,SELECT,label
from credit_inertia_select import no_ec
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha
sys.path.insert(0,str(ROOT/'src/native'))
import paired_native as pair


def main():
    out=ROOT/'evidence/native/credit-history-v1/TUNE-dev';run=PATHS/'TUNE-dev';rc=read(out/'PASS.json')
    if rc['status']!='PASS' or read(run/'PASS.json')['policies']!=250:raise ValueError('Selection requires all 250 matched development policies')
    scope='tune-dev';raw={};means={}
    for v in ('v1.1','v2.2'):
        sp,tok,cases,mp,sessions,prov=pair.cohort(scope,v)
        fields=pair.score.V1_FIELDS if v=='v1.1' else pair.score.V2_FIELDS
        allnames=[p['name'] for p in read(run/'policies.json')['policies']]
        spec=pair.native_rows(out/v,allnames,sp,v,tok)
        for record in spec:
            frame=pair.load_scores(record,tok,cases,fields,False).loc[tok,list(fields)]
            raw.setdefault(record['name'],{})['pdms' if v=='v1.1' else 'epdms']=float(frame['score'].mean())
            if v=='v2.2':raw[record['name']]['noec']=float(no_ec(frame).mean())
    groups={'base':['base']}
    for kind in FAMILIES:
        groups[kind]=[f'{kind}-s{s}' for s in (1202,1203,1204)]
        groups[kind+'-ensemble']=[kind+'-ensemble']
    choices={}
    for k,names in groups.items():
        curve=[]
        for b in GRID:
            row={m:float(np.mean([raw[label(n,b)][m] for n in names])) for m in ('pdms','epdms','noec')}
            if not curve:baseline=row
            row={**row,'beta':b,'valid':bool(row['pdms']>=baseline['pdms']-.001-1e-12 and row['noec']>=baseline['noec']-.001-1e-12)}
            curve.append(row)
        means[k]=curve
        choices[k]=max((x for x in curve if x['valid']),key=lambda t:(t['epdms'],-t['beta']))
    original=read(ROOT/'evidence/credit_inertia/TUNE-dev-selection.json')
    if choices['base']['beta']!=original['selected']['history-previous-vla']['constrained_beta']:
        raise ValueError('The strongest ordinary baseline was not reproduced')
    controls={}
    for suffix in ('','-ensemble'):
        keys=['base']+[f+suffix for f in FAMILIES if f!='joint']
        controls['strongest'+suffix]=max(keys,key=lambda k:(choices[k]['epdms'],-choices[k]['beta'],k))
    state={'status':'PASS','split':scope,'rows':len(tok),'recordings':len(set(sessions[t] for t in tok)),
            'choices':choices,'strong_comparator':controls,'development_grid':means,
            'registration_sha':sha(ROOT/'notes/credit-with-history-contract.md'),'native_sha':sha(out/'PASS.json')}
    SELECT.parent.mkdir(parents=True,exist_ok=True)
    if SELECT.exists() and read(SELECT)!=state:raise ValueError('Selection changed after lock')
    if not SELECT.exists():atomic_json(SELECT,state)
    print('frozen',sha(SELECT),controls,flush=True)


if __name__=='__main__':main()
