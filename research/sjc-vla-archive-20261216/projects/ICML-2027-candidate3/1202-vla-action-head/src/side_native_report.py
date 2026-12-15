"""Test complementary-view alternatives against a matched extra front-camera read."""
import sys
import numpy as np
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha
from side_readout import MODES,SEEDS
sys.path.insert(0,str(ROOT/'src/native'))
import paired_native as pair


def main():
    native=ROOT/'evidence/native/side-camera-dev-v1'
    if read(native/'PASS.json')['status']!='PASS':raise ValueError('Missing official outputs')
    res={}
    for v in ('v1.1','v2.2'):
        sp,tok,cases,mapping,sessions,roster=pair.cohort('tune-dev',v);group=[sessions[t] for t in tok]
        fields=pair.score.V1_FIELDS if v=='v1.1' else pair.score.V2_FIELDS
        names=['side-base']+[f'side-{m}-{k}' for m in MODES for k in [*(f's{i}' for i in SEEDS),'ensemble']]
        arrays={s['name']:pair.decode(s,tok,cases,mapping,fields) for s in pair.native_rows(native/v,names,sp,v,tok)}
        arms={'base':[arrays['side-base']]}
        for m in MODES:
            arms[m]=[arrays[f'side-{m}-s{i}'] for i in SEEDS];arms[m+'-ensemble']=[arrays['side-'+m+'-ensemble']]
        score={k:float(np.asarray(v)[:,:,fields.index('score')].mean()) for k,v in arms.items()};stats={}
        for suff in ('','-ensemble'):
            for m in ('sides','panorama','swapped'):
                k=m+suff;diff=pair.contrasts(arms[k],arms['front'+suff],group,fields,4000,20261202)
                stats[k]={q:{('control' if z=='IL' else 'control_each_stream' if z=='IL_each_stream' else z):d for z,d in v.items()} for q,v in diff.items()}
        res[v]={'scores':score,'paired_to_extra_front':stats}
    eligible=[k for k in ('sides','panorama','sides-ensemble','panorama-ensemble') if res['v1.1']['paired_to_extra_front'][k]['score']['difference']>=.0025
              and res['v2.2']['paired_to_extra_front'][k]['score']['difference']>=-.002]
    atomic_json(ROOT/'results/side-camera-dev-v1.json',{'status':'PASS','eligible_scale':eligible,'versions':res,
       'rows':len(tok),'recordings':len(set(group)),'native':sha(native/'PASS.json'),'registration':sha(ROOT/'notes/complementary-cameras.md')})
    print('side camera release',eligible,flush=True)

if __name__=='__main__':main()
