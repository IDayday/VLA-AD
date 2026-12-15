"""Score one-encoding student variants under their own deployed trajectories on independent recordings."""
import sys
import numpy as np
from hidden_plan_train import MODES,SEEDS
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha

sys.path.insert(0,str(ROOT/'src/native'))
import paired_native as pn


def main():
    native=ROOT/'evidence/native/hidden-plan-dev-v1'
    lock=ROOT/'evidence/hidden-plan-v1/selection.json'
    frozen=read(lock)
    if read(native/'PASS.json')['status']!='PASS' or frozen['status']!='PASS':
        raise ValueError('The complete native population and selected readouts are required')
    names=['student-base']+[f'student-{m}-{k}' for m in MODES for k in [*(f's{s}' for s in SEEDS[:3]),'ensemble']]
    results={}
    for v in ('v1.1','v2.2'):
        split,tok,cases,group,session,roster=pn.cohort('tune-dev',v)
        if group is not None or len(tok)!=1577:
            raise ValueError('Wrong independent development population')
        units=[session[t] for t in tok]
        fields=pn.score.V1_FIELDS if v=='v1.1' else pn.score.V2_FIELDS
        arr={s['name']:pn.decode(s,tok,cases,group,fields) for s in pn.native_rows(native/v,names,split,v,tok)}
        streams={'base':[arr['student-base']]}
        for mode in MODES:
            streams[mode]=[arr[f'student-{mode}-s{s}'] for s in SEEDS[:3]]
            streams[mode+'-ensemble']=[arr['student-'+mode+'-ensemble']]
        values={k:float(np.mean(np.stack(r)[:,:,fields.index('score')])) for k,r in streams.items()}
        paired={}
        for suffix,selection in [('','singles'),('-ensemble','-ensemble')]:
            a='self_row'+suffix
            for b in dict.fromkeys(['base',frozen['strong'][selection],'teacher_row'+suffix,'teacher_action'+suffix,
                                    'soft_row'+suffix,'unary_return'+suffix,'self_return'+suffix]):
                d=pn.contrasts(streams[a],streams[b],units,fields,4000,20261202)
                paired[a+'__'+b]={m:{('control' if k=='IL' else 'control_each_stream' if k=='IL_each_stream' else k):x
                                    for k,x in stats.items()} for m,stats in d.items()}
        results[v]={'means':values,'pairwise':paired,'native_roster':roster}
    output=ROOT/'results/hidden-plan-dev-v1.json'
    atomic_json(output,{'status':'PASS','rows':len(tok),'source_recordings':len(set(units)),
                        'selected_control':frozen['strong'],'frozen':sha(lock),'native':sha(native/'PASS.json'),
                        'protocol':'one current front image and four official ego statuses','results':results})
    print('Complete independent panel',len(tok),[(v,r['means']['self_row']) for v,r in results.items()],flush=True)


if __name__=='__main__':main()
