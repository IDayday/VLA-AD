"""Evaluate every history approximation against what the student actually issued in the preceding frame."""
import argparse
from datetime import datetime,timezone
import numpy as np
from pack_labels import atomic_json
from policy_credit_assess import ground,measure,pair,actions
from policy_credit_panel import BASE
from hidden_plan_train import MODES,SEEDS,STRENGTH
from residual_panel import ROOT,read,sha

LEVEL=(0.,.5,1.,2.)
RUN=ROOT/'runs/hidden-plan-fit-v1';OUT=ROOT/'evidence/hidden-plan-v1'


def teacher_choice(q,edge,ec):
    pick=q.argmax(1)
    for k,(i,j) in enumerate(edge):pick[j]=(q[j].astype(float)+STRENGTH*ec[k,pick[i]]).argmax()
    return pick


def fidelity(t,q,action,pred,teacher):
    if len(pred)!=len(action):raise ValueError('Different number of seed streams')
    i,j=t['edge'].T;ee=np.arange(len(j))
    report=[]
    for a,p in zip(action,pred,strict=True):
        expected=t['ec'][ee,teacher[i]];actual=t['ec'][ee,a[i]]
        curr=a[j];before_changed=a[i]!=teacher[i]
        induced_true=(q[j]+STRENGTH*expected).argmax(1);induced_student=(q[j]+STRENGTH*actual).argmax(1)
        diff=(.125*t['gate'][j,curr]*(expected[ee,curr].astype(float)-actual[ee,curr].astype(float)))
        close=q[j].max(1,keepdims=True)-q[j]<=STRENGTH
        report.append({'previous_action_differs':float(before_changed.mean()),
              'same_response_among_different_previous':float((induced_true[before_changed]==induced_student[before_changed]).mean()) if before_changed.any() else None,
              'teacher_minus_actual_native_incoming':float(diff.mean()),'brier_teacher':float(np.square(p[j]-expected).mean()),
              'brier_student':float(np.square(p[j]-actual).mean()),'brier_student_within_score_band':float(np.square(p[j]-actual)[close].mean())})
    return report


def run(a):
    OUT.mkdir(parents=True,exist_ok=True);frozen=OUT/'selection.json'
    grids=[sha(RUN/f'wave-{i}-PASS.json') for i in (1,2)]
    if a.phase=='hold':
        lock=read(frozen)
        if lock['fits']!=grids:raise ValueError('The paired training grid changed')
        p=OUT/'first-hold.json'
        if not p.exists():atomic_json(p,{'utc':datetime.now(timezone.utc).isoformat(),'selection':sha(frozen)})
    t=ground('val' if a.phase=='select' else 'hold')
    with np.load(BASE/'TRAIN/menu.npz') as z:q=z['base'][t['index']]
    origin=measure(t,q.argmax(1)[None]);b={k:float(np.nanmean(v)) for k,v in origin.items()}
    teacher=teacher_choice(q,t['edge'],t['ec'])
    curves={};chosen={};metrics={'base':origin,'online-teacher':measure(t,teacher[None])};fidel={}
    for mode in MODES:
        preds=[]
        for seed in SEEDS[:3]:
            path=RUN/f'{mode}-s{seed}';f=path/'evaluation.npz'
            if read(path/'PASS.json')['pred_sha']!=sha(f):raise ValueError('Changed student estimates')
            with np.load(f) as z:
                lookup={k:i for i,k in enumerate(z['index'])};ix=[lookup[k] for k in t['index']]
                np.testing.assert_array_equal(z['token'][ix],t['token']);preds.append(z['probability'][ix])
        p=np.stack(preds)
        for ens in (False,True):
            k=mode+('-ensemble' if ens else '')
            if a.phase=='select':
                points=[]
                for alpha in LEVEL:
                    pred=actions(q,STRENGTH*p,alpha,ens);r=measure(t,pred)
                    v={m:float(np.nanmean(x)) for m,x in r.items()}
                    ok=v['v1']>=b['v1']-.002 and v['v2_noec']>=b['v2_noec']-.002
                    points.append({'alpha':alpha,'scores':v,'eligible':bool(ok)})
                chosen[k]=max((x for x in points if x['eligible']),key=lambda x:(x['scores']['v2'],-x['alpha']))
                curves[k]=points
            else:
                ids=actions(q,STRENGTH*p,lock['choices'][k]['alpha'],ens);metrics[k]=measure(t,ids)
                fidelity_p=p.mean(0,keepdims=True) if ens else p
                fidel[k]=fidelity(t,q,ids,fidelity_p,teacher)
    if a.phase=='select':
        strong={s or 'singles':max((m+s for m in MODES if m!='self_row'),key=lambda k:(chosen[k]['scores']['v2'],-chosen[k]['alpha'],k)) for s in ('','-ensemble')}
        result={'status':'PASS','fits':grids,'choices':chosen,'curves':curves,'strong':strong,'base':b,'selection_recordings':len(set(t['session']))}
        if frozen.exists() and read(frozen)!=result:raise ValueError('Conflicting operating points')
        if not frozen.exists():atomic_json(frozen,result)
        print(strong,flush=True);return
    tests={}
    for suffix in ('','-ensemble'):
        for ctrl in dict.fromkeys(['base','online-teacher',lock['strong'][suffix or 'singles'],'teacher_row'+suffix,
                                          'teacher_action'+suffix,'self_return'+suffix,'unary_return'+suffix]):
            a1='self_row'+suffix
            tests[a1+'__'+ctrl]=pair(metrics[a1],metrics[ctrl],t['session'])
    first=tests['self_row__'+lock['strong']['singles']]['v2'];basegain=tests['self_row__base']['v2']['difference']
    passed=first['difference']>=.0025 and first['ci95'][0]>0 and basegain>=.003
    atomic_json(OUT/'hold.json',{'status':'PASS','research_pass':bool(passed),'selection':sha(frozen),'strong':lock['strong'],'teacher_beta':.01,
          'scores':{k:{m:float(np.nanmean(v)) for m,v in r.items()} for k,r in metrics.items()},'paired':tests,
          'fidelity_by_training_seed':fidel,'rows':len(q),'recordings':len(set(t['session'])),'edges':len(t['edge'])})
    print('self-row',passed,first,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('select','hold'));run(p.parse_args())
