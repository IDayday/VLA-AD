"""Measure how teacher-to-student score transfers alter decisions on a fixed generated menu."""
import json
import numpy as np
from own_support import BONES, COPIES, ROOT, path, read, sha, tokens_for, write
from support_factorial import recording_bootstrap


def measure(u,y,soft):
    top=u.max(1,keepdims=True);ties=u==top;worst=np.where(ties,y,2.).min(1);best=np.where(ties,y,-1.).max(1)
    first=y[np.arange(len(y)),u.argmax(1)];random=np.where(ties,y,0.).sum(1)/ties.sum(1)
    broken=y[np.arange(len(y)),np.where(ties,soft,-1.).argmax(1)];oracle=y.max(1)
    return {'first':first,'uniform':random,'soft_tie':broken,'best_tie':best,'worst_tie':worst,'unavoidable_after_tie':oracle-best,'n_ties':ties.sum(1),'oracle':oracle}


def main():
    ts=np.asarray(tokens_for('fit'));stats,num=recording_bootstrap(ts);out={};curve={};rs={}
    for b,s in COPIES:
        folder=path('fit',b,s);r=read(folder/'labels.json');file=folder/'training-labels.npz'
        if r['sha256']!=sha(file):raise ValueError('Invalid fixed generator labels')
        rs[f'{b}.{s}']=r['sha256']
        with np.load(file) as z:
            if not np.array_equal(z['tokens'],ts):raise ValueError('Different source recordings')
            for j,v in enumerate(('v1','v2')):
                y,soft=z['native-student'][:,:,j],z['soft-teacher'][:,:,j];k=f'{b}.{s}.{v}';table={}
                for method in ('native-teacher','nearest-teacher','soft-teacher','native-student'):
                    score=z[method][:,:,j];m=measure(score,y,soft)
                    table[method]={key:stats(100*values) if key!='n_ties' else {'mean':float(values.mean()),'median':float(np.median(values)),
                        'fraction_above_one':float(np.mean(values>1))} for key,values in m.items()};table[method]['mae_pp']=float((100*np.abs(score-y)).mean())
                    curve[f'{k}/{method}']=100*(m['oracle']-m['uniform']);curve[f'{k}/{method}/irreducible_tie']=100*m['unavoidable_after_tie']
                out[k]=table
    grouped={}
    for b in BONES:
        for v in ('v1','v2'):
            grouped[f'{b}.{v}']={}
            for method in ('native-teacher','nearest-teacher','soft-teacher','native-student'):
                keys=[f'{b}.{s}.{v}/{method}' for bb,s in COPIES if bb==b]
                grouped[f'{b}.{v}'][method]={'expected_native_regret_pp':stats(np.mean([curve[key] for key in keys],0)),
                    'best_possible_tie_regret_pp':stats(np.mean([curve[key+'/irreducible_tie'] for key in keys],0))}
    dst=ROOT/'factorial';dst.mkdir(parents=True,exist_ok=True);write(dst/'source-transfer-cost.json',{'rows':len(ts),'recordings':num,'seed_averaged':grouped,'cases':out,
                  'label_sha256':rs,'scope':'Offline oracle diagnostic on FIT. All decisions choose a genuine action in the same frozen student menu; uniform exact ties average their native outcomes.'})

if __name__=='__main__':main()
