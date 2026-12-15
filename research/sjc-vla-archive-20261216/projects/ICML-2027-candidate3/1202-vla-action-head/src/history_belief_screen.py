"""Check whether averaging plausible incoming plan states improves the deployed sequence at fixed observations."""
import numpy as np
from four_frame_replay import decision_matrix
from pack_labels import atomic_json
from policy_credit_assess import ground,measure,pair
from policy_credit_panel import BASE
from residual_panel import ROOT,read,sha


def distribution(score,fee,uniform=False):
    delta=score-score.max()
    weight=(delta>=-fee-1e-12).astype(float)
    if not uniform:weight*=np.exp(np.clip(delta/(fee/2),-700.,0.))
    return weight/weight.sum()


def estimate(table,score,beta):
    fee=-beta*np.log(.01);edges=table['edge'];ec=table['ec'];leader=score.argmax(1)
    old={int(j):(int(i),e) for e,(i,j) in enumerate(edges)}
    result={k:leader.copy() for k in ('one','point-two','soft-previous','belief','uniform-belief','log-average')}
    support=[]
    for j,(i,e) in old.items():
        first=decision_matrix(score[j],ec[e],beta)
        for k in result:result[k][j]=first[leader[i]]
        p=distribution(score[i],fee);v=p@ec[e]
        result['soft-previous'][j]=(score[j]-fee*(1-v)).argmax()
        if i not in old:continue
        h,prev=old[i];F=decision_matrix(score[i],ec[prev],beta)
        result['point-two'][j]=first[F[leader[h]]]
        for mode in ('belief','uniform-belief'):
            weight=distribution(score[h],fee,mode=='uniform-belief')
            probability=np.bincount(F,weights=weight,minlength=64)
            good=np.clip(probability@ec[e],0.,1.)
            result[mode][j]=(score[j]-fee*(1-good)).argmax()
            if mode=='belief':
                result['log-average'][j]=(score[j]+beta*np.log(.01+.99*good)).argmax()
                support.append(np.count_nonzero(probability))
    return result,support


def main():
    table=ground('hold')
    with np.load(BASE/'TRAIN/menu.npz') as z:score=z['base'][table['index']].astype('float64')
    reports={};release={}
    for beta in (.005,.01):
        chosen,support=estimate(table,score,beta)
        val={k:measure(table,v[None]) for k,v in chosen.items()}
        all_vals={k:{m:float(np.nanmean(x)) for m,x in v.items()} for k,v in val.items()}
        contrasts={k:pair(val['belief'],val[k],table['session']) for k in chosen if k!='belief'}
        diffs={k:int((chosen['belief']!=a).sum()) for k,a in chosen.items() if k!='belief'}
        reports[str(beta)]={'native':all_vals,'belief_minus_control':contrasts,'different_actions':diffs,'two_step_eligible':len(support),
                           'ambiguous_previous_distribution':int((np.asarray(support)>1).sum())}
        release[str(beta)]=all(contrasts[c]['v2']['difference']>=.002 for c in ('one','point-two','soft-previous')) and all(
                contrasts['one'][m]['difference']>=-.001 for m in ('v1','v2_noec'))
    p=ROOT/'evidence/history-belief-screen-v1.json'
    atomic_json(p,{'status':'PASS','rows':len(table['token']),'sessions':len(set(table['session'])),'primary_beta':.005,
                   'promotion':'EXPAND' if release['0.005'] else 'STOP','results':reports,'source':table['source'],
                   'registration':sha(ROOT/'notes/history-belief-screen.md')})
    for k,d in reports.items():print(k,[(c,round(100*d['belief_minus_control'][c]['v2']['difference'],3)) for c in ('one','point-two','soft-previous')],flush=True)
    print('expand',release['0.005'],flush=True)


if __name__=='__main__':main()
