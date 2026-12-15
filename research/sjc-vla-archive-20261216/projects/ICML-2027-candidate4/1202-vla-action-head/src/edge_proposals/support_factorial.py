"""Pair the four scorer/source combinations on identical frozen student commands and evaluator worlds."""
import argparse
import json
from pathlib import Path
import numpy as np
from own_support import BONES, COPIES, ROOT, SEEDS, TASK, path, read, sha, tokens_for, write
from support_eval import cohort


def recording_bootstrap(tokens):
    root=TASK/'runtime/corpus-raw/TRAIN';ids=np.load(root/'token.npy').astype(str);s=np.load(root/'session.npy').astype(str);lookup=dict(zip(ids,s,strict=True))
    groups,ix,n=np.unique([lookup[t] for t in tokens],return_inverse=True,return_counts=True); d=np.random.default_rng(271021).integers(len(n),size=(10000,len(n)));den=n[d].sum(1)
    def stats(x):
        totals=np.bincount(ix,weights=x,minlength=len(n));return {'mean_pp':float(np.mean(x)),'ci95':np.quantile(totals[d].sum(1)/den,[.025,.975]).tolist()}
    return stats,len(groups)


def quality(src,actual):
    slots=src.argmax(1);top=actual.max(1);deployed=actual[np.arange(len(slots)),slots];rankloss=100*(top-deployed)
    # Pairwise preference concordance uses all materially distinct, untied native-score pairs.
    ix,iy=np.triu_indices(64,1); numerator=total=0
    for vals,truth in zip(np.array_split(src,32),np.array_split(actual,32),strict=True):
        dy=truth[:,ix]-truth[:,iy];dx=vals[:,ix]-vals[:,iy];important=np.abs(dy)>=.05
        c=np.sign(dy[important])*np.sign(dx[important]);numerator+=(c>0).sum()+.5*(c==0).sum();total+=len(c)
    return {'mean_native_regret_pp':float(rankloss.mean()),'native_pp':float((100*deployed).mean()),'pairs_gap_at_least_5pp':int(total),
            'material_pair_concordance':float(numerator/total),'mean':float(src.mean()),'std':float(src.std()),'ties_top_avg':float((np.abs(src-src.max(1,keepdims=True))<1e-7).sum(1).mean())}


def source():
    out={};ts=np.asarray(tokens_for('fit'))
    for b,s in COPIES:
        folder=path('fit',b,s);file=folder/'training-labels.npz';ext=ROOT/'teacher-on-student'/b/f'winner-{s}';external=ext/'values.npz'
        if read(folder/'labels.json')['sha256']!=sha(file) or sha(external)!=read(ext/'complete.json')['values_sha256']:raise ValueError('Altered score labels')
        with np.load(file) as z, np.load(external) as e:
            if not np.array_equal(z['tokens'],ts) or not np.array_equal(e['tokens'],ts):raise ValueError('FIT source cohorts differ')
            groups={k:z[k] for k in ['soft-teacher','native-teacher','nearest-teacher','native-student','native-order-soft-values']};groups['soft-student']=e['values']
            out[f'{b}.{s}']={v:{m:quality(scores[:,:,i],groups['native-student'][:,:,i]) for m,scores in groups.items()} for i,v in enumerate(('v1','v2'))}
    dest=ROOT/'factorial';dest.mkdir(exist_ok=True,parents=True);write(dest/'source.json',{'scope':'FIT diagnostic. Each scorer selects one of identical physical student commands; native-student oracle uses privileged labels.','rows':len(ts),'cells':out})


def eval_(role):
    if role not in ('design','confirm'):raise ValueError(role)
    ts=tokens_for(role);stats,num=recording_bootstrap(ts);allv={};receipts={}
    for group in ['main','soft-student']:
        parent=cohort(role,group);commands=read(parent/'commands.json');summary=read(parent/'summary.json'); receipts[group]=sha(parent/'summary.json')
        for v,field in [('v1','score'),('v2','score_no_ec')]:
            r=parent/v;spec=read(r/'complete.json');ids=np.load(r/'candidate_ids.npy')[0].tolist();rows=np.load(r/'tokens.npy').astype(str)
            if (not np.array_equal(rows,ts) or spec['input_sha256']!=commands['sha256'] or sha(r/'metrics.npy')!=spec['files_sha256']['metrics.npy']
                or summary['native_sha256'][v]!=sha(r/'complete.json')):raise ValueError('Unequal native support test')
            values=100*np.load(r/'metrics.npy')[:,:,spec['metric_names'].index(field)].astype(np.float64)
            for i,name in enumerate(ids):
                key=(v,name)
                if key in allv and not np.array_equal(allv[key],values[:,i]):raise ValueError('Common original generator differs between the two independent replays')
                allv[key]=values[:,i]
    table={}
    for b in BONES:
        d={}
        for v in ('v1','v2'):
            means={m:np.mean([allv[(v,f'{b}.{s}.{m}')] for s in SEEDS],0) for m in ['soft-teacher','soft-student','native-teacher','native-student','native-order-soft-values','nearest-teacher','original']}
            a=means['native-student']-means['native-teacher'];t=means['soft-student']-means['soft-teacher'];
            d[v]={'pdms_or_epdms':{m:float(x.mean()) for m,x in means.items()},'action_effect_native':stats(a),'action_effect_soft':stats(t),
                  'interaction_native_minus_soft_action_effect':stats(a-t),'source_effect_on_student':stats(means['soft-student']-means['native-student']),
                  'source_effect_on_teacher':stats(means['soft-teacher']-means['native-teacher']),'soft_vs_native_order_histogram_control':stats(means['soft-student']-means['native-order-soft-values'])}
        table[b]=d
    dest=ROOT/'factorial';dest.mkdir(exist_ok=True,parents=True);write(dest/(role+'.json'),{'role':role,'rows':len(ts),'recordings':num,'by_backbone':table,'native_receipts':receipts,'common_readout':'mean of two score probabilities then argmax; identical frozen 64 generated poses'})

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['source','design','confirm']);a=p.parse_args();source() if a.phase=='source' else eval_(a.phase)
