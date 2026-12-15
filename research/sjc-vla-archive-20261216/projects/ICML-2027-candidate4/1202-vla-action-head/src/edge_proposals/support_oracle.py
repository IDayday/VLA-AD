"""Strict post-freeze per-student menu coverage and decision regret on untouched recording groups."""
import argparse
from pathlib import Path
import numpy as np
from own_support import COPIES, ROOT, TASK, menu_names, native, path, read, sha, tokens_for, write
from support_eval import cohort

FOLDER=ROOT/'confirm-oracle';CONTRACT=TASK/'research/edge-own-support-oracle.md'

def prepare():
    lock=read(ROOT/'design/freeze.json');FOLDER.mkdir(parents=True,exist_ok=True)
    ts=tokens_for('confirm'); allp=[];gens={}
    for b,s in COPIES:
        folder=path('confirm',b,s);r=read(folder/'complete.json');file=folder/'actions.npz'
        if r['role']!='confirm' or r['actions_sha256']!=sha(file):raise ValueError('Changed candidate menu')
        with np.load(file) as z:
            if not np.array_equal(z['tokens'],ts):raise ValueError('Scoring a different recording group')
            allp.append(z['poses'])
        gens[f'{b}.{s}']=r['weights_sha256']
    out=FOLDER/'commands.npz';np.savez(out,tokens=np.asarray(ts),candidate_ids=np.tile(menu_names(),(len(ts),1)),poses=np.concatenate(allp,1))
    write(FOLDER/'ready.json',{'n':len(ts),'sha256':sha(out),'models':gens,'design':lock['design_sha256'],'contract':sha(CONTRACT)})


def report(group):
    selected=cohort('confirm',group);summ=read(selected/'summary.json');ex=read(selected/'commands.json');native_ids=menu_names();ts=tokens_for('confirm');result={}
    if ex['choices_sha256']!=sha(selected/'choices.npz') or read(FOLDER/'ready.json')['sha256']!=sha(FOLDER/'commands.npz'):raise ValueError('Oracle selection provenance changed')
    with np.load(selected/'choices.npz') as z:choices={k:z[k] for k in z.files}
    for v,field in [('v1','score'),('v2','score_no_ec')]:
        r=FOLDER/v;rec=read(r/'complete.json'); other=selected/v;ctrl=read(other/'complete.json')
        if (not np.array_equal(np.load(r/'tokens.npy').astype(str),ts) or not np.array_equal(np.load(other/'tokens.npy').astype(str),ts)
                or not np.array_equal(np.load(r/'candidate_ids.npy'),np.tile(native_ids,(len(ts),1))) or sha(r/'metrics.npy')!=rec['files_sha256']['metrics.npy']
                or sha(other/'metrics.npy')!=ctrl['files_sha256']['metrics.npy']):raise ValueError('Native branch and selected commands differ')
        allraw=np.asarray(np.load(r/'metrics.npy',mmap_mode='r')[:,:,rec['metric_names'].index(field)]*100.)
        replay=np.load(other/'metrics.npy',mmap_mode='r')[:,:,ctrl['metric_names'].index(field)]*100.;ids=np.load(other/'candidate_ids.npy')[0].tolist()
        cases={}
        for i,(b,s) in enumerate(COPIES):
            vals=allraw[:,i*64:(i+1)*64];best=vals.max(1);methods={};errors=[]
            for name in ex['names']:
                if not name.startswith(f'{b}.{s}.'):continue
                reward=vals[np.arange(len(ts)),choices[name]];exact=replay[:,ids.index(name)];error=float(np.abs(reward-exact).max());errors.append(error)
                if error>.0001:raise ValueError(f'Best-of-64 and independently resimulated selected outputs disagree: {name}/{error}')
                methods[name.split('.',2)[2]]={'executed':float(reward.mean()),'native_regret_pp':float((best-reward).mean()),'within_5pp':float(np.mean(best-reward<=5))}
            cases[f'{b}.{s}']={'oracle_pp':float(best.mean()),'any_at_least_90':float(np.mean(best>=90)), 'worst_pp':float(vals.min(1).mean()),'max_single_replay_error_pp':max(errors),'methods':methods}
        result[v]=cases
    write(FOLDER/('report-'+group+'.json'),{'protocols':result,'confirm_critics_sha256':sha(selected/'summary.json'),'rows':len(ts),'contract':sha(CONTRACT),'scope':'post-hoc menu oracle; all selectable policies were frozen before access'})

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['prepare','v1','v2','report']);p.add_argument('--group',default='main');p.add_argument('--workers',type=int,default=34);a=p.parse_args()
    if a.phase=='prepare':prepare()
    elif a.phase=='report':report(a.group)
    else:native(FOLDER/'commands.npz',FOLDER/a.phase,a.phase,a.workers)
