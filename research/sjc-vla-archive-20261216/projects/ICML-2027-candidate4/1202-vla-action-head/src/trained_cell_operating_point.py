"""Relate the attained comparison loss of 24 shared policies to the frozen physical cell bounds."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np
import torch

from adaptive_metric_data import MENU,PROTOCOLS,TASK,embed,load_design
from continuous import ContinuousActor
from continuous_ranking_cell_data import WSCALE,nearest_closed
from features_pack import sha
from first_objective_confirmation import models
import kinematic_upper_math as ivm
from kinematic_cell_verify import expanded_box
from smooth_choice_physical import load_corpus,observations
from smooth_choice_verify import Objective

ROOT=TASK/'runtime/trained-cell-operating-point'; PROOF=TASK/'runtime/kinematic-cell'; CONTRACT=TASK/'research/trained-certificate-operating-point.md'

def read(p):return json.loads(p.read_bytes())
def save(p,x):
    t=p.with_suffix('.pending');t.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');t.replace(p)


def export(smoke):
    folder=ROOT/('smoke' if smoke else 'full');folder.mkdir(parents=True,exist_ok=True)
    jobs,_=load_design();actual=read(TASK/'runtime/witness-native-replay/all/scenes.json');ids=[r['row'] for r in actual if r['protocols']['v1']['certified']][:4] if smoke else [r['row'] for r in actual];lookup={j['row']:j for j in jobs};jobs=[lookup[i] for i in ids]
    corpus,positions,_,_=load_corpus(jobs);roster=models();pred=[];all_logits=[];names=[];torch.set_float32_matmul_precision('highest');torch.set_num_threads(min(4,len(os.sched_getaffinity(0))))
    for r in roster:
        w=Path(r['checkpoint']);s=torch.load(w,map_location='cpu',weights_only=True);m=ContinuousActor(**s['spec']).float().eval();m.load_state_dict(s['state_dict'],strict=True)
        logits=[];poses=[];hook=m.control[-1][-1].register_forward_hook(lambda layer,args,out:logits.append(out.detach().numpy().copy()))
        try:
            with torch.inference_mode():
                for off in range(0,len(jobs),32):poses.append(m(*observations(corpus,positions[off:off+32])).numpy().copy())
        finally:hook.remove()
        pred.append(np.concatenate(poses));all_logits.append(np.concatenate(logits));names.append(r['name'])
    p=np.stack(pred,1);g=np.stack(all_logits,1);tokens=np.array([j['token'] for j in jobs]);aux=np.array(corpus['aux'][positions]);
    if p.shape!=(len(jobs),24,8,3) or g.shape!=(len(jobs),24,8,2) or not np.isfinite(p).all() or not np.isfinite(g).all():raise ValueError('Incomplete full shared-policy forward')
    with np.load(TASK/'runtime/smooth-choice-physical/witness.npz') as old:
        rows={t:i for i,t in enumerate(old['tokens'].astype(str))};oldpose=old['poses'][[rows[t] for t in tokens]];oldnames=old['names'].tolist();errors={}
        for r in roster:
            if r['original_alias']:
                key=r['original_alias'];ix=oldnames.index(key);j=names.index(r['name']);errors[key]=float(np.abs(oldpose[:,ix]-p[:,j]).max())
        if max(errors.values())>.0001:raise ArithmeticError(f'Shared policy forwards disagree with archived forward: {errors}')
    np.savez(folder/'commands.npz',tokens=tokens,candidate_ids=np.tile(names,(len(jobs),1)),poses=p)
    np.savez(folder/'controls.npz',rows=ids,aux=aux,logits=g)
    save(folder/'exports.json',{'count':len(tokens),'names':names,'weights':{r['name']:r['sha256'] for r in roster},'commands_sha256':sha(folder/'commands.npz'),'controls_sha256':sha(folder/'controls.npz'),
            'prior_six_max_abs':errors,'contract':sha(CONTRACT),'smoke':smoke})


def score(smoke,v,workers):
    folder=ROOT/('smoke' if smoke else 'full');file=folder/'commands.npz';rec=read(folder/'exports.json')
    if rec['commands_sha256']!=sha(file):raise ValueError('Changed native shared policies')
    if (folder/v/'complete.json').is_file():return
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    with TemporaryDirectory(dir=folder,prefix='.score-') as tmp:
        dest=Path(tmp)/'native';subprocess.run([sys.executable,'-B',str(TASK/'src/score_candidates.py'),'--protocol',v,'--split','TRAIN','--input',str(file),'--output',str(dest),'--workers',str(workers),'--batch-size','64','--verify-per-scene','1'],check=True,env=env);dest.rename(folder/v)


def scene(payload):
    job,upper,lower,control,poses,aux,native=payload;ivm.setup();limits=tuple(np.asarray(x,dtype=np.float64) for x in expanded_box());points=job['points'];p=embed(poses)
    nearest=[min(nearest_closed(points,z,np.array([WSCALE]),np.zeros(32,dtype=int)),key=lambda k:(int(job['ids'][k]),k)) for z in p]
    outcomes={}; cache={}
    for v in PROTOCOLS:
        q=job['scores'][v];u=upper[v];bound=lower[v];h=float(bound['tight_lower']);edges=u['hard_edges'];nominal=Objective(points,q,'hard16_regression',edges).fn(p).astype(np.float64)
        marked=np.flatnonzero(nominal<h+.002);exact=np.zeros(len(p),bool);near_upper=np.zeros(len(p),bool);interval_max=0.;obj=None
        for k in marked:
            if k not in cache:cache[k]=ivm.integrate(aux,control[k])[0]
            phi=cache[k]
            if not ivm.box_check(phi,limits):continue
            if obj is None:obj=ivm.prepare_objective(points,q,edges)
            lo,hi=ivm.enclosure(ivm.regression_loss(phi,obj));exact[k]=hi<h;near_upper[k]=hi<=u['Ureal']+.001;interval_max=max(interval_max,abs(hi-nominal[k]),abs(lo-nominal[k]))
        good=q[nearest]>=q.max()-.05
        outcomes[v]={'certified':bound['flags']['0.001']['physical_and_reachable'],'attained_below_high_cell':exact.tolist(),'verified_within_witness_upper_tolerance':near_upper.tolist(),
            'nominal_minus_feasible_upper':(nominal-u['Ureal']).tolist(),'nominal_minus_high_cell_lower':(nominal-h).tolist(),'deterministic_high':good.tolist(),
            'nearest_returns_pp':(100*q[nearest]).tolist(),'native_returns_pp':(100*native[v]).tolist(),'number_rechecked':len(marked),'max_nominal_interval_difference':interval_max}
    return {'row':job['row'],'token':job['token'],'recording':job['session'],'protocols':outcomes}


def analyze(smoke,workers):
    import gzip
    folder=ROOT/('smoke' if smoke else 'full');exports=read(folder/'exports.json');names=exports['names']
    if sha(folder/'controls.npz')!=exports['controls_sha256'] or sha(folder/'commands.npz')!=exports['commands_sha256']:raise ValueError('Commands or logits changed')
    with np.load(folder/'controls.npz') as z:ids=z['rows'];aux=z['aux'];logits=z['logits']
    with np.load(folder/'commands.npz') as z:poses=z['poses'];tokens=z['tokens'].astype(str)
    jobs,_=load_design();jobs={j['row']:j for j in jobs}; lo=read(PROOF/'panel-2048-result/rows.json');lower={(r['row'],r['protocol']):r for r in lo};upper={};want=set(ids)
    with gzip.open(PROOF/'upper/panel-2048/verified.jsonl.gz','rt') as f:
        for line in f:
            r=json.loads(line)
            if r['row'] in want:upper[r['row']]=r['protocols']
    native={}
    for v,metric in PROTOCOLS.items():
        out=folder/v;rec=read(out/'complete.json');raw=np.load(out/'metrics.npy');ts=np.load(out/'tokens.npy').astype(str);ns=np.load(out/'candidate_ids.npy');
        if not np.array_equal(ts,tokens) or not np.array_equal(ns,np.tile(names,(len(ts),1))) or rec['input_sha256']!=exports['commands_sha256'] or rec['files_sha256']['metrics.npy']!=sha(out/'metrics.npy'):raise ValueError('Different real native executions')
        native[v]=raw[:,:,rec['metric_names'].index(metric)]
    items=((jobs[k],upper[k],{v:lower[k,v] for v in PROTOCOLS},logits[i],poses[i],aux[i],{v:native[v][i] for v in PROTOCOLS}) for i,k in enumerate(ids))
    with ProcessPoolExecutor(workers) as proc:out=list(proc.map(scene,items,chunksize=4))
    with gzip.open(folder/'rows.jsonl.gz','wt',compresslevel=2) as f:
        for r in out:f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
    tables={}
    for v in PROTOCOLS:
        data=[r['protocols'][v] for r in out];tab={}
        for group in ('all','certified'):
            part=[r for r in data if group=='all' or r['certified']]
            if not part:continue
            t={}
            for j,name in enumerate(names):
                column=lambda key:np.asarray([r[key][j] for r in part]);strict=column('attained_below_high_cell');good=column('deterministic_high');delta=column('nominal_minus_feasible_upper');high=column('nominal_minus_high_cell_lower')
                t[name]={'n':len(part),'interval_verified_below_high_bound':int(strict.sum()),'actual_nearest_is_high':int(good.sum()),'below_bound_but_fp32_high':int((strict&good).sum()),
                         'median_nominal_loss_minus_feasible_upper':float(np.median(delta)),'median_nominal_loss_minus_high_lower':float(np.median(high)),
                         'native_pp':float(column('native_returns_pp').mean()),'nearest_pp':float(column('nearest_returns_pp').mean())}
            tab[group]=t
        tables[v]=tab
    save(folder/'complete.json',{'status':'SHARED_POLICY_OPERATING_POINTS_VERIFIED','cohort':len(out),'models':len(names),'smoke':smoke,'scope':'Prior certified scenes; strict count is a verified lower bound after prefiltering; native uses deployed FP32 commands.',
              'protocols':tables,'rows_sha256':sha(folder/'rows.jsonl.gz'),'exports_sha256':sha(folder/'exports.json'),'contract_sha256':sha(CONTRACT)})
    print([(v,tables[v].get('certified',{}).get('hard-regression-s2',{})) for v in PROTOCOLS],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['smoke','export','v1','v2','report']);p.add_argument('--workers',type=int,default=32);a=p.parse_args()
    if a.phase=='smoke':
        export(True)
        for v in PROTOCOLS:score(True,v,2)
        analyze(True,2)
    elif a.phase=='export':export(False)
    elif a.phase=='report':analyze(False,a.workers)
    else:score(False,a.phase,a.workers)
