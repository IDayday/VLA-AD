"""CPU-only singleton-equivalent NAVSIM scoring for the exact frozen TRAIN teacher panel."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import subprocess
import sys
from time import monotonic

import numpy as np

from public_planner_teacher import TASK, read, sha, stamp, write
from public_planner_teacher_value import MODELS, PANEL, lock, outdir, panel, require_teacher_gate

PROTOCOLS={'v1':('score','teacher_v1'),'v2':('score_no_ec','teacher_v2')}
BOOT_SEED=270911
DRAWS=10000
THRESHOLD=1.0


def load_plans(directory,smoke):
    root=outdir(directory)
    proof=read(root/'complete.json')
    path=root/'candidates.npz'
    rows=panel(smoke)
    n=len(rows)
    status='TRAIN_PLANS_TECHNICAL_SMOKE' if smoke else 'FROZEN_TRAIN512_PLANS_COMPLETE'
    if (proof['status']!=status or (proof['rows'],proof['split'])!=(n,'TRAIN')
            or proof['plans_sha256']!=sha(path) or proof['panel_sha256']!=sha(PANEL)
            or proof['contract_sha256']!=lock() or proof['shared_gate_sha256']!=require_teacher_gate()
            or proof['devices']!=(1 if smoke else 16) or tuple(proof['models'])!=MODELS):
        raise ValueError('Missing or mismatched frozen TRAIN plan receipt')
    with np.load(path,allow_pickle=False) as f:
        if (f['tokens'].tolist()!=[r['token'] for r in rows] or f['candidate_ids'].shape!=(n,len(MODELS))
                or not np.array_equal(f['candidate_ids'],np.tile(MODELS,(n,1)))
                or f['poses'].shape!=(n,len(MODELS),8,3) or not np.isfinite(f['poses']).all()):
            raise ValueError('Invalid exact paired TRAIN plans')
    return path,proof,rows


def verify_scores(root,version,scalar,path,rows):
    p=root/'complete.json'
    rec=read(p)
    if (rec['protocol']!=version or rec['source_sha256']!=sha(TASK/'src/score_candidates.py')
            or (rec['split'],rec['scenes'],rec['candidates_per_scene'],rec['verified']) !=
               ('TRAIN',len(rows),len(MODELS),len(rows)*len(MODELS))
            or rec['input_sha256']!=sha(path)
            or any(abs(v)>=1e-6 for v in rec['max_error_by_metric'].values())
            or any(sha(root/name)!=v for name,v in rec['files_sha256'].items())):
        raise ValueError(f'Missing official singleton verification {version}')
    a=np.load(root/'metrics.npy',allow_pickle=False)
    ts=np.load(root/'tokens.npy',allow_pickle=False).tolist()
    ids=np.load(root/'candidate_ids.npy',allow_pickle=False)
    if (ts!=[r['token'] for r in rows] or not np.array_equal(ids,np.tile(MODELS,(len(rows),1)))
            or a.shape!=(len(rows),len(MODELS),len(rec['metric_names'])) or not np.isfinite(a).all()):
        raise ValueError(f'Official score file lost pairing in {version}')
    return a[:,:,rec['metric_names'].index(scalar)],sha(p),rec


def stats(matrix,matched,rows):
    scene=np.array([r['session'] for r in rows])
    names,ix,n=np.unique(scene,return_inverse=True,return_counts=True)
    if len(rows)!=512 or len(names)!=130:
        raise ValueError('The frozen value decision needs 512 scenes in 130 recording blocks')
    delta=(matrix-matrix[:,[MODELS.index('primary_s2')]])*100
    totals=np.zeros((len(names),len(MODELS)))
    np.add.at(totals,ix,delta)
    weights=np.ones(len(names))/len(names)
    counts=np.random.default_rng(BOOT_SEED).multinomial(len(names),weights,size=DRAWS)
    means=(counts@totals)/(counts@n)[:,None]
    interval=np.quantile(means,[.025,.975],axis=0).T
    table={name:{'mean_native_points':float(matrix[:,j].mean()*100),
                 'paired_delta_s2_points':float(delta[:,j].mean()),
                 'recording_bootstrap95_points':interval[j].tolist()}
           for j,name in enumerate(MODELS)}
    evidence=table[matched]
    passed=evidence['paired_delta_s2_points']>=THRESHOLD and evidence['recording_bootstrap95_points'][0]>0
    per_session={name:{'count':int(n[j]),'mean_native_points':dict(zip(MODELS,matrix[ix==j].mean(0)*100,strict=True)),
                       'paired_delta_s2_points':dict(zip(MODELS,totals[j]/n[j],strict=True))}
                 for j,name in enumerate(names)}
    return {'matched_teacher':matched,'passed':bool(passed),'arms':table,'by_recording':per_session}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plans',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers-per-protocol',type=int,default=8)
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    if args.workers_per_protocol<1 or args.workers_per_protocol*2>len(os.sched_getaffinity(0)):
        p.error('Both protocols start concurrently; request sufficient CPU workers')
    start=monotonic()
    inp, proof, rows=load_plans(args.plans,args.smoke)
    out=outdir(args.out)
    out.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
             MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    def score(pv):
        command=[sys.executable,'-B',str(TASK/'src/score_candidates.py'),'--split','TRAIN',
                 '--protocol',pv,'--input',str(inp),'--output',str(out/pv),
                 '--batch-size',str(len(MODELS)),'--workers',str(args.workers_per_protocol),
                 '--verify-per-scene',str(len(MODELS))]
        with (out/f'{pv}.log').open('x') as log:
            subprocess.run(command,cwd=TASK,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        return pv
    with ThreadPoolExecutor(2) as ex:
        list(ex.map(score,PROTOCOLS))
    reports={}
    hashes={}
    for v,(scalar,matched) in PROTOCOLS.items():
        matrix,h,receipt=verify_scores(out/v,v,scalar,inp,rows)
        item={'official_field':scalar,'singleton_verifications':receipt['verified'],
              'max_metric_error':max(receipt['max_error_by_metric'].values()),'official_receipt_sha256':h}
        if not args.smoke:
            item.update(stats(matrix,matched,rows))
        reports[v]=item
        hashes[v]=h
    continue_decision=None if args.smoke else any(r['passed'] for r in reports.values())
    write(out/'complete.json',{'status':'TRAIN_CPU_TECHNICAL_SMOKE' if args.smoke else 'TRAIN512_NATIVE_VALUE_REVIEW',
          'split':'TRAIN','scenes':len(rows),'recordings':len({r['session'] for r in rows}),
          'protocols':reports,'decision_multi_protocol_any_passed':continue_decision,
          'pass_threshold_delta_points':THRESHOLD,'pass_threshold_ci_lower_strictly_positive':True,
          'bootstrap_recording_draws':DRAWS,'bootstrap_seed':BOOT_SEED,'panel_sha256':sha(PANEL),
          'proof_sha256':sha(args.plans/'complete.json'),'plans_sha256':proof['plans_sha256'],
          'registered_contract_sha256':lock(),'tune_or_test_scored':False,
          'scoring_source_sha256':sha(TASK/'src/score_candidates.py'),'aggregator_source_sha256':sha(Path(__file__)),
          'elapsed_seconds':monotonic()-start,'created_utc':stamp()})
    print(f'Official validation done on {len(rows)} frozen TRAIN scenes; decision = {continue_decision}',flush=True)


if __name__=='__main__':
    main()
