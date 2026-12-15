"""Execute the exact physical-certificate witnesses and their deterministic nearest commands."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from adaptive_metric_data import MENU, PROTOCOLS, TASK, embed, load_design
from continuous_ranking_cell_data import WSCALE, nearest_closed
from features_pack import sha

ROOT = TASK / 'runtime/witness-native-replay'
PROOFS = TASK / 'runtime/kinematic-cell'
ARCHIVE = TASK / 'runtime/executable-witness/rows'
CONTRACT = TASK / 'research/witness-native-replay.md'
NAMES = [f'{v}-{k}' for v in PROTOCOLS for k in ('R','R-nearest','U','U-nearest')]


def read(p): return json.loads(p.read_bytes())

def save(p, doc):
    temp = p.with_suffix('.pending')
    temp.write_text(json.dumps(doc, indent=2, allow_nan=False)+'\n'); temp.replace(p)


def prepare(smoke):
    out = ROOT / ('smoke' if smoke else 'all')
    out.mkdir(exist_ok=True,parents=True)
    upper=PROOFS/'upper/panel-2048';full=PROOFS/'panel-2048-result'
    signed=read(full/'complete.json')
    if (signed['rows_sha256']!=sha(full/'rows.json') or signed['upper_sha256']!=sha(upper/'complete.json')
        or read(upper/'complete.json')['verified_sha256']!=sha(upper/'verified.jsonl.gz')):
        raise ValueError('Physical certificate or recovered readout changed')
    jobs,source=load_design(); jobs={r['row']:r for r in jobs}
    flags={(r['row'],r['protocol']):r['flags']['0.001']['physical_and_reachable'] for r in read(full/'rows.json')}
    with np.load(MENU/'BANK.npz') as z: bank=z['poses']
    output,meta=[],[]
    with gzip.open(upper/'verified.jsonl.gz','rt') as stream:
        for line in stream:
            row=json.loads(line); i=row['row'];job=jobs[i]
            if smoke and len(meta)>=4: break
            path=ARCHIVE/f'row-{i:05d}.npz'
            if (sha(path)!=row['source_row_sha256'] or row['token']!=job['token'] or row['session']!=job['session']):
                raise ValueError('Wrong witness archive')
            with np.load(path) as z: names,poses=z['names'].tolist(),z['poses']
            record={'row':i,'token':row['token'],'session':row['session'],'protocols':{}}; commands=[]
            for v in PROTOCOLS:
                proof=row['protocols'][v]; scores=job['scores'][v]; high=set(np.flatnonzero(scores>=max(scores)-.05))
                if high!=set(proof['high_slots']): raise ValueError('High menu cells changed')
                details={'certified':flags[(i,v)],'menu_max':float(max(scores))}
                for kind in ('R','U'):
                    w=proof[kind+'_witness']; pose=poses[names.index(w['name'])]
                    if hashlib.sha256(np.ascontiguousarray(pose,dtype='<f4').view('<u4').tobytes()).hexdigest()!=w['fp32_pose_sha256']:
                        raise ValueError('The actual trajectory differs from the signed forward')
                    neighbours=nearest_closed(job['points'],embed(pose[None])[0],np.array([WSCALE]),np.zeros(32,dtype=int))
                    index=min(neighbours,key=lambda s:(int(job['ids'][s]),s)); original=int(job['ids'][index])
                    commands.extend([pose,bank[original]])
                    details[kind]={'name':w['name'],'nearest_slot':index,'original_id':original,'ties':len(neighbours),
                                   'high':index in high,'near_score':float(scores[index]),'sha256':w['fp32_pose_sha256']}
                record['protocols'][v]=details
            output.append(commands);meta.append(record)
    if len(meta)!=(4 if smoke else 2048) or len(set(r['token'] for r in meta))!=len(meta): raise ValueError('Incomplete witness population')
    file=out/'commands.npz'; np.savez(file,tokens=np.asarray([r['token'] for r in meta]),candidate_ids=np.tile(NAMES,(len(meta),1)),poses=np.asarray(output))
    save(out/'scenes.json',meta); proof={'rows':len(meta),'sha256':sha(file),'rows_sha256':sha(out/'scenes.json'),
                'certificate_sha256':sha(full/'complete.json'),'contract_sha256':sha(CONTRACT),'source_sha256':sha(Path(__file__))}
    save(out/'prepared.json',proof);print(proof,flush=True)


def score(smoke,v,workers):
    folder=ROOT/('smoke' if smoke else 'all');file=folder/'commands.npz'; pre=read(folder/'prepared.json')
    if pre['sha256']!=sha(file):raise ValueError('Native input changed')
    if (folder/v/'complete.json').exists(): return
    with TemporaryDirectory(dir=folder,prefix='.'+v+'-') as temp:
        out=Path(temp)/'score';env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
        subprocess.run([sys.executable,'-B',str(TASK/'src/score_candidates.py'),'--protocol',v,'--split','TRAIN','--input',str(file),
                        '--output',str(out),'--workers',str(workers),'--batch-size','32','--verify-per-scene','2'],check=True,env=env)
        out.rename(folder/v)


def summarize(smoke):
    base=ROOT/('smoke' if smoke else 'all'); pre=read(base/'prepared.json');meta=read(base/'scenes.json')
    if sha(base/'scenes.json')!=pre['rows_sha256']: raise ValueError('Frozen witness metadata changed')
    tables={};signed={}
    for v,metric in PROTOCOLS.items():
        root=base/v; official=read(root/'complete.json'); signed[v]=sha(root/'complete.json')
        ts=np.load(root/'tokens.npy').astype(str); ids=np.load(root/'candidate_ids.npy')
        if (official['input_sha256']!=pre['sha256'] or sha(root/'metrics.npy')!=official['files_sha256']['metrics.npy']
                or not np.array_equal(ts,[r['token'] for r in meta]) or not np.array_equal(ids,np.tile(NAMES,(len(ts),1)))):
            raise ValueError('Wrong evidence for paired physical returns')
        matrix=100*np.load(root/'metrics.npy')[:,:,official['metric_names'].index(metric)].astype(np.float64)
        R,Rn,U,Un=[matrix[:,NAMES.index(f'{v}-{x}')] for x in ('R','R-nearest','U','U-nearest')]
        row=[x['protocols'][v] for x in meta]; expected=np.array([[r[k]['near_score'] for k in ('R','U')] for r in row])*100
        discrepancy=float(np.max(np.abs(np.stack((Rn,Un),1)-expected)))
        if discrepancy>.001: raise ValueError(f'Reference library and native replay diverge by {discrepancy} points')
        tables[v]={}
        for group,mask in [('all',np.ones(len(ts),bool)),('certified',np.array([r['certified'] for r in row]))]:
            if not mask.any():continue
            rec=np.array([r['session'] for r in meta])[mask];groups,ix,n=np.unique(rec,return_inverse=True,return_counts=True)
            draws=np.random.default_rng(270947).integers(len(groups),size=(10000,len(groups)));delta=(R-U)[mask];near=(Rn-Un)[mask]
            def ci(arr):
                cluster=np.bincount(ix,weights=arr,minlength=len(n));return np.quantile(cluster[draws].sum(1)/n[draws].sum(1),[.025,.975]).tolist()
            def sign(arr):return (arr>1.e-6).astype(int)-(arr< -1.e-6).astype(int)
            a,b=sign(delta),sign(near);high=np.array([r['R']['high'] for r in row]);upper=np.array([r['U']['high'] for r in row])
            tables[v][group]={'scenes':int(mask.sum()),'recordings':len(groups),'R_pp':float(R[mask].mean()),'U_pp':float(U[mask].mean()),
              'R_minus_U_pp':float(delta.mean()),'ci95':ci(delta),'nearest_R_minus_U_pp':float(near.mean()),'ci_nearest':ci(near),
              'R_deterministic_high':int(high[mask].sum()),'U_deterministic_high':int(upper[mask].sum()),'nearest_return_max_error_pp':discrepancy,
              'native_win_tie_loss':[int((a==k).sum()) for k in (1,0,-1)],'nearest_win_tie_loss':[int((b==k).sum()) for k in (1,0,-1)],
              'both_nonzero_and_same':int(((a*b)==1).sum()),'opposite':int(((a*b)==-1).sum()),'ties_either':int((a*b==0).sum()),
              'R_direct_vs_nearest_mad_pp':float(np.abs(R-Rn)[mask].mean()),'U_direct_vs_nearest_mad_pp':float(np.abs(U-Un)[mask].mean()),
              'paired_difference_error_pp':float((delta-near).mean()),'paired_difference_error_ci95':ci(delta-near)}
    result={'status':'VERIFIED_NATIVE_WITNESS_PAIRS','smoke':smoke,'input_receipt':sha(base/'prepared.json'),'native_receipts':signed,'protocols':tables}
    save(base/'complete.json',result);print(tables,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['prepare','v1','v2','report','smoke']);p.add_argument('--workers',type=int,default=32);a=p.parse_args()
    if a.phase=='smoke':
        prepare(True)
        for v in PROTOCOLS:score(True,v,2)
        summarize(True)
    elif a.phase=='prepare': prepare(False)
    elif a.phase=='report':summarize(False)
    else:score(False,a.phase,a.workers)
