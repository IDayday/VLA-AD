#!/usr/bin/env python3
"""Extract existing Qwen pre-action representations, fit PCA only on TRAIN proxy drives."""
import os
for x in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[x]='2'
import gzip,hashlib,json,sqlite3,struct,time
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
from feedback_data import session_roles
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'results/visual-context';SRC=Path('/mnt/workspace/Qwen-Drive/1126-batch1-baseline/work/sdk20-rerun/nav-inference');FEATURES=ROOT/'results/features/scene_features.sqlite3'; VLM='b9de4bf448f57485fdaa45c60b1eea8e41a4b6ae82ec0cee8855a1e0301caccc';SEED=20261201

def main():
 t=time.time();OUT.mkdir(parents=True,exist_ok=True)
 db=sqlite3.connect(f'file:{FEATURES}?mode=ro',uri=True); print("reading feature index",flush=True); first=db.execute("SELECT token,split,session FROM features NOT INDEXED WHERE split IN ('TRAIN','TUNE')").fetchall(); hashes=dict(db.execute("SELECT token,input_hash FROM staged NOT INDEXED"));db.close(); rows=sorted((a,b,c,hashes[a]) for a,b,c in first);print("index ready",len(rows),flush=True)
 assert len(rows)==103288 and len({r[0] for r in rows})==len(rows)
 tok=[r[0] for r in rows];index={v:i for i,v in enumerate(tok)}; raw=np.lib.format.open_memmap(OUT/'source-bf16-bits.npy',mode='w+',dtype=np.uint16,shape=(len(rows),2560));seen=np.zeros(len(rows),dtype=bool);refs=[]; nfiles=0
 files=sorted((SRC/'v1-train').glob('*/predictions.jsonl.gz'))
 for p in files:
  representations=json.load((p.parent/'representation-index.json').open()); sample={}
  with gzip.open(p,'rt') as f:
   for ln in f:
    x=json.loads(ln); token=x['token']; i=index[token]
    if x['processed_input_sha256']!=rows[i][3] or rows[i][1] not in x['splits']:raise ValueError('input/split mismatch '+token)
    if x['seed']!=20261122:
     if x['representation'] is not None:raise ValueError('unexpected other seed pointer '+token)
     continue
    if x['model'] not in ('il','rl') or x['representation'] is None:raise ValueError('missing pointer '+token)
    d=sample.setdefault(token,{})
    if x['model'] in d:raise ValueError('duplicate head '+token)
    d[x['model']]=x['representation']
  fp=p.parent/'representations.safetensors'
  with fp.open('rb') as f:
   size=struct.unpack('<Q',f.read(8))[0]; header=json.loads(f.read(size));meta=header['__metadata__'];tensor=header['h_post_block'];offset=8+size+tensor['data_offsets'][0]
  if meta.get('vlm_sha256')!=VLM or meta.get('layer')!='-1' or meta.get('token')!='last_cache_token' or tensor['dtype']!='BF16' or tensor['shape']!=[len(representations),2560]:raise ValueError('invalid tensor identity '+str(fp))
  mm=np.memmap(fp,dtype='<u2',mode='r',offset=offset,shape=(len(representations),2560))
  for token,pointers in sample.items():
   if set(pointers)!={'il','rl'} or pointers['il']!=pointers['rl']:raise ValueError('head mismatch '+token)
   rep=pointers['il']; idx=representations[rep];i=index[token]
   if seen[i] or not 0<=idx<len(mm):raise ValueError('duplicate or invalid index '+token)
   raw[i]=mm[idx];seen[i]=True;refs.append((token,rows[i][1],rows[i][2],str(fp),rep,int(idx),rows[i][3]))
  del mm;nfiles+=1
  if nfiles%200==0:print('indexed',nfiles,'/',len(files),'tokens',int(seen.sum()),'elapsed',round(time.time()-t,1),flush=True)
 raw.flush()
 if not np.all(seen):raise ValueError('missing tokens '+str(int((~seen).sum())))
 db=sqlite3.connect(OUT/'source-index.sqlite3');db.execute('CREATE TABLE IF NOT EXISTS source(token TEXT PRIMARY KEY,split TEXT,session TEXT,safetensors TEXT,pointer TEXT,row_index INTEGER,input_sha256 TEXT)');db.execute('DELETE FROM source');db.executemany('INSERT INTO source VALUES (?,?,?,?,?,?,?)',refs);db.commit();db.close()
 train=np.array([r[1]=='TRAIN' for r in rows]);sessions=np.array([r[2].encode() for r in rows]); roles=session_roles(sessions[train]); tr=np.flatnonzero(train);proxy=tr[roles=='proxy']; rng=np.random.default_rng(SEED); selected=np.sort(rng.choice(proxy,size=min(8192,len(proxy)),replace=False));print('proxy',len(proxy),'fit',len(selected),'seconds',round(time.time()-t,1),flush=True)
 def unpack(a):return (np.asarray(a,dtype=np.uint32)<<np.uint32(16)).view(np.float32)
 fit=unpack(raw[selected]);
 with threadpool_limits(limits=2):
  pca=PCA(n_components=128,svd_solver='randomized',iterated_power=3,random_state=SEED);pca.fit(fit)
  print('pca-fit',round(time.time()-t,1),flush=True)
  for split in ('TRAIN','TUNE'):
   inds=np.array([i for i,r in enumerate(rows) if r[1]==split]); result=np.empty((len(inds),128),np.float32)
   for lo in range(0,len(inds),2048):result[lo:lo+2048]=(unpack(raw[inds[lo:lo+2048]])-pca.mean_)@pca.components_.T
   if not np.isfinite(result).all():raise ValueError('nonfinite result')
   np.savez(OUT/(split+'.npz'),token=np.asarray([tok[i] for i in inds],dtype='S16'),embedding=result)
   print('projected',split,len(inds),'seconds',round(time.time()-t,1),flush=True)
 np.savez(OUT/'pca.npz',mean=pca.mean_,components=pca.components_,explained_variance=pca.explained_variance_,explained_variance_ratio=pca.explained_variance_ratio_,singular_values=pca.singular_values_,fit_token=np.asarray([tok[i] for i in selected],dtype='S16'))
 receipt={'source':'Qwen batch1 SDK2.0 v1-train','model_vlm_sha256':VLM,'layer':-1,'position':'last_cache_token','source_dtype':'bfloat16','source_shape':[len(rows),2560],'source_files':len(files),'seed':SEED,'fit_role':'TRAIN proxy via feedback_data.session_roles across complete TRAIN sessions','fit_population':len(proxy),'fit_count':len(selected),'components':128,'method':'centered PCA randomized iterated_power=3','explained_variance_ratio_sum':float(sum(pca.explained_variance_ratio_)),'counts':{'TRAIN':int(train.sum()),'TUNE':int((~train).sum()),'TEST':0},'test_status':'missing source hidden tensors: all 190 v1-test shards lack them; no TEST.npz written','elapsed_s':time.time()-t}
 (OUT/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt),flush=True)
if __name__=='__main__':main()
