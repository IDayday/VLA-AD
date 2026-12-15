"""Restore variable-length NavHard identities from the immutable pre-inference source manifests."""
import argparse
import hashlib
import json
from pathlib import Path
import os
import shutil
import tempfile

import numpy as np
from score_pack import digest
from score_navsim import BINDING,load_cohort

def load(p):return json.loads(p.read_text())

def repair_features(target):
    raw=Path("runtime/raw_vlm_causal_v1/NAVHARD");primary=Path("runtime/corpus-raw/NAVHARD")
    plan=load(raw/"plan.json");src=Path(plan["source_index"]["path"])
    if digest(src)!=plan["source_index"]["sha256"]:raise ValueError("Original scene manifest changed")
    cases={r["token"]:r for r in load(src)["cases"]}
    truth=set(load_cohort(BINDING.read_bytes(),"NAVHARD"));assert truth==set(cases)
    short=np.load(primary/"token.npy",allow_pickle=False).astype(str);index=np.load(primary/"index.npy",allow_pickle=False)
    by_index={};chunk_receipts={}
    for chunk in plan["chunks"]:
        path=raw/(chunk["name"]+".json");work=raw/chunk["name"];rows=load(path);done=load(work/"complete.json")
        if digest(path)!=chunk["sha256"] or done["plan_sha256"]!=chunk["sha256"]:raise ValueError("Unexpected original inference inputs")
        frozen_keys=np.load(work/"token.npy").astype(str);ids=np.load(work/"index.npy")
        if len(rows)!=len(ids):raise ValueError("Incomplete source rows")
        for r,j,k in zip(rows,ids.tolist(),frozen_keys.tolist(),strict=True):
            t=r["token"]
            if t not in truth or j!=r["index"] or t[:16]!=k or j in by_index:raise ValueError("Original input row alignment mismatch")
            by_index[j]=t
        chunk_receipts[chunk["name"]]=digest(work/"complete.json")
    full=np.asarray([by_index[int(i)] for i in index])
    if len(set(full))!=5912 or len(set(short))!=5912 or set(full)!=truth or not np.array_equal(short,np.array([t[:16] for t in full])):raise ValueError("Mapping is not one-to-one")
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        if not np.array_equal(np.load(target/"token.npy"),full):raise ValueError("Existing repaired view differs")
        return
    tmp=Path(tempfile.mkdtemp(prefix='.hard-ids-',dir=target.parent))
    for a in primary.glob('*.npy'):
        if a.name!='token.npy':os.link(a,tmp/a.name)
    np.save(tmp/'token.npy',full,allow_pickle=False)
    record=load(primary/"complete.json");record.update(token_dtype=str(full.dtype),token_sha256=hashlib.sha256('\n'.join(full).encode()).hexdigest(),
        full_token_array_sha256=digest(tmp/'token.npy'),original_corpus_sha256=digest(primary/'complete.json'),raw_plan_sha256=digest(raw/'plan.json'),
        original_case_sha256=digest(src),bound_native_cohort_sha256=digest(BINDING),input_chunk_receipts=chunk_receipts,
        unchanged_observation_arrays={a.name:os.path.samefile(a,tmp/a.name) for a in primary.glob('*.npy') if a.name!='token.npy'},
        expanded_synthetic_keys=int((full!=short).sum()),unique_source_keys=len(set(full)))
    (tmp/'complete.json').write_text(json.dumps(record,indent=2)+'\n');os.rename(tmp,target)

def repair_predictions(source,corrected,target):
    ids=np.load(corrected/'token.npy');previous=np.load('runtime/corpus-raw/NAVHARD/token.npy').astype(str)
    names=load(Path('weights/frozen-primary-v1/models.json'))
    target.mkdir(parents=True,exist_ok=True)
    for m in names:
        src=source/m['name'];dst=target/m['name'];old=src/'NAVHARD-plans.json';meta=load(src/'complete.json')
        if digest(old)!=meta['predictions_sha256'] or meta['state_sha256']!=m['sha256']:raise ValueError("Prediction checkpoint binding changed")
        plans=load(old)
        if set(plans)!=set(previous):raise ValueError("Mismatched old plan identities")
        changed={str(t):plans[str(s)] for t,s in zip(ids,previous,strict=True)}
        xy=lambda seq:hashlib.sha256(np.asarray(seq,dtype='<f8').tobytes()).hexdigest()
        before=xy([plans[str(s)] for s in previous]);after=xy([changed[str(t)] for t in ids])
        if before!=after:raise ValueError("Trajectory values changed")
        dst.mkdir(exist_ok=True);p=dst/'NAVHARD-plans.json'
        if p.exists() and load(p)!=changed:raise ValueError("Existing new predictions differ")
        if not p.exists():p.write_text(json.dumps(changed,separators=(',',':'))+'\n')
        meta.update(predictions_sha256=digest(p),original_prediction_sha256=digest(old),physical_values_sha256=after,source_identity_sha256=digest(corrected/'complete.json'))
        (dst/'complete.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(f"Restored {len(ids)} complete scene keys for each of {len(names)} heads, with identical trajectory values.",flush=True)

if __name__=='__main__':
    corpus=Path("runtime/corpus-lossless/NAVHARD");repair_features(corpus)
    repair_predictions(Path("runtime/final-single-navhard"),corpus,Path("runtime/final-single-navhard-lossless"))
