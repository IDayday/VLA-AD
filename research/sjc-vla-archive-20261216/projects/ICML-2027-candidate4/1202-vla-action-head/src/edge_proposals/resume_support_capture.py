"""Resume only missing immutable action surfaces, one isolated inference process at a time."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from own_support import COPIES, ROOT, path, read, sha, tokens_for, write

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('role',choices=['fit','design','confirm']);a=p.parse_args();all_sha={}
    for bone,seed in COPIES:
        folder=path(a.role,bone,seed);receipt=folder/'complete.json'
        if not receipt.is_file():
            for attempt in range(3):
                threads='4' if attempt==0 else '1';env=dict(os.environ,OPENBLAS_NUM_THREADS=threads,OMP_NUM_THREADS=threads,MKL_NUM_THREADS=threads,PYTHONFAULTHANDLER='1')
                proc=subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('own_support.py')),'capture','--role',a.role,'--bone',bone,'--seed',str(seed),'--threads',threads],env=env)
                if proc.returncode==0:break
                print('capture retry',bone,seed,proc.returncode,flush=True)
            else:raise RuntimeError(f'All isolated attempts failed for {bone}/{seed}')
        r=read(receipt)
        if r['smoke'] or r['rows']!=len(tokens_for(a.role)) or any(r[field]!=sha(folder/name) for name,field in [('actions.npz','actions_sha256'),('latent.npy','latent_sha256'),('original-logits.npy','logits_sha256')]):raise ValueError('Recovered command surface did not verify')
        all_sha[f'{bone}-{seed}']=sha(receipt)
    write(ROOT/a.role/'captures.json',{'role':a.role,'sha':all_sha})
