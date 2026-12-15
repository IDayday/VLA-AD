"""Long-lived official scorer pools, processing completed prediction batches while the PPU runs."""
import multiprocessing
import os
from pathlib import Path
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor

from checkpoint import TASK,read
from native_outcomes import produced
CODE=TASK.parent/'1121-first-baselines/code/navsim_r2'


def initialize(protocol,cpus,cache):
    global SETTINGS, PROTOCOL, SCORE
    os.sched_setaffinity(0,set(cpus))
    cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMBA_CACHE_DIR=str(cache/'numba'),MPLCONFIGDIR=str(cache/'mpl'))
    sys.path.insert(0,str(CODE))
    from score import runtime,scoring,score_case
    runtime(protocol);os.environ['NAVSIM_EXP_ROOT']=str(cache);SETTINGS=scoring(protocol);PROTOCOL=protocol;SCORE=score_case


def score_batch(cases,predictions,dest,archive,seeds):
    import pandas as pd
    begin=time.time()
    records=[];expected=0
    for c in cases:
        p=read(predictions/(c['token']+'.json'))
        assert p['token']==c['token'] and p['archive']==archive and p['seeds']==seeds and p['candidate_count']==1
        valid,_=produced(p,seeds);expected+=len(valid['seeds'])
        if valid['seeds']:records.extend(SCORE(PROTOCOL,c,valid,SETTINGS))
    df=pd.DataFrame(records)
    assert len(df)==expected and (not len(df) or not df.duplicated(['token','seed']).any())
    tmp=dest.with_suffix('.tmp');tmp.write_bytes(pickle.dumps(df,protocol=pickle.HIGHEST_PROTOCOL));tmp.replace(dest)
    return os.getpid(),PROTOCOL,begin,time.time()


class StreamScores:
    def __init__(self,cases,folder,predictions,archive,seeds,cpus):
        assert len(cpus)==32
        self.pending={}
        self.pools={}
        self.ready={}
        self.finished=0
        self.spans=[]
        for protocol in (1,2):
            p=folder/f'scores-v{protocol}';p.mkdir(exist_ok=True,parents=True)
            self.pools[protocol]=ProcessPoolExecutor(max_workers=16,mp_context=multiprocessing.get_context('spawn'),
                initializer=initialize,initargs=(protocol,cpus[(protocol-1)*16:protocol*16],folder/f'scorer-cache-{protocol}'))
            for i in range(0,len(cases),8):
                group=cases[i:i+8];dest=p/f'block-{i//8:04}.pkl'
                if dest.exists():self.finished+=1;continue
                self.ready[protocol,i]=({c['token'] for c in group},group,dest)
        self.ready=dict(sorted(self.ready.items(),key=lambda item:(item[0][1],item[0][0])))
        self.predictions=predictions;self.archive=archive;self.seeds=seeds

    def advance(self,done):
        for fut in list(self.pending):
            if fut.done():
                self.spans.append(fut.result());del self.pending[fut];self.finished+=1
        for (v,i),(tokens,group,dest) in list(self.ready.items()):
            if len(self.pending)>=160:break
            if not tokens<=done:continue
            fut=self.pools[v].submit(score_batch,group,self.predictions,dest,self.archive,self.seeds)
            self.pending[fut]=(v,i);del self.ready[v,i]

    def close(self):
        for p in self.pools.values():p.shutdown(wait=True,cancel_futures=True)
