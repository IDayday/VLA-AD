"""Pair independently calibrated policies on pre-sealed training-side populations."""
import argparse
import numpy as np
import pandas as pd
from checkpoint import TASK,checked,digest,read,save
PARENT='v008-original-residual'

def compare(name,stage,parent=PARENT,filename='PARENT_COMPARISON.json'):
    result={}
    for v in (1,2):
        frames=[]
        for who in (parent,name):
            directory=TASK/'records'/who/stage
            info=read(directory/f'v{v}.json')
            assert info['sha256']==digest(checked(who)/'CHECKPOINT.json') and info['status']=='accepted'
            frame=pd.read_csv(directory/f'v{v}-paired.csv',dtype={'token':str})
            n={'dev2048':2048,'confirm3072':3072}[stage]
            assert len(frame)==n*3 and frame.token.nunique()==n
            frames.append(frame)
        combined=frames[0].merge(frames[1],on=['token','log','seed'],validate='one_to_one',suffixes=('_parent','_child'))
        assert len(combined)==n*3 and np.allclose(combined.old_parent,combined.old_child,rtol=0,atol=1e-12)
        delta=(combined.new_child-combined.new_parent)*100
        by=delta.groupby(combined.log.str.rsplit('_',n=2).str[0]).agg(['sum','count'])
        assert len(by)==16
        ids=np.random.default_rng(27).integers(0,len(by),(10000,len(by)))
        boots=by['sum'].to_numpy()[ids].sum(1)/by['count'].to_numpy()[ids].sum(1)
        result[v]=dict(parent=float(combined.new_parent.mean()*100),child=float(combined.new_child.mean()*100),
                       delta=float(delta.mean()),ci=np.quantile(boots,[.025,.975]).tolist(),tokens=n)
    dest=TASK/'records'/name/stage/filename
    save(dest,dict(parent=parent,version=name,stage=stage,results=result))
    return result

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('name');a.add_argument('stage');v=a.parse_args();print(compare(v.name,v.stage))
