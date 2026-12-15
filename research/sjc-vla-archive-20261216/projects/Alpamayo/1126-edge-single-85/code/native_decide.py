"""Make the predeclared training-side selection and submit a fresh full test for the selected input calibration."""
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from checkpoint import TASK,read,save,digest,now,checked
from native_cohorts import REC,NAMES,SEEDS
from native_optics_branches import EXTRA
from native_extension import queue as extra_submit
ARMS=(*NAMES,*EXTRA)
from watch_visual import until
from submit_native import main as submit

def compare(a,b,stage):
    results={}
    for v in (1,2):
        frames=[]
        for n in (a,b):
            p=TASK/'records'/n/stage
            receipt=read(p/'ACCEPTED.json');csv=p/f'v{v}-paired.csv'
            assert receipt['archive']==digest(checked(n)/'CHECKPOINT.json')
            assert digest(csv)==read(p/f'v{v}.json')['csv']
            frames.append(pd.read_csv(csv,dtype={'token':str}))
        data=frames[0].merge(frames[1],on=['seed','token','log'],validate='one_to_one',suffixes=('_a','_b'))
        assert len(data)==len(frames[0])==len(frames[1])==3*receipt['endpoints'] and sorted(data.seed.unique())==SEEDS
        delta=100*(data.score_b-data.score_a)
        clusters=delta.groupby(data.log.str.rsplit('_',n=2).str[0]).agg(['sum','count'])
        ix=np.random.default_rng(26).integers(0,len(clusters),(10000,len(clusters)))
        dist=clusters['sum'].to_numpy()[ix].sum(1)/clusters['count'].to_numpy()[ix].sum(1)
        results[str(v)]=dict(reference=float(100*data.score_a.mean()),candidate=float(100*data.score_b.mean()),
                             delta=float(delta.mean()),session_ci=np.quantile(dist,[.025,.975]).tolist())
    return results

def main():
    folders=[TASK/'records'/n/'native384' for n in ARMS]
    until('strict native confirmation',[d/'ACCEPTED.json' for d in folders],
          [f for d in folders for f in d.glob('edge85*.json')],'native-selection-live.json')
    root=NAMES[0];scores={n:compare(root,n,'native384') for n in ARMS}
    def key(n):
        gains=[x['delta'] for x in scores[n].values()]
        return (min(gains),sum(gains)/2)
    eligible=[n for n in ARMS[1:] if key(n)[0]>0]
    winner=max(eligible,key=key) if eligible else root
    f=REC/'FREEZE.json'
    body=dict(winner=winner,archive=digest(checked(winner)/'CHECKPOINT.json'),reference=root,
              rule=digest(REC/'SELECTION-2.json'),confirmation=scores,full_seeds=SEEDS)
    if f.exists():assert all(read(f)[k]==val for k,val in body.items())
    else:save(f,dict(body,utc=now()));f.chmod(0o444)
    if winner!=root:(extra_submit if winner in EXTRA else submit)(winner,'nativefull')
    tested=list(dict.fromkeys([root,winner]));fs=[TASK/'records'/n/'nativefull' for n in tested]
    until('strict native full NAVTEST',[d/'ACCEPTED.json' for d in fs],[f for d in fs for f in d.glob('edge85*.json')],'native-full-live.json')
    paired=compare(root,winner,'nativefull')
    # A developmental candidate is an experimental result even if it fails the holdout.
    keep=winner if all(x['delta']>0 for x in paired.values()) else root
    s=read(TASK/'records'/keep/'nativefull/ACCEPTED.json')
    save(REC/'RESULT.json',dict(utc=now(),status='accepted',selected_on_development=winner,recommended=keep,
          complete_tested=tested,full_paired_vs_reference=paired,threshold_met=all(x>85 for x in s['scores'].values()),
          baseline_receipt=digest(fs[0]/'ACCEPTED.json'),selected_receipt=digest(fs[-1]/'ACCEPTED.json')))
    if read(TASK/'ACTIVE.json')['id']!=keep:
        subprocess.run([sys.executable,'-B',TASK/'code/checkpoint.py','activate',keep,'--reason','原生 2 Edge 单条轨迹；TUNE 冻结后完整 NAVTEST 双版验收。'],check=True)
    subprocess.run([sys.executable,'-B',TASK/'code/native_report.py'],check=True)
    print('full native result:',keep,s['scores'],flush=True)
if __name__=='__main__':main()
