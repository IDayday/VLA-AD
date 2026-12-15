"""Measure how native driving phrases co-occur with motion in safe TRAIN scenes, conditional on road command and initial pace."""
from collections import defaultdict,Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv,gzip,json,re,math
import numpy as np
from state import DATA,read,write,SEEDS,MAIN_SEED
from common import FORMAL
START=set('accelerate approach begin brake come continue creep decelerate delay ease enter follow give hold keep let maintain move nudge pass proceed remain resume slow start stay steer stop straighten turn wait yield'.split())
VOCAB=set('a an the for to from behind ahead before at in into inside within your this my its our lane road left right slightly gently gradually steadily safely completely fully slowly cautiously clear enough more further further keep stay space distance speed steady constant stopped stationary ready any as while until off down up on and or forward back turn turning straight still down along through'.split())|START
def bin_of(v):return 0 if v<.35 else 1 if v<1.5 else 2 if v<3.5 else 3 if v<6.5 else 4 if v<10 else 5
def prefixes(text):
    toks=re.findall(r"[a-z]+|[,.;]",text.lower());out=set()
    for i,w in enumerate(toks):
        if w not in START or (i>0 and toks[i-1] not in ('and','then','to',';',',','.')):continue
        chunk=[]
        for v in toks[i:i+7]:
            if v not in VOCAB:break
            chunk.append(v)
            if 2<=len(chunk)<=6 and chunk[-1] not in ('and','or'):out.add(' '.join(chunk))
    return out
def load_shard(p,valid):
    rows=[]
    with gzip.open(p,'rb') as f:
        for line_id,line in enumerate(f):
            if not (b'"rl"' in line and b'20261122' in line):continue
            z=json.loads(line);t=z.get('token')
            if z.get('model')!='rl' or int(z.get('seed',0))!=MAIN_SEED or t not in valid or int(t[:4],16)%3!=0:continue
            plan=np.array(z['native_trajectory'],float);d=np.diff(np.vstack((np.zeros((1,2)),plan[:40,:2])),axis=0)
            speed=np.linalg.norm(d,axis=1)*10;initial=float(np.median(speed[:3]));terminal=float(np.median(speed[-3:]))
            yaw0=float(np.median(plan[:3,2]));yaw4=float(np.median(plan[37:40,2]));angle=math.degrees(math.atan2(math.sin(yaw4-yaw0),math.cos(yaw4-yaw0)))
            feat=(terminal-initial,terminal,float(np.linalg.norm(d,axis=1).sum()-4*initial),angle)
            rows.append((t,z['log_name'],z['input']['navigation'],bin_of(initial),feat,z['reasoning'],line_id))
    return rows
def main():
    ok=None
    for seed in SEEDS:
        safe=set()
        with gzip.open(FORMAL/f'nav-score/v1-train/v1-TRAIN/summary/rl-{seed}.csv.gz','rt') as f:
            for z in csv.DictReader(f):
                if float(z['score'])>=.7 and float(z['no_at_fault_collisions'])==float(z['drivable_area_compliance'])==1:safe.add(z['token'])
        ok=safe if ok is None else ok&safe
    files=sorted((FORMAL/'nav-inference/v1-train').glob('*/predictions.jsonl.gz'));assert files
    bins=defaultdict(list);ids=set();examples={};logs=defaultdict(set)
    with ThreadPoolExecutor(3) as pool:
        for p,rows in zip(files,pool.map(lambda f:load_shard(f,ok),files)):
            for t,log,nav,b,feat,text,line in rows:
                if t in ids:continue
                ids.add(t)
                for prefix in prefixes(text)|{'(all)'}:
                    for navgroup in (str(nav),'*'):
                        key=(navgroup,b,prefix);bins[key].append(feat);logs[key].add(log)
                        if key not in examples:examples[key]={'text':text,'file':str(p),'line':line,'token':t}
    assert len(ids)>12000,len(ids)
    records=[]
    for (nav,b,phrase),vals in bins.items():
        k=(nav,b,phrase)
        if phrase=='(all)' or len(vals)<10 or len(logs[k])<4:continue
        x=np.asarray(vals);base=np.asarray(bins[(nav,b,'(all)')])
        med=np.median(x,axis=0);normal=np.median(base,axis=0)
        records.append(dict(nav=nav,initial_speed_bin=b,phrase=phrase,n=len(x),logs=len(logs[k]),
                         median_speed_change_mps=round(float(med[0]),2),median_terminal_mps=round(float(med[1]),2),
                         fraction_terminal_below_0p2=round(float(np.mean(x[:,1]<.2)),3),
                         median_relative_progress_m=round(float(med[2]),2),median_heading_change_deg=round(float(med[3]),1),
                         conditional_median_offsets=np.round(med-normal,3).tolist(),example=examples[k]))
    write(DATA/'native-phrase-priors.json',{'distinct_train_scenes':len(ids),'complete_safe_population':len(ok),'seed':MAIN_SEED,
         'sampling':'token-first-16-bit modulo 3; deduped; three baseline runs NC=DAC=1 and PDMS>=70',
         'pace_definition':'median of native first 0.3s interval speeds; bins <0.35,1.5,3.5,6.5,10,else',
         'interpretation':'Observational language-motion association, for proposals only. Each counted pair requires target-specific official replay and review.',
         'rows':records});print(len(ids),len(records),flush=True)
if __name__=='__main__':main()
