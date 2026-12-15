"""Re-score accepted neighboring behavior at the target frame as an offline reference."""
from collections import Counter
from pathlib import Path
from functools import lru_cache
import math
import numpy as np
from state import DATA,WORK3,SEEDS,read,write,original,case
from scoring import Scoring
from criteria import evaluate
from nav_input import load_frames
from policy import yaw_from_quaternion
@lru_cache(1)
def engine():return Scoring()
def wrap(a):return (a+np.pi)%(2*np.pi)-np.pi

def shift(t,donor,offset,raw):
    cq=case(t)['query'];dq=case(donor)['query'];assert cq['raw_path']==dq['raw_path']
    frames=load_frames(cq['raw_path']);i=cq['frame_index'];j=dq['frame_index']
    assert t==frames[i]['token'] and donor==frames[j]['token'] and j-i==offset
    section=frames[min(i,j):max(i,j)+1]
    if any(b['sample_prev']!=a['token'] or abs(b['timestamp']-a['timestamp']-500000)>25000 for a,b in zip(section,section[1:])):return None
    if not all(np.allclose(f['lidar2ego'],np.eye(4)) for f in section):return None
    arr=np.vstack((np.zeros((1,3)),np.array(raw)))
    def rebase(track,pose):
        a=pose[2];c=np.cos(a);s=np.sin(a)
        return np.column_stack(((track[:,:2]-pose[:2])@np.array([[c,-s],[s,c]]),wrap(track[:,2]-a)))
    if offset<0:
        start=-offset*5
        return rebase(arr[np.arange(5,41,5)+start],arr[start])
    # TRAIN-only logged prefix places the donor maneuver at its actual later entry.
    absolute=np.array([list(f['ego2global_translation'][:2])+[yaw_from_quaternion(*f['ego2global_rotation'])] for f in section])
    prefix=rebase(absolute,absolute[0]);end=prefix[-1]
    c=np.cos(end[2]);s=np.sin(end[2])
    tail=arr[np.arange(5,5*(8-offset)+1,5)]
    local=np.column_stack((tail[:,:2]@np.array([[c,s],[-s,c]])+end[:2],wrap(tail[:,2]+end[2])))
    return np.vstack((prefix[1:],local))
def smooth(arr,v0):
    if arr is None:return False
    d=np.diff(np.vstack((np.zeros((1,3)),arr)),axis=0)
    v=np.linalg.norm(d[:,:2],axis=1)*2
    return len(arr)==8 and abs(v[0]-v0)<2.5 and np.max(np.abs(np.diff(v)))<3.5 and np.max(np.abs(wrap(d[:,2])))<.7
def run(t,neighbors,pairs):
    dest=DATA/'sibling-reference'/f'{t}.json'
    if dest.exists():return
    e=read(WORK3/'evidence'/t/'ready.json');v0=math.hypot(*e['ego_velocity'][-1][:2]);eng=engine();tc=case(t);opts=[]
    for offset,donor in neighbors:
        if donor not in pairs:continue
        p=pairs[donor];dc=case(donor);d=Path(p['chosen']['path']); orig=original(dc)
        if e['input']['navigation']!=orig['input']['navigation']:continue
        models={};controls={}
        for s in SEEDS:
            k=str(s)
            pred=read(d/f'{s}.inference.json') if p['chosen']['format']=='v1' else read(d/'inference.json')['runs'][k]
            models[k]=shift(t,donor,offset,pred['native_trajectory'])
            controls[k]=shift(t,donor,offset,original(dc,s)['native_trajectory'])
        if not all(smooth(a,v0) for a in list(models.values())+list(controls.values())):continue
        transformed={m:{k:eng(tc,x)['metrics'] for k,x in rows.items()} for m,rows in [('corrected',models),('original',controls)]}
        gates={m:evaluate(v,tc['scores']) for m,v in transformed.items()}
        opts.append({'donor':donor,'frame_offset':offset,'parent':str(d),'donor_text':p['chosen']['style']['corrected'],
            'original_donor_text':p['chosen']['style']['original'],'scores':gates,
            'source_corrected_alignment':p['execution_alignment'],'target_rebased_three_seed_submissions':{k:x.tolist() for k,x in models.items()}})
    write(dest,{'token':t,'candidates':opts,'feasible_reference_count':sum(o['scores']['corrected']['accepted'] for o in opts)})
def main():
    opts=read(DATA/'success-neighbor-frames.json');accepted=read(DATA/'accepted-pairs.json');roster=read(DATA/'roster.json')
    counts=Counter();per={i:[] for i in range(1,9)}
    for t,lst in opts.items():
        if t in accepted:continue
        run(t,lst,accepted);o=read(DATA/'sibling-reference'/f'{t}.json')
        if o['feasible_reference_count']:per[roster[t]['group']].append(t);counts['scenes_with_passing_reference']+=1
        counts['checked_scenes']+=1
        counts['passing_only_after_corrected_donor']=counts['passing_only_after_corrected_donor']+int(any(x['scores']['corrected']['accepted'] and not x['scores']['original']['accepted'] for x in o['candidates']))
    write(DATA/'sibling-reference-index.json',{'counts':counts,'by_group':per});print(counts)
if __name__=='__main__':main()
