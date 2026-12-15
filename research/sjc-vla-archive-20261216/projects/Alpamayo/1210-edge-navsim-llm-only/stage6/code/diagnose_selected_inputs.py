"""Read existing evaluation blocks and label caches, without rerunning the models."""
import sys
import pandas as pd
import numpy as np
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from source_data import ROOT, TASK, NAV_INDEX, read, frames_at, local_poses, global_planar
from analyze_mixed import test_poses
OUT=ROOT/'work/diagnose-selected'
S6=ROOT/'runs/selected65k-v2-b192-e04-r2'
S5=TASK/'stage5/runs/40-40-20-b384-m2-e05'
SEED=20261121
COLUMNS={'no_at_fault_collisions':'nc','drivable_area_compliance':'dac','driving_direction_compliance':'ddc',
         'traffic_light_compliance':'tlc','ego_progress':'ep','time_to_collision_within_bound':'ttc',
         'lane_keeping':'lk','history_comfort':'hc','two_frame_extended_comfort':'ec'}
def get_real(item):
    log,entries=item
    inputs=frames_at(NAV_INDEX/f'{log}.inputs.pkl')[2]
    labels=frames_at(NAV_INDEX/f'{log}.targets.pkl')
    return [(t,s,*inputs[i],labels[i][1][:9]) for t,s,i in entries]
def real():
    d=defaultdict(list)
    for r in read(ROOT/'data/navsim.json'):
        if r[0]=='navsim6': d[r[3]].append((r[2],r[1],r[4]))
    with ThreadPoolExecutor(4) as pool:
        records=[v for batch in pool.map(get_real,d.items()) for v in batch]
    assert len(records)==101393
    ids,splits,hs,cmds,fs=zip(*records)
    hs,fs=np.stack(hs),np.stack(fs)
    df=pd.DataFrame(dict(token=ids,split=splits,speed=2*np.linalg.norm(hs[:,-2,:2],axis=1),
                         history_turn=-np.rad2deg(hs[:,-2,2]),first_turn=np.rad2deg(fs[:,1,2]),
                         end_yaw=np.rad2deg(fs[:,-1,2]),end_y=fs[:,-1,1],end_x=fs[:,-1,0],
                         y1=fs[:,2,1],y2=fs[:,4,1],cmd=cmds))
    df['jump']=(df.history_turn-df.first_turn).abs()
    df.to_pickle(OUT/'real.pkl')
def get_short(item):
    path,entries=item
    frames=frames_at(path)
    for token,split,i in entries:
        assert frames[i]['token']==token
        xyz=np.array([global_planar(f) for f in frames[i-1:i+9]])
        h=local_poses(xyz,xyz[1])
        yield dict(token=token,split=split,speed=2*np.linalg.norm(h[0,:2]),
                   history_turn=-np.rad2deg(h[0,2]),first_turn=np.rad2deg(h[2,2]),
                   end_yaw=np.rad2deg(h[-1,2]),end_y=h[-1,1],end_x=h[-1,0],
                   y1=h[3,1],y2=h[5,1],cmd=int(np.argmax(frames[i]['driving_command'])))
def short():
    d=defaultdict(list)
    for r in read(ROOT/'data/navsim.json'):
        if r[0]=='navsim4': d[r[3]].append((r[2],r[1],r[5]))
    df=pd.DataFrame.from_records(v for item in d.items() for v in get_short(item))
    assert len(df)==935
    df['jump']=(df.history_turn-df.first_turn).abs()
    df.to_pickle(OUT/'short.pkl')
def truth():
    tokens,g,c=test_poses()
    assert len(tokens)==12146 and c.sum()==12095
    np.savez(OUT/'truth.npz',tokens=np.array(tokens),truth=g,continuous=c)
def extract(p):
    with np.load(p,allow_pickle=False) as a:
        assert int(a['seed'])==SEED
        return a['token'],a['plan']
def prepare(tag,root,hard):
    ident=read(root/'identity.json')
    assert ident['seed']==SEED and ident['candidates']==1
    if not hard: assert ident['observation_sha']==read(TASK/'runs/navtest/epoch-04/identity.json')['observation_sha']
    with ThreadPoolExecutor(4) as pool:
        tok,pred=zip(*pool.map(extract,sorted((root/'pred').glob('*.npz'))))
        tokens=np.concatenate(tok)
        plans=np.concatenate(pred)
        if hard:
            raw=pd.read_pickle(root/'v2/official-pair-scores.pkl').set_index('token')
        else:
            raw=pd.concat(pool.map(frames_at,sorted((root/'v2').glob('[0-9]*.pkl'))),ignore_index=True).set_index('token')
            for v in ['v1','v2']:
                scores=pd.read_csv(root/v/'scene-scores.csv',dtype={'token':str}).set_index('token')
                assert scores.index.is_unique and set(scores.index)==set(raw.index)
                raw[v]=scores.score
                assert abs(100*raw[v].mean()-read(root/'accepted.json')[v]['value'])<1e-7
                raw['session']=scores.session
    assert len(raw)==len(tokens)==len(set(tokens))==(5912 if hard else 12146)
    assert set(tokens)==set(raw.index) and raw.seed.eq(SEED).all() and raw.index.is_unique
    raw=raw.loc[tokens].rename(columns=COLUMNS)
    keep=['nc','dac','ddc','tlc','ep','ttc','lk','hc','log_name','frame_type']
    keep+=['ec','weight','score'] if hard else ['v1','v2','session']
    table=raw[keep].copy()
    table['first']=np.rad2deg(plans[:,0,2])
    for i in (0,1,3,5,7):
        for j,name in enumerate('xya'):table[name+str(i+1)]=plans[:,i,j]
    table['length']=np.linalg.norm(np.diff(plans[:,:,:2],axis=1,prepend=np.zeros((len(plans),1,2))),axis=2).sum(axis=1)
    if not hard:
        states=np.stack(raw.ego_simulated_states)
        dx,dy=(states[:,-1,:2]-states[:,0,:2]).T
        c,s=np.cos(states[:,0,2]),np.sin(states[:,0,2])
        table['trackerr']=np.hypot(dx*c+dy*s-plans[:,-1,0],dy*c-dx*s-plans[:,-1,1])
    table.sort_index().to_pickle(OUT/(tag+('_hard' if hard else '_test')+'.pkl'))
    print(tag,hard,len(table),flush=True)
if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    if sys.argv[1]=='real':real()
    if sys.argv[1]=='short':short()
    if sys.argv[1]=='truth':truth()
    if sys.argv[1]=='eval':
        for tag,r,e in [('base',TASK/'runs',4),('sel2',S6,2),('sel4',S6,4),('mix2',S5,2),('sel1',S6,1),('sel3',S6,3),('mix4',S5,4),('base2',TASK/'runs',2),('base3',TASK/'runs',3)]:
            prepare(tag,r/'navtest'/f'epoch-{e:02}',False)
            if tag not in ['base2','base3']:
                prepare(tag,TASK/'stage4/runs/navhard/plain/20261121' if tag=='base' else r/'navhard'/f'epoch-{e:02}'/str(SEED),True)
