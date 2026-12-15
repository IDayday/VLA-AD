"""Post hoc comparisons of fixed predictions. This file never changes training or scores."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from diagnose_selected_inputs import OUT, S5, S6, SEED, ROOT, TASK, read
from source_data import HARD_INDEX, digest

def history(split):
    return pd.read_csv(ROOT/f'records/cases/nav{split}.csv', dtype={'token':str}).set_index('token').sort_index()

def turn(speed, prev):
    return (speed > 2) & (speed <= 10) & prev.abs().between(2,10)

def heading(d):
    prev, nxt = d.history_turn,d.first_turn
    sign = np.sign(prev)
    return dict(n=len(d),previous=prev.abs().mean(),next_aligned=(nxt*sign).mean(),
                reversed_pct=100*(nxt*sign<0).mean(),jump_over3_n=((nxt-prev).abs()>3).sum(),
                jump_over3_pct=100*((nxt-prev).abs()>3).mean())

def motion(d):
    z=d[turn(d.speed,d.history_turn)]
    narrow=z[z.history_turn.abs().gt(3)&z.history_turn.abs().le(4)]
    return dict(n=len(d),above10_pct=100*(d.speed>10).mean(),turn=heading(z),three_to_four=heading(narrow),
                sustained_three_to_four=heading(narrow[narrow.end_yaw*np.sign(narrow.history_turn)>20]))

def train():
    roster=read(S6/'roster.json')
    assert digest(S6/'roster.json')==read(S6/'roster-accepted.json')['roster_sha256']
    assert roster==read(ROOT/'data/navsim.json')+read(ROOT/'v2/data/simscale-pdm-65k.json')
    real=pd.concat([pd.read_pickle(OUT/'real.pkl'),pd.read_pickle(OUT/'short.pkl')],ignore_index=True)
    teacher=pd.read_pickle(ROOT/'work/teacher.pkl')
    selected=pd.read_csv(ROOT/'v2/data/selected.csv')
    assert len(teacher)==237372 and len(selected)==65000 and len(real)==102328
    assert set(selected.child)=={r[2] for r in roster if r[0]=='simscale4'}
    syn=teacher.merge(selected[['child','hc','lk','score2','main','corrected','source_sha']],on=['child','source_sha'],validate='1:1')
    assert len(syn)==65000 and syn.hc.eq(1).all()
    prior=teacher[teacher.child.isin(pd.read_csv(ROOT/'data/selected.csv').child)]
    info={k:motion(x) for k,x in [('real',real),('raw_pdm',teacher),('v1_pdm',prior),('v2_pdm',syn)]}
    idx=pd.concat([real.set_index('token'),syn.set_index('child')])[['history_turn','first_turn','speed','jump']]
    assert idx.index.is_unique and len(idx)==len(roster)
    ordered=idx.loc[[row[2] for row in roster]]
    is_sim=np.array([row[0]=='simscale4' for row in roster])
    sharp=(turn(ordered.speed,ordered.history_turn)&(ordered.jump>3)).to_numpy()
    raw=np.where(is_sim,.5,1.)
    mass=np.zeros(len(raw))
    # Reconstruct the applied update-level normalization including tail padding.
    for e in range(4):
        order=np.random.default_rng(42+e).permutation(len(raw))
        weight=np.pad(raw[order],(0,96)).reshape(-1,192)
        norm=weight/weight.sum(axis=1,keepdims=True)
        mass[order]+=norm.ravel()[:len(raw)]
    assert np.isclose(mass.sum(),3488)
    info['pdm_fraction']=dict(examples=is_sim.mean(),nominal=raw[is_sim].sum()/raw.sum(),
                              normalized=mass[is_sim].sum()/mass.sum(),in_turn_jumps=mass[is_sim&sharp].sum()/mass[sharp].sum())
    rare=syn[turn(syn.speed,syn.history_turn)&(syn.jump>3)]
    info['jump_teacher']=dict(n=len(rare),hc_pass=rare.hc.sum(),lk_pass=rare.lk.sum(),score2=rare.score2.mean(),
                              recovery_main=rare.main.eq('recovery').sum(),curve_main=rare.main.eq('curve').sum())
    p=syn.merge(real,left_on='parent',right_on='token',suffixes=('_p','_r'))
    pairs=p[(p.speed_p-p.speed_r).abs().lt(1)&(p.history_turn_p-p.history_turn_r).abs().lt(1)
            &turn(p.speed_p,p.history_turn_p)&turn(p.speed_r,p.history_turn_r)&p.cmd_p.eq(p.cmd_r)]
    info['similar_parent_turn']=dict(n=len(pairs),parents=pairs.parent.nunique(),
        real=(pairs.first_turn_r*np.sign(pairs.history_turn_r)).mean(),pdm=(pairs.first_turn_p*np.sign(pairs.history_turn_p)).mean())
    return info

def optimization(folder,step):
    obj=read(folder/'train'/f'checkpoint-{step}/trainer_state.json')
    d=pd.DataFrame(obj['log_history'])
    assert d.step.tolist()==list(range(1,step+1))
    a=d.learning_rate
    return dict(steps=step,schedule_end=obj['max_steps'],lr_sum=a.sum(),epochs=[
        dict(step=int(g.step.max()),last_lr=g.learning_rate.iloc[-1],lr_sum=g.learning_rate.sum(),
             ce=g.future_traj_ce.mean(),expert=g.expert_diffusion.mean()) for _,g in d.groupby((d.step-1)//(step//4))],
        lr_jumps=[dict(step=int(d.step.iloc[i]),before=a.iloc[i-1],after=a.iloc[i])
                  for i in np.flatnonzero(a.diff()>5e-8)])

def motion_errors(d,truth,valid):
    result={}
    for i in (1,2,4,6,8):
        gt=truth[:,3+i]; angle=gt[:,2]
        dx,dy=d['x'+str(i)]-gt[:,0],d['y'+str(i)]-gt[:,1]
        lat=dy*np.cos(angle)-dx*np.sin(angle)
        lon=dx*np.cos(angle)+dy*np.sin(angle)
        result[str(i/2)]=dict(n=valid.sum(),abs_lat=lat[valid].abs().mean(),signed_lat=lat[valid].mean(),
                              abs_lon=lon[valid].abs().mean(),signed_lon=lon[valid].mean())
    return result

def model_turn(d,h):
    t=turn(h.speed,h.previous_deg)
    z=pd.DataFrame(dict(history_turn=h.previous_deg,first_turn=d['first']))
    return heading(z[t])

def test():
    a=history('test')
    b=pd.read_pickle(OUT/'base_test.pkl')
    gt=np.load(OUT/'truth.npz',allow_pickle=False)
    c=gt['continuous']; truth=gt['truth']
    assert list(gt['tokens'])==list(a.index) and b.index.equals(a.index) and np.allclose(b.v2,a.score)
    summary={}
    for f in sorted(OUT.glob('*_test.pkl')):
        d=pd.read_pickle(f)
        assert b.index.equals(d.index) and b.session.equals(d.session)
        m=(b.v2>0)&(d.v2==0)
        w=(b.v2==0)&(d.v2>0)
        delta=(d.v2-b.v2)*100
        pts=lambda mask:float(delta.where(mask,0).mean())
        both=(d.v2>0)&(b.v2>0)
        assert np.isclose(pts(m)+pts(w)+pts(both),delta.mean())
        n=d.dac.eq(0)&b.dac.eq(1)
        row=dict(v1=100*d.v1.mean(),v2=100*d.v2.mean(),zero=int(d.v2.eq(0).sum()),offroad=d.dac.eq(0).sum(),
                 nc_zero=d.nc.eq(0).sum(),metrics=100*d[['nc','dac','ddc','tlc','ep','ttc','lk','hc']].mean(),
                 lost=m.sum(),regained=w.sum(),lost_dac=(m&d.dac.eq(0)).sum(),lost_nc0=(m&d.nc.eq(0)).sum(),
                 lost_tlc=(m&d.tlc.eq(0)).sum(),lost_ddc=(m&d.ddc.eq(0)).sum(),lost_pts=pts(m),gain_pts=pts(w),
                 both_positive_pts=pts(both),zero_crossing_with_dac_change_pts=pts((m|w)&(b.dac!=d.dac)),
                 delta=delta.mean(),sessions_down=delta.groupby(d.session).mean().lt(0).sum(),
                 sessions=d.session.nunique(),track_error_m=d.trackerr.mean(),turn=model_turn(d,a),
                 errors=motion_errors(d,truth,c),speed={})
        for lo,hi in [(-1,2),(2,5),(5,10),(10,100)]:
            mask=(a.speed>lo)&(a.speed<=hi)
            row['speed'][str(lo)+'_'+str(hi)]=dict(n=mask.sum(),delta=delta[mask].mean(),points=pts(mask))
        if m.any():
            row['lost_errors']={k:motion_errors(v,truth,c&m) for k,v in [('base',b),('model',d)]}
            row['new_dac_errors']={k:motion_errors(v,truth,c&n) for k,v in [('base',b),('model',d)]}
        summary[f.stem.split('_')[0]]=row
    return summary

def hard():
    pairs=read(HARD_INDEX/'navhard-pairs.json')
    parent=pd.Series({p[i]:item[i] for item in pairs for i in range(2) for p in item[2]})
    idx=parent.index
    rows={}
    b=pd.read_pickle(OUT/'base_hard.pkl')
    h=history('hard')
    assert len(pairs)==225 and parent.nunique()==450 and len(parent)==5462
    assert set(parent)==set(b.index[b.frame_type==0]) and set(idx)==set(b.index[b.frame_type==1])
    def components(d):
        first=d.loc[parent.to_numpy(),'score'].to_numpy()
        child=d.loc[idx]
        assert np.allclose(child.weight.groupby(parent).sum(),1)
        return first,child.score*child.weight
    x,y=components(b)
    for p in sorted(OUT.glob('*_hard.pkl')):
        tag=p.stem.split('_')[0]
        d=pd.read_pickle(p)
        assert b.index.equals(d.index) and h.index.equals(d.index) and np.array_equal(d.frame_type+1,h.stage)
        u,v=components(d)
        scale=100/450
        agg=lambda field:(d.loc[parent.to_numpy(),field].to_numpy()*d.loc[idx,field]*d.loc[idx,'weight']).sum()*scale
        record=read(TASK/'stage4/records/navhard-plain-20261121.json' if tag=='base' else
                    (S6 if tag.startswith('sel') else S5)/f'navhard-epoch-0{tag[-1]}-20261121.json')
        assert record['seed']==SEED and record['pairs']==225 and record['coverage']==5912
        assert np.allclose([agg('score'),d.score[d.frame_type==0].mean()*100,v.sum()*scale],
                           [record[k] for k in ('value','stage1','stage2')],atol=1e-7,rtol=0)
        # Midpoint product identity splits the change exactly in two. Stage two includes reweighting.
        delta1=(u-x)*(y+v)/2*scale
        delta2=(v-y)*(x+u)/2*scale
        assert np.isclose((delta1+delta2).sum(),agg('score')-(x*y).sum()*scale)
        s=h.loc[idx]
        mask=(s.speed>2)&(s.speed<=10)&(s.previous_deg.abs()<2)
        q=idx[mask]
        delta=d.length.loc[q]-b.length.loc[q]
        lost=b.dac.loc[q].eq(1)&d.dac.loc[q].eq(0)
        regained=b.dac.loc[q].eq(0)&d.dac.loc[q].eq(1)
        groups={}
        for name,m in dict(slow=s.speed<=2,low_yaw=mask,turning=(s.speed>2)&(s.speed<=10)&(s.previous_deg.abs()>=2),fast=s.speed>10).items():
            groups[name]=dict(n=m.sum(),stage2_contribution=delta2[m].sum(),unweighted_dac_pct=100*d.loc[idx[m],'dac'].mean())
        rows[tag]=dict(score=agg('score'),stage1=record['stage1'],stage2=record['stage2'],
            stage1_points=delta1.sum(),stage2_points=delta2.sum(),stage2_with_baseline_branch_weights=(d.loc[idx,'score']*b.loc[idx,'weight']).sum()*scale,
            stage1_offroad=d.loc[parent.unique(),'dac'].eq(0).sum(),stage2_turn=model_turn(d.loc[idx],s),
            weighted={k:agg(k) for k in ['dac','lk','hc','nc','tlc','ep','ttc','ddc']},
            stage2_groups=groups,low_yaw_length_diff_m=delta.mean(),low_yaw_dac_lost=lost.sum(),
            low_yaw_dac_recovered=regained.sum(),low_yaw_lost_longer_by_1m=(delta[lost]>1).sum(),
            low_yaw_lost_length_diff_m=delta[lost].mean() if lost.any() else None)
        assert np.isclose(rows[tag]['weighted']['dac'],record['metric_values']['drivable_area_compliance'])
    return rows

def seed_check():
    gt=np.load(OUT/'truth.npz',allow_pickle=False)
    res={}
    for seed in (20261122,20261123):
        folder=TASK/'stage4/runs/navtest/plain'/str(seed)
        assert read(folder/'identity.json')['checkpoint']==read(TASK/'runs/navtest/epoch-04/identity.json')['checkpoint']
        tables=[]
        for p in sorted((folder/'pred').glob('*.npz')):
            with np.load(p) as z:
                assert int(z['seed'])==seed
                tables.append(pd.DataFrame({k+str(i):z['plan'][:,i-1,j] for j,k in enumerate('xy')
                    for i in (1,2,4,6,8)},index=z['token']))
        d=pd.concat(tables).sort_index()
        assert d.index.is_unique and d.index.tolist()==list(gt['tokens'])
        res[seed]=motion_errors(d,gt['truth'],gt['continuous'])['4.0']
    return res

def convert(obj):
    if isinstance(obj,pd.Series):return obj.to_dict()
    if isinstance(obj,np.generic):return obj.item()
    raise TypeError(type(obj))

if __name__=='__main__':
    result={'seed':SEED,'navtest':test(),'navhard':hard(),'labels':train(),'baseline_other_seeds':seed_check(),
            'optimizer':{k:optimization(folder,steps) for k,folder,steps in
                         [('base',TASK/'runs',5268),('mixed',S5,6184),('selected',S6,3488)]}}
    summary=read(ROOT/'records/adaptive-primary-results.json')
    for row in summary['rows']:
        key='sel'+str(row['epoch'])
        assert np.allclose([result['navtest'][key]['v1'],result['navtest'][key]['v2'],result['navhard'][key]['score']],
                           [row['pdms'],row['epdms'],row['navhard']],atol=1e-7,rtol=0)
    result['status']='PASS'
    result['notes']=['base = pure nCoC epoch 4; mix = previous 40/40/20; sel = selected PDM; suffix is epoch.',
                     'Turn window: (2,10] m/s and absolute turning in prior 0.5 s from 2 to 10 deg. Three_to_four uses (3,4] deg.',
                     'Teacher measurements use adjacent nominal 0.5 s poses before action fitting. Normalized mass is a loss weight, not a gradient norm.',
                     'Motion errors are against the recorded future in the local frame of its heading, only 12095 continuous NAVTEST scenes.',
                     'NAVHARD attributes the product difference symmetrically within each of 450 starts. Stage two includes model-dependent branch weights.',
                     'Observational, one shared primary seed; the numerical decomposition is not causal attribution.']
    out=ROOT/'records/selected-diagnosis.json'
    out.write_text(json.dumps(result,indent=2,allow_nan=False,default=convert)+'\n')
    print(out)

