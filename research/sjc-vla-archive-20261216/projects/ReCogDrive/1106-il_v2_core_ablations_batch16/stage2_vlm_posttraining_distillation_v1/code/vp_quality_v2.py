"""Same explicit quality masks for new and historical matched head controls."""
from vp_common_v2 import *
import argparse
def main(exp):
    import numpy as np,pandas as pd
    accepted=read(ROOT/'acceptance'/f'{exp}_FULL_V1.json');assert accepted['status']=='PASS_VLM_POSTTRAINING_FULL_SELECTED_MODEL'
    cfg=read(ROOT/'configs'/f'{exp}.json');kind='SFT' if cfg['kind']=='SFT' else 'GRPO' if cfg['kind']=='GRPO' else None
    native_id=({'SFT':{'NAT':'S220','H50':'S219'},'GRPO':{'NAT':'S223','H50':'S222'}}[kind][cfg['sampling']]) if kind else None
    native=read(NATIVE/'acceptance'/f'{native_id}_FULL_ACCEPTANCE_V1.json') if native_id else None
    bank=read(read(B16/'resources/NEW_BASELINE.json')['feedback']['path']);meta=read(NV/'resources/DATA.json');rows=[]
    columns=['no_at_fault_collisions','drivable_area_compliance','driving_direction_compliance','traffic_light_compliance','time_to_collision_within_bound','ego_progress','lane_keeping','history_comfort','two_frame_extended_comfort']
    def frames(folder,base=False):
        packets=[]
        for n in range(5):
            p=folder/(f'IL_BASE_S{n}.csv' if base else f'S{n}.csv');d=pd.read_csv(p,float_precision='round_trip').sort_values('index')
            packets.append(d)
        return packets
    def scores(packets):return np.stack([x['score'].to_numpy()*100 for x in packets],1)
    def bootstrap(diff,sessions):
        names,owner=np.unique(sessions,return_inverse=True);n=np.bincount(owner);s=np.bincount(owner,weights=diff)
        rng=np.random.default_rng(SEED);draw=rng.integers(len(names),size=(2000,len(names)));v=s[draw].sum(1)/n[draw].sum(1)
        return dict(mean=float(diff.mean()),paired_session_CI95=np.quantile(v,[.025,.975]).tolist(),sessions=len(names),training_seed_uncertainty_not_included=True)
    for pop,count in [('TRAIN',85813),('TUNE',17475),('TEST',12146)]:
        base=frames(IL/'summary'/pop,True);source=read(accepted['populations'][pop]['source']['path']);model=frames(Path(accepted['populations'][pop]['source']['path']).parent)
        indices=base[0]['index'].to_numpy();assert len(indices)==count
        assert all(np.array_equal(x['index'],indices) for x in base+model)
        b,s=scores(base),scores(model);assert np.max(np.abs(s-np.load(source['result']['path'])))<1e-10
        q=b.mean(1);diff=(s-b).mean(1);masks=[q<70,(q>=70)&(q<=90),q>90]
        groups=[dict(label=label,scenes=int(mask.sum()),mean_change=float(diff[mask].mean()),contribution=float(diff[mask].sum()/len(diff))) for label,mask in zip(['<70','[70,90]','>90'],masks)]
        assert abs(sum(g['contribution'] for g in groups)-diff.mean())<1e-10
        sessions=np.array([meta['rows'][int(i)]['session'] for i in indices]);comparison=bootstrap(diff,sessions)
        components={col:dict(updated=float(np.mean([x[col].mean() for x in model])),IL_Base=float(np.mean([x[col].mean() for x in base]))) for col in columns}
        row=dict(population=pop,groups=groups,against_IL=comparison,components=components,exactly90_cases=int((q==90).sum()),
            zero_added_exposures=int(((b>0)&(s==0)).sum()),zero_removed_exposures=int(((b==0)&(s>0)).sum()),source=accepted['populations'][pop]['source'])
        if native:
            origin=next(x for x in native['rows'] if x['population']==pop);packet=read(origin['source']['path']);old=np.load(packet['result']['path'])
            assert old.shape==s.shape
            row['against_matched_native_head']=dict(experiment=native_id,source=origin['source'],**bootstrap((s-old).mean(1),sessions),
                quality_changes=[dict(label=label,mean_change=float((s-old)[mask].mean()),contribution=float((s-old)[mask].mean(1).sum()/count)) for label,mask in zip(['<70','[70,90]','>90'],masks)])
        if cfg['expert_teacher_only']:
            teacher=next(x for x in bank['rows'] if x['population']==pop);gain=teacher['Oracle_ePDMS']-b.mean()
            row['actual_fixed_teacher']=dict(ePDMS=teacher['Oracle_ePDMS'],source=teacher['result'],student_gain_absorption=float(diff.mean()/gain) if gain else None,
                joint_policy_teacher_not_per_case_independent_max=True)
        rows.append(row)
    save(ROOT/'analysis'/f'{exp}_QUALITY_V2.json',dict(status='PASS_VLM_QUALITY_COMPONENT_AND_MATCHED_CONTROL_COMPARISONS',experiment=exp,
        definition='Original IL five-noise mean <70,[70,90],>90; original native tables used >=90 and are not copied for these grouped comparisons',
        training_hard_pool_definition='Original IL S0<70; not these five-noise groups',rows=rows))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--experiment',required=True);main(p.parse_args().experiment)
