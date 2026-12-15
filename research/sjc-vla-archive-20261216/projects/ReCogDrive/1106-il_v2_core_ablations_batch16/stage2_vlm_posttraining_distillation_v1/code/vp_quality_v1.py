"""Fixed original-IL quality groups and paired session intervals, after selection."""
from vp_common_v2 import *
import argparse
def main(exp):
    import numpy as np,pandas as pd
    accepted=read(ROOT/'acceptance'/f'{exp}_FULL_V1.json');assert accepted['status']=='PASS_VLM_POSTTRAINING_FULL_SELECTED_MODEL'
    meta=read(NV/'resources/DATA.json');rows=[]
    for pop in ['TRAIN','TUNE','TEST']:
        base=[];sources=[]
        for noise in range(5):
            p=IL/f'summary/{pop}/IL_BASE_S{noise}.csv';d=pd.read_csv(p,usecols=['index','score'],float_precision='round_trip').sort_values('index');base.append(d.score.to_numpy()*100);sources.append(ref(p))
        indices=d['index'].to_numpy();base=np.asarray(base).T;source=read(accepted['populations'][pop]['source']['path']);scores=np.load(source['result']['path']);assert scores.shape==base.shape
        q=base.mean(1);diff=(scores-base).mean(1);masks=[q<70,(q>=70)&(q<=90),q>90]
        groups=[dict(label=label,scenes=int(mask.sum()),mean_change=float(diff[mask].mean()),contribution=float(diff[mask].sum()/len(diff))) for label,mask in zip(['<70','[70,90]','>90'],masks)]
        assert abs(sum(g['contribution'] for g in groups)-(scores.mean()-base.mean()))<1e-10
        sessions=np.array([meta['rows'][int(i)]['session'] for i in indices]);names,owner=np.unique(sessions,return_inverse=True);n=np.bincount(owner);s=np.bincount(owner,weights=diff)
        rng=np.random.default_rng(SEED);draw=rng.integers(len(names),size=(2000,len(names)));boot=s[draw].sum(1)/n[draw].sum(1)
        rows.append(dict(population=pop,groups=groups,delta_IL=float(diff.mean()),paired_session_CI95=np.quantile(boot,[.025,.975]).tolist(),sessions=len(names),training_seed_uncertainty_not_included=True,
                 zero_removed_exposures=int(((base==0)&(scores>0)).sum()),zero_added_exposures=int(((base>0)&(scores==0)).sum()),Base_sources=sources,scores=source['result']))
    save(ROOT/'analysis'/f'{exp}_QUALITY_V1.json',dict(status='PASS_VLM_CORE_QUALITY_AND_SESSION_COMPARISONS',experiment=exp,definition='Original IL five-noise mean <70,[70,90],>90; training hard pool remains S0<70',rows=rows))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--experiment',required=True);main(p.parse_args().experiment)
