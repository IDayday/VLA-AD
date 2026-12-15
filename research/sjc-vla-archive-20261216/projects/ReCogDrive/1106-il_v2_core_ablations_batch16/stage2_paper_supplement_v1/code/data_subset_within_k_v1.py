"""Read-only paired subset-versus-full comparisons within each fixed K."""
from comprehensive_data_v1 import load,read,ref,ROOT,B16
import json,numpy as np

def arrays(model,pop,baseline):
 receipt=read(model['receipt']['path'])
 if model['group']=='MAIN':
  from pathlib import Path
  record=read(Path(baseline['scorer']['path']).parent/f'evaluation/{pop}/COMPLETE.json')
 else:record=read(receipt['population_metrics'][pop]['source']['path'])
 source=record['result'];z=np.load(source['path']);ids=z['indices'].copy();values=z['selected_per_noise'].mean(1);z.close()
 assert abs(values.mean()-model['metrics'][pop])<1e-9
 return ids,values,source

def main():
 data=load();full={m['K']:m for m in data['models'] if m['group']=='A5_K' and m['K'] in [4,8]};full[32]=data['main'];assert set(full)=={4,8,32}
 meta=read(B16.parent/'1102-navsim_v2_epdms_evaluation/resources/DATA.json');rows=[]
 for model in sorted([m for m in data['models'] if m['group']=='DATA_K'],key=lambda m:(m['K'],m['fraction'])):
  k=model['K'];populations=[]
  for pop in ['TRAIN','TUNE','TEST']:
   ids,v,src=arrays(model,pop,data['baseline']);ri,rv,rs=arrays(full[k],pop,data['baseline']);assert np.array_equal(ids,ri)
   diff=v-rv;row=dict(population=pop,ordinary=float(v.mean()),full_same_K=float(rv.mean()),delta=float(diff.mean()),source=src,reference=rs)
   if pop=='TEST':
    sessions=np.asarray([meta['rows'][int(i)]['session'] for i in ids]);unique=np.unique(sessions)
    sums=np.asarray([diff[sessions==s].sum() for s in unique]);counts=np.asarray([(sessions==s).sum() for s in unique])
    draw=np.random.default_rng(20261116).integers(0,len(unique),(5000,len(unique)))
    row.update(session_groups=len(unique),session_paired95=np.quantile(sums[draw].sum(1)/counts[draw].sum(1),[.025,.975]).tolist())
   populations.append(row)
  rows.append(dict(K=k,fraction=model['fraction'],model=model['receipt'],full_model=full[k]['receipt'],populations=populations))
 assert len(rows)==9
 p=ROOT/'analysis/DATA_SUBSET_WITHIN_K_V1.json'
 with p.open('x') as f:json.dump(dict(status='COMPLETE_READONLY_WITHIN_K_DATA_QUANTITY_COMPARISON',rows=rows,
  confidence_unit='session blocks, five noises averaged inside each scene',bootstrap_draws=5000,seed=20261116,
  no_new_training_or_model_selection=True,not_training_seed_or_subset_sampling_uncertainty=True,
  common_full_D0_and_A_F_exposure_retained=True),f,indent=2)
 print('WITHIN_K_SUBSET_COMPARISONS_SAVED',str(p),flush=True)
 for row in rows:
  t=row['populations'][2];print(row['K'],row['fraction'],t['delta'],t['session_paired95'])
if __name__=='__main__':main()
