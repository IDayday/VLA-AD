"""First-wave synthesis; does not waive required seed sensitivity review or mark final delivery."""
from b13_common import *
from b13_frontend_fit import BASE
import numpy as np

def selected_vector(config,pop):
 cfg=read(config);workflow=Path(cfg.get('workflow_root',ROOT/'stage1_workflow'));folder=workflow/'scorers'/cfg['name']/'formal';d=read(folder/'COMPLETE.json');receipt=folder/f'epoch{d["main_epoch"]}/evaluation/{pop}/COMPLETE.json';pack=np.load(read(receipt)['result']['path']);assert np.array_equal(pack['choice'],pack['scores'].argmax(1));return pack['indices'].copy(),pack['selected_PDMS'].copy(),pack['base_PDMS'].copy(),ref(receipt)

def main():
 check_code();meta=read(NV/'resources/DATA.json');manifest=read(BASE/'LIBRARIES.json');groups={};vectors={};sources=[];bands=[]
 for spec in manifest['libraries']:
  name=spec['name'];d=read(BASE/'acceptance'/name/'COMPLETE.json');assert d['full_TRAIN_TUNE_TEST'];statistics={};vectors[name]={}
  for pop in ['TRAIN','TUNE','TEST']:
   values=[];oracle=[]
   for model in d['models']:
    ids,selected,base,proof=selected_vector(model['config']['path'],pop);assert np.array_equal(ids,np.array(meta['indices'][pop]));values.append(float(selected.mean()));record=next(r for r in model['rows'] if r['population']==pop);oracle.append(record['Oracle_PDMS']);vectors[name].setdefault(pop,{})[model['seed']]=selected;sources.append(proof)
    for label,mask in [('Base_lt70',base<70),('Base_70to90',(base>=70)&(base<=90)),('Base_gt90',base>90)]:
     delta=selected-base;negative=delta[mask]<-1e-8;bands.append(dict(library=name,seed=model['seed'],population=pop,group=label,scenes=int(mask.sum()),delta=float(delta[mask].mean()) if mask.any() else 0.,overall_contribution=float(delta[mask].sum()/len(delta)),harm_fraction=float(negative.mean()) if mask.any() else 0.,mean_loss_on_harmed=float(-delta[mask][negative].mean()) if negative.any() else 0.))
   assert max(oracle)-min(oracle)<1e-10;statistics[pop]=dict(mean=float(np.mean(values)),training_seeds=len(values),training_seed_SD=float(np.std(values,ddof=1)) if len(values)>1 else None,Oracle_PDMS=oracle[0],Oracle_gap=float(oracle[0]-np.mean(values)),ordinary_delta=float(np.mean(values)-base.mean()))
  groups[name]=dict(library=spec,statistics=statistics,source=ref(BASE/'acceptance'/name/'COMPLETE.json'))
 contrast=[]
 for pop in ['TUNE','TEST']:
  ids=np.array(meta['indices'][pop]);session=np.array([meta['rows'][int(i)]['session'] for i in ids]);unique,inverse=np.unique(session,return_inverse=True);counts=np.bincount(inverse);boot=np.random.default_rng(2026111369).multinomial(len(unique),np.full(len(unique),1/len(unique)),4000);denominator=boot@counts
  def compare(reference,other,left,right,scope):
   delta=left-right;distribution=(boot@np.bincount(inverse,weights=delta))/denominator;contrast.append(dict(population=pop,reference=reference,other=other,ordinary_PDMS_difference=float(delta.mean()),descriptive_session_bootstrap95CI=np.quantile(distribution,[.025,.975]).tolist(),sessions=len(unique),scope=scope,not_training_seed_confidence=True,no_multiple_testing_correction=True))
  e1=vectors['E1_DIRECTION_MATCHED'][pop][20261026];r6=vectors['R6_FIXED_NATIVE_CLUSTERS'][pop][20261026]
  for spec in manifest['libraries']:
   name=spec['name']
   if name.startswith(('E2_','E3_')):compare('E1_DIRECTION_MATCHED',name,e1,vectors[name][pop][20261026],'same training seed26, independently fitted random bank; all three construction seeds retained')
   if name.startswith('E4_'):compare('R6_FIXED_NATIVE_CLUSTERS',name,r6,vectors[name][pop][20261026],'same fixed-bias structure, common nativeD48 and matched per-expert RMS; same training seed26')
  native=[];fixed=[]
  for seed in [20261026,20261027,20261028]:
   cfg=ROOT/f'configs/strength/L15_S{seed}.json';main_ids,main_scores,_,proof=selected_vector(cfg,pop);assert np.array_equal(main_ids,ids);native.append(main_scores);fixed.append(vectors['R6_FIXED_NATIVE_CLUSTERS'][pop][seed]);sources.append(proof)
  compare('native_main_mixed_operator_bank','R6_FIXED_NATIVE_CLUSTERS',np.mean(native,0),np.mean(fixed,0),'mean of three separate matched training-seed policies, not a score or prediction ensemble')
 atomic(BASE/'FIRST_WAVE_ACCEPTANCE.json',dict(status='PASS_B13_FRONT_END_FIRST_WAVE_FULL_COMPARISONS',time=stamp(),libraries=groups,contrasts=contrast,bands=bands,sources=sources,all_three_random_library_seeds_retained=True,required_training_repeat_review_pending=True,not_final_frontend_closeout=True),True);print('FRONT_END_FIRST_WAVE_READY_FOR_REPEAT_REVIEW',len(groups),flush=True)

if __name__=='__main__':main()
