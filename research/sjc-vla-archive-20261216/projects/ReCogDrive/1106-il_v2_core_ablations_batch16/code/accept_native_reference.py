"""Bind the zero-training actual-trajectory reference only to the frozen main dose."""
from pathlib import Path
import json,hashlib
import numpy as np
R=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def ref(p):return dict(path=str(Path(p).resolve()),sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest())
def main():
 import sys;sys.path.insert(0,str(R/'frozen/train_v1'));from b13_v2_policy_math import compose
 base=read(R/'resources/NEW_BASELINE.json');cfg=read(base['config']['path']);label={1.:'L1',1.5:'L15',2.:'L2'}[base['dose']];root=R/f'native_actual/K32_NATIVE_{label}/formal';proof=read(root/'COMPLETE.json');ncfg=read(read(R/f'resources/K32_NATIVE_{label}_BASELINE.json')['config']['path']);assert ref(ncfg['feedback'])['sha256']==base['feedback']['sha256'];assert ncfg['native_head_source']==cfg['native_head_source'] and ncfg['driver_conditions']==cfg['driver_conditions'];fb=read(cfg['feedback']);paths=fb['arrays'];terms=np.load(paths['terms'],mmap_mode='r');edges=np.load(paths['edge'],mmap_mode='r');previous=np.load(fb['previous']);meta=read(R.parent/'1102-navsim_v2_epdms_evaluation/resources/DATA.json');metrics={};rounding=[]
 for row in proof['rows']:
  pop=row['population'];z=np.load(row['result']['path']);ids=np.array(meta['indices'][pop]);assert np.array_equal(z['indices'],ids);s=z['scores'];logits=z['component_logits'];assert s.shape==(len(ids),33) and logits.shape==(len(ids),33,6);assert np.array_equal(z['choice'],s.argmax(1));assert all(np.isfinite(z[k]).all() for k in z.files)
  logp=-np.logaddexp(0.,-logits.astype(float));a,b,c,d,e,f=np.moveaxis(logp,-1,0);v=np.stack([c+np.log(14.),d+np.log(15.),f+np.log(2.)],-1);top=v.max(-1);score=10*a+13*b+6*e+top+np.log(np.exp(v-top[...,None]).sum(-1))-np.log(31.);err=float(abs(score-s).max());assert err<.003;rounding.append(err)
  lookup={int(i):j for j,i in enumerate(ids)};prior=np.array([lookup.get(int(previous[i]),-1) for i in ids]);true=compose(terms[ids],edges[ids],prior,z['choice']);zero=compose(terms[ids],edges[ids],prior,np.zeros(len(ids),np.int64));assert abs(true-z['selected_per_noise']).max()<1e-10 and abs(zero-z['Base_per_noise']).max()<1e-10;assert abs(true.mean()-row['ePDMS'])<1e-10;metrics[pop]=row
 assert set(metrics)=={'TRAIN','TUNE','TEST'}
 out=R/'accepted/A7_NATIVE_REFERENCE.json';out.parent.mkdir(parents=True,exist_ok=True);assert not out.exists();out.write_text(json.dumps(dict(status='PASS_B16_A7_FULL_ORDINARY_REFERENCE',population_metrics=metrics,Oracle=fb['rows'],source=ref(root/'COMPLETE.json'),baseline=ref(R/'resources/NEW_BASELINE.json'),maximum_log_score_float64_reconstruction_error=max(rounding),single_front=True,zero_training=True,native_no_front_adaptation=True,all_candidates_jointly_scored=True,only_S0_for_choice=True,choice_fixed_S0_S4=True,actual_joint_EC_recomputed=True,native_comfort_not_v2_history_comfort=True,no_TUNE_calibration=True),indent=2)+'\n');print('B16_NATIVE_REFERENCE_ACCEPTED',label,metrics['TEST']['ePDMS'],flush=True)
if __name__=='__main__':main()
