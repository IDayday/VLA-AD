from nv2_common import *
def main():
 setup('raw_real16_gate');check_code();import numpy as np
 meta=read(ROOT/'resources/NAVHARD_CASES.json');rows=[]
 for rank in range(16):
  d=read(ROOT/f'navhard/inference/real16/rank{rank:03d}/COMPLETE.json');assert d['engineering_only'] and d['scenes']==1;t=d['tokens'][0];c=next(c for c in meta['cases'] if c['token']==t);p=read(ROOT/'navhard/predictions'/t/'COMPLETE.json');assert sha(p['artifact']['path'])==p['artifact']['sha256'];z=np.load(p['artifact']['path']);assert z['base'].shape==z['selected'].shape==(5,8,3) and np.isfinite(z['base']).all() and np.isfinite(z['selected']).all() and np.isfinite(z['query']).all() and np.isfinite(z['scores']).all();assert int(z['choice'])==int(z['scores'].argmax())
  if int(z['choice'])==0:assert np.array_equal(z['base'],z['selected'])
  rows.append(dict(token=t,synthetic=c['synthetic'],choice=int(z['choice']),five_noises=True))
 assert read(ROOT/'resources/RAW_DSW_GATE.json')['status']=='PASS_NV2_CURRENT_MODEL_RAW_INFERENCE';assert read(ROOT/'resources/NAVHARD_REACTIVE_DSW_GATE.json')['status']=='PASS_NV2_REAL_SYNTHETIC_REACTIVE_SCORE'
 atomic(ROOT/'resources/NAVHARD_REAL16_GATE.json',dict(status='PASS_NV2_NAVHARD_RAW_REAL16',time=stamp(),rows=rows,one_model_per_GPU=True),True);print('NAVHARD_REAL16_GATE_PASS',flush=True)
if __name__=='__main__':main()
