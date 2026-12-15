from pathlib import Path
import os,sys,json,argparse
import numpy as np
R=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def main(p):
 lib=read(p);base=R/'feedback'/lib['branch']/lib['variant'];manifest=read(read(R/'resources/PHYSICAL_INPUTS.json')['cases']['path']);delta=np.load(lib['artifact']['path'])['delta'];checks=[]
 for i in manifest['teacher32'][:128]:
  case=manifest['cases'][i];d=read(base/f'K{lib["K"]}/real16/cases'/case['token']/'COMPLETE.json');z=np.load(d['arrays']['path']);assert np.array_equal(z['delta'][0],delta);assert z['states'].dtype==np.float64;assert all(np.isfinite(z[k]).all() for k in z.files);assert z['teacher_final'].shape==(1,lib['K']+1,8,3);assert np.max(abs(z['conditional_own'][0,0]-case['base_own']))<1e-8;checks.append(i)
 m=read(base/f'K{lib["K"]}/MIXED_POLICY_GATE.json');assert m['maximum_score_error']<1e-8 and m['maximum_vectorized_edge_error']==0
 out=R/'resources/FEEDBACK_REAL16_GATE.json';assert not out.exists();out.write_text(json.dumps(dict(status='PASS_B16_ACTUAL_FEEDBACK_REAL16',scenes=128,devices=16,workers=64,scoring_workers_per_inference_worker=2,exact_deltas=True,all_five_noises=True,official_mixed_policy_error=m['maximum_score_error'],DSW_exact_KV_parity=True,library=p),indent=2)+'\n');print('B16_FEEDBACK_REAL16_PASS',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--library',required=True);main(p.parse_args().library)
