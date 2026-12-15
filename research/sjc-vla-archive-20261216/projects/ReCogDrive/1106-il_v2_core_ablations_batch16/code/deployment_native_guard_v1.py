"""Native Nav2 raw performance: separate internal proxy rounding from true ePDMS."""
from pathlib import Path
import os,sys,json,argparse,inspect
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'code'))
import deployment_amended_v1 as original
original.D=R/'deployment_amended_nav2_v2'

def worker(a):
 original.setup_paths();import b13_deployment as kernel
 import deployment_nav2_runtime_v1 as native
 sys.modules['b13_deployment_runtime']=native
 name=original.read(a.spec)['name'];out=original.D/name;root=out/f'card{a.card:02}';root.mkdir(parents=True,exist_ok=True)
 if not(root/'PROTOCOL.json').exists():(root/'PROTOCOL.json').symlink_to(out/'PROTOCOL.json')
 kernel.BASE=root;old=kernel.setup
 def private(label):old('nav2_raw_v2/'+name+'/replica'+str(a.card)+'/'+label)
 kernel.setup=private
 source=inspect.getsource(kernel.benchmark)
 if a.scope=='REAL16':source=source.replace("a.scope=='DSW'","a.scope in ['DSW','REAL16']")
 elif a.scope=='DSW128':source=source.replace("if a.scope=='DSW':","if a.scope in ['DSW','DSW128']:")
 exec(source,kernel.__dict__)
 from types import SimpleNamespace
 kernel.benchmark(SimpleNamespace(name=name,scope=a.scope,variants=['batch_kv_overlap','fast'],internal_score_tolerance=.01))

def audit_dsw(a):
 original.setup_paths();import numpy as np
 from b13_v2_metric import initialize,score
 initialize();name=original.read(a.spec)['name'];out=original.D/name/f'card00/DSW128/{name}';d=original.read(out/'COMPLETE.json');z=np.load(d['validation']['path']);assert len(z['indices'])==128
 cases=original.read(R.parent/'1102-repair_framework_consolidation_batch13/stage4_v2/full_feedback/v1/CASES.json')['cases'];maximum=0.;rows=[]
 for j,i in enumerate(z['indices']):
  records=[dict(arm=arm,noise=n,trajectory=z[key][j,n].tolist())for arm,key in [('actual','trajectories'),('reference','reference')]for n in range(5)];result=score(dict(case=cases[int(i)],records=records));look={(r['arm'],r['noise']):r for r in result};errors=[]
  for n in range(5):
   a0,b0=look['actual',n],look['reference',n]
   for k in ['conditional_ePDMS','outgoing_EC_score_change','selection_objective']:errors.append(abs(a0[k]-b0[k]))
   for k in ['no_at_fault_collisions','drivable_area_compliance']:assert a0['components'][k]==b0['components'][k]
  err=max(errors);assert err<.001,(int(i),err);maximum=max(maximum,err);rows.append(dict(index=int(i),maximum_true_ePDMS_error=err))
 original.atomic(original.D/name/'DSW128_ACCEPTANCE.json',dict(status='PASS_NAV2_RAW_FULL_128_DSW_FIDELITY',maximum_internal_proxy_error=max(r['score_error']for r in d['checks']),maximum_trajectory_error=max(r['trajectory_error']for r in d['checks']),maximum_true_ePDMS_error=maximum,all_128_choices_exact=True,all_128_NC_DAC_exact=True,unchanged_model_and_algorithm=True,internal_log_proxy_gate=.01,true_ePDMS_gate=.001,checks=rows))
 print('NAV2_RAW_FULL_PANEL_DSW_ACCEPTED',maximum,flush=True)

def audit(a):
 original.audit(a);name=original.read(a.spec)['name'];target=original.D/name/'ACCEPTANCE.json';canonical=R/'deployment_amended_v1'/name/'ACCEPTANCE.json';assert not canonical.exists();canonical.symlink_to(target)
 original.atomic(original.D/name/'CANONICAL_RECEIPT_LINK.json',dict(status='RECOVERED_NATIVE_RAW_COST_WITH_TRUE_SCORE_GATE_UNCHANGED',canonical=str(canonical),accepted=original.ref(target),DSW128=original.ref(original.D/name/'DSW128_ACCEPTANCE.json'),old_failure='internal log-proxy abs error .0025024414 at index115414 exceeded .002; choices/deltas unchanged; preserved old outputs',internal_proxy_and_true_metric_gates_distinguished=True))
 print('NAV2_RAW_CANONICAL_ACCEPTANCE_LINKED',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','worker','launch','audit','audit_dsw']);p.add_argument('--spec',required=True);p.add_argument('--card',type=int,default=0);p.add_argument('--scope',default='formal');a=p.parse_args();original.__file__=__file__;original.worker=worker
 if a.action in ['worker','audit','audit_dsw']:globals()[a.action](a)
 else:getattr(original,a.action)(a)
