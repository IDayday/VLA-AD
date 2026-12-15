"""Necessary raw-image cost reference, no architecture/search experiment."""
from pathlib import Path
import os,sys,json,hashlib,argparse,copy
R=Path(__file__).resolve().parents[1];X=R.parent/'1106-il_v2_k32_cross_benchmark_evaluation'
def read(p):return json.loads(Path(p).read_text())
def ref(p):return dict(path=str(Path(p).resolve()),sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest())
def prepare(a):
 final=read(a.selection);cfg=read(final['config']['path']);label={1.:'L1',1.5:'L15',2.:'L2'}[cfg['lambda_fixed']];native=R/f'native_actual/K32_NATIVE_{label}/formal';assert read(native/'COMPLETE.json')['status']=='COMPLETE_B16_A7_FULL_NATIVE_ACTUAL_TRAJECTORY_SCORING';out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
 # A transparent unchanged native-weight link supplies the standard harness's
 # receipt layout. This is not a trained/adapted scoring checkpoint.
 root=out/'native_frozen';root.mkdir();weight=root/'weights.pt';weight.symlink_to('/mnt/yehr_workspace/DrivoR/model_weight/drivor_Nav1_25epochs.pth');e=root/'evaluation/TEST';e.mkdir(parents=True);original=read(native/'TEST/RESULTS.npz') if False else next(r for r in read(native/'COMPLETE.json')['rows'] if r['population']=='TEST');(e/'COMPLETE.json').write_text(json.dumps(dict(status='FROZEN_UNCHANGED_NATIVE_A7_TEST_REFERENCE',result=original['result'],source=str(native/'COMPLETE.json')))+'\n')
 panel=read(R.parent/'1102-repair_framework_consolidation_batch13/stage7_deployment/PROTOCOL.json');entry={k:final[k] for k in ['config','auxiliary','epoch']};entry.update(name='IL_NATIVE_ACTUAL_K32',Base_only=False,scorer=dict(path=str(weight.absolute()),sha256=hashlib.sha256(weight.read_bytes()).hexdigest()),unused_auxiliary_reference_not_loaded=True,native_scorer_no_training=True);panel.update(entries=[entry],selection=ref(a.selection),only_current_front=True,raw_end_to_end=True,native_actual_S0_joint_candidates=33,timing_repetitions_not_noise_seeds=True);(out/'PROTOCOL.json').write_text(json.dumps(panel,indent=2)+'\n');print('NATIVE_A7_RAW_PROTOCOL_READY',label,flush=True)
def worker(a):
 sys.path[:0]=[str(R/'frozen/train_v1'),str(X/'frozen/performance_v1'),str(R/'code'),str(X/'code')];import b13_deployment as kernel
 import native_reference_runtime as runtime;sys.modules['b13_deployment_runtime']=runtime
 out=Path(a.output);root=out/f'card{a.card:02d}';root.mkdir(parents=True,exist_ok=True);link=root/'PROTOCOL.json'
 if not link.exists():link.symlink_to(out/'PROTOCOL.json')
 kernel.BASE=root
 from types import SimpleNamespace
 kernel.benchmark(SimpleNamespace(name='IL_NATIVE_ACTUAL_K32',scope=a.scope,variants=['batch_kv_overlap','fast'],internal_score_tolerance=.002))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','worker']);p.add_argument('--selection',default=str(X/'resources/FINAL_MODEL_V3.json'));p.add_argument('--output',default=str(R/'deployment_native_reference_v1'));p.add_argument('--scope',default='DSW');p.add_argument('--card',type=int,default=0);a=p.parse_args();globals()[a.action](a)
