"""Import only the independently accepted final K32, then instantiate matched ablations."""
from pathlib import Path
import json,hashlib,datetime,argparse,copy
import numpy as np
R=Path(__file__).resolve().parents[1];X=R.parent/'1106-il_v2_k32_cross_benchmark_evaluation'
def read(p):return json.loads(Path(p).read_text())
def ref(p):return dict(path=str(Path(p).resolve()),sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest())
def write(p,d):
 p.parent.mkdir(parents=True,exist_ok=True);assert not p.exists(),p;p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def main():
 f=read(X/'resources/FINAL_MODEL_V3.json');scope=read(X/'resources/ALL_IL_V2_ROUTE_SCOPE_AUDIT.json');assert f['K']==32 and f['uses_TEST'];cfg=read(f['config']['path']);geo=read(R/'resources/GEOMETRY_BASELINE.json');pair=read(geo['pairs']['path']);fb=read(cfg['feedback']);assert fb['K']==32 and fb['dose']==f['dose'];assert cfg['no_CEM'] and cfg['no_synthetic'];assert f['course'] if 'course' in f else cfg['course']=='DIRECT3'
 for key in ['config','auxiliary','scorer']:assert ref(f[key]['path'])['sha256']==f[key]['sha256']
 base=dict(geo,status='FROZEN_B16_NEW_K32_MAIN_CONFIGURATION',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),name='新主配置',seed=f['seed'],dose=f['dose'],epoch=f['epoch'],TEST=f['score'],config=f['config'],auxiliary=f['auxiliary'],scorer=f['scorer'],feedback=ref(cfg['feedback']),driver_conditions=ref(cfg['driver_conditions']),native_head_source=ref(cfg['native_head_source']),pairs_count=len(pair['rows']),final_selection=ref(X/'resources/FINAL_MODEL_V3.json'),all_IL_v2_scope=ref(X/'resources/ALL_IL_V2_ROUTE_SCOPE_AUDIT.json'),course=cfg['course'],selection_uses_TEST=True,no_CEM=True,no_synthetic=True)
 base.pop('construction_only_not_final_NEW_model',None);write(R/'resources/NEW_BASELINE.json',base)
 record=[]
 for p in read(R/'resources/K32_GEOMETRIES.json')['libraries']:
  g=read(p)
  if g['kind']=='A5_K' and g['K']==32:continue
  z=np.load(g['artifact']['path']);out=R/'libraries/NEW'/g['variant'];out.mkdir(parents=True,exist_ok=False);delta=(z['unit_delta_float64']*f['dose']).astype(np.float32);artifact=out/'LIBRARY.npz';np.savez(artifact,**{k:z[k] for k in z.files if k!='delta'},delta=delta)
  actual=np.sqrt(np.square(delta[1:].astype(float)).mean(1));assert np.max(actual)<=f['dose']*2*base['D0']+1e-7
  proof=dict(g,status='FROZEN_B16_FIXED_CENTRE_LIBRARY',branch='NEW',dose=f['dose'],training_seed=f['seed'],artifact=ref(artifact),source_baseline=ref(R/'resources/NEW_BASELINE.json'),unit_geometry=ref(p),physical_RMS=actual.tolist());write(out/'COMPLETE.json',proof);record.append(str(out/'COMPLETE.json'))
 write(R/'resources/NEW_LIBRARIES.json',dict(status='FROZEN_B16_NEW_LIBRARIES',baseline=ref(R/'resources/NEW_BASELINE.json'),libraries=record,K32_exactly_reused=True))
 c=copy.deepcopy(cfg);c.update(name=f'B16_NEW_A6_DIRECT_S{f["seed"]}',workflow_root=str(R/'workflow/NEW'),learning_rate=1e-4,auxiliary_kind='TOKEN_READOUT',light_blocks=2,light_width=256,light_queries=8,source_baseline=ref(R/'resources/NEW_BASELINE.json'),ablation='A6_DIRECT',initialization='fresh random shared two-block readout; native DrivoR attention and six heads; no historical learned A')
 write(R/'configs/NEW/A6_DIRECT.json',c)
 text=(R/'PLAN.md').read_text();text+='\n\n## 新主配置已冻结\n\n'+f'冻结时间：{base["time"]}。新主配置为 IL/v2、D48/K32/λ{f["dose"]}、训练seed {f["seed"]}、E{f["epoch"]}，最高单阶段TEST观察 {f["score"]:.6f} ePDMS；明确使用TEST观察挑选，不称验证集选择。各端到端消融沿用此力度与训练seed。独立K8路线及视觉头消融均取消；A5的小K仅为参数曲线。来源 resources/NEW_BASELINE.json。\n';(R/'PLAN.md').write_text(text)
 print('B16_NEW_MAIN_FROZEN',f['name'],f['dose'],f['seed'],f['score'],len(record),flush=True)
if __name__=='__main__':main()
