"""Compare CPU-loaded asset tensor structure, not a GPU peak measurement."""
import json,torch
from pathlib import Path
root=Path(__file__).resolve().parents[1];b=root/'operations/navhard_baseline_selection_20261125';out=[]
for f in ['worldengine_62c1_controlled_t2p5_render_inputs_20261125/lead_smooth_brake.json','worldengine_ad6a_t2p5_visual_probe_20261125/derived_worlds.json']:
 x=json.loads((b/f).read_text());r=x['source_row'];p=Path(r['asset_root'])/r['scene_id']/'background'/(r['scene_id']+'.ckpt');d=torch.load(p,map_location='cpu',weights_only=False);models=[]
 for name,item in d.items():
  st=item['state_dict']; means=st.get('gauss_params.means');assert means is not None
  models.append({'name':name,'base_gaussians':int(means.shape[0]),'state_tensor_bytes':sum(t.numel()*t.element_size() for t in st.values() if isinstance(t,torch.Tensor)),'type':str(item.get('config',{}).get('type'))})
 out.append({'source_train_token':r['source_train_token'],'file_bytes':p.stat().st_size,'asset_path':str(p),'models':models,'base_gaussians_total':sum(x['base_gaussians'] for x in models),'state_tensor_bytes_total':sum(x['state_tensor_bytes'] for x in models)})
result={'status':'cpu_asset_structure_compared','test_data_used':False,'gpu_hours':0,'accepted_for_training':False,'records':out,'scope':'Raw saved asset tensors only. Mirroring, temporal aggregation, buffers, visibility and rasterizer workspace can differ, so not GPU peak or proof of safe memory.'};(b/'worldengine_ad6a_t2p5_visual_probe_20261125/CPU_ASSET_MEMORY_STRUCTURE.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps([{k:v for k,v in a.items() if k not in ('models','asset_path')} for a in out]))
