"""DSW-only strict official input/head/noise/output checks, not a latency result."""
from ob_common_v1 import *
import fcntl


def main():
 import torch,numpy as np,socket,io
 assert socket.gethostname().startswith('dsw-')
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 lock=(B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX)
 from ob_native_runtime_v1 import Runtime
 model=Runtime()
 p=read(S2/'manifests/PROTOCOL.json');gold=np.load(p['reference_sources']['IL_BASE']['reference']['path']);ids=[p['main_indices'][j] for j in [0,1,32,127]]
 cases={c['index']:c for c in p['cases']};where={int(v):j for j,v in enumerate(gold['indices'])};rows=[];actual=[]
 from b11_e2e_runtime import observations,prepare_vlm
 from model.utils.internvl_preprocess import load_image
 from PIL import Image
 for i in ids:
  c=cases[i];raw=dict(case=c,jpeg=[Path(c['images'][0]).read_bytes()],storage_read_ms=0.)
  trajectories=[]
  for noise in range(5):
   v=model.run(raw,noise=noise,capture=noise==0)
   error=float(abs(np.asarray(v['trajectory'])-gold['trajectories'][where[i],noise]).max());assert error<2e-4,(i,noise,error)
   if noise==0:
    front=Image.open(io.BytesIO(raw['jpeg'][0])).convert('RGB');features,_,_=observations(c);pixels=load_image(np.asarray(front),max_num=12)
    expected,flags=prepare_vlm(model.agent.backbone,features,pixels)
    for key in ['pixel_values','input_ids','attention_mask','position_ids']:assert torch.equal(model.captured['VLM_inputs'][key],expected[key].cpu()),(i,key)
    assert torch.equal(model.captured['VLM_inputs']['image_flags'],flags.cpu())
   trajectories.append(v['trajectory']);rows.append(dict(index=i,noise=noise,maximum_trajectory_error=error,official_end_to_end_ms_not_formal=v['end_to_end_ms']))
  actual.append(trajectories);print('B21_S3_OFFICIAL_DSW_CASE',i,flush=True)
 path=ROOT/'engineering/DSW_NATIVE_TRAJECTORIES_V1.npz'
 assert np.asarray(actual).shape==(4,5,8,3)
 with path.open('xb') as out:np.savez(out,indices=ids,trajectories=np.asarray(actual),reference=gold['trajectories'][[where[i] for i in ids]])
 save(ROOT/'acceptance/DSW_NATIVE_V1.json',dict(status='PASS_S3_PURE_OFFICIAL_NATIVE_INPUTS_HEAD_AND_FIVE_NOISE_OUTPUTS',time=stamp(),rows=rows,
  metadata=model.metadata,trajectories=ref(path),pixels_tokens_masks_positions_exact=True,not_a_formal_latency_result=True,original_official_forward_not_reimplemented=True,
  no_lm_head_removal_no_action_KV_cache_no_A_or_F=True))
 model.close();print('B21_S3_OFFICIAL_DSW_GATE_PASS',flush=True)


if __name__=='__main__':main()
