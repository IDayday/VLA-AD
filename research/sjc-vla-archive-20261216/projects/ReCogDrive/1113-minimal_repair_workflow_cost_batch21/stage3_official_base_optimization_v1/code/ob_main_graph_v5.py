"""Static launch graphs for A3 and the selected G5, preserving their roles/math."""
from ob_common_v1 import *
import types


class GraphCall:
 def __init__(self,function,inputs):
  import torch
  self.inputs={k:v.detach().clone() for k,v in inputs.items()};self.function=function
  stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
  with torch.cuda.stream(stream),torch.no_grad():
   for _ in range(3):self.output=function(self.inputs)
  torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize()
  self.graph=torch.cuda.CUDAGraph();begin=time.perf_counter()
  with torch.cuda.graph(self.graph),torch.no_grad():self.output=function(self.inputs)
  torch.cuda.synchronize();self.capture_seconds=time.perf_counter()-begin
 def __call__(self,inputs):
  assert self.inputs.keys()==inputs.keys()
  for k,v in inputs.items():
   assert v.shape==self.inputs[k].shape and v.dtype==self.inputs[k].dtype,(k,v.shape,v.dtype)
   self.inputs[k].copy_(v)
  self.graph.replay();return self.output


def make_runtime():
 import torch
 setup('main_graph')
 sys.path[:0]=['/mnt/yehr_workspace/DrivoR','/mnt/yehr_workspace/DrivoR/nuplan-devkit']
 import navsim.agents
 native='/mnt/yehr_workspace/DrivoR/navsim/agents'
 if native not in navsim.agents.__path__:navsim.agents.__path__.append(native)
 sys.path.insert(0,str(ROOT/'code'))
 from runtime_perf import Runtime,payload
 import b11_e2e_runtime as native
 protocol=read(S2/'manifests/PROTOCOL.json');model=Runtime(protocol['entries']['K32_MAIN'])
 # The upstream attention constructs arange(N_q), N_q=8, at every
 # block. Its repeated GPU max().item() is an unnecessary host barrier.
 # Keep the same passed indices and gathers; only omit the already-bounded
 # length check. Original cached cosine/sine values and precision stay intact.
 patched=[]
 for tag,head in [('A',model.model.head),('G',model.head)]:
  rope=head.model.rotary_embedder
  assert rope.max_seq_len_cached>=8
  original=rope.forward
  def bounded(self,x,position_ids):
   assert x.shape[-2]==8 and position_ids.shape==(1,8)
   index=position_ids.unsqueeze(1).unsqueeze(3).expand(-1,-1,-1,self.dim)
   cos=self.cos_cached.gather(2,index);sin=self.sin_cached.gather(2,index)
   return cos.to(dtype=x.dtype),sin.to(dtype=x.dtype)
  rope.forward=types.MethodType(bounded,rope);patched.append((rope,original))
 model.stage3_rotary_restore=patched
 model.stage3_original_ddim_t=model.head.ddim_t
 model.head.ddim_t=model.head.ddim_t.detach().cpu()
 assert torch.equal(model.head.ddim_t,model.stage3_original_ddim_t.cpu())
 # EtaFixed explicitly depends only on frozen eta_logit and batch size.
 # Preserve its exact original FP32 result; do not synchronize eta.item()
 # from the device at every step. This is not a new reward/noise schedule.
 from b21_flop_counter_v4 import CounterMode
 eta_module=model.head.eta;eta_type=type(eta_module);old_eta=eta_type.__call__
 with torch.no_grad(),CounterMode() as eta_counter:
  eta_value=old_eta(eta_module,torch.empty((1,8,3),device='cuda')).detach()
 model.stage3_eta_counter=eta_counter.result()
 def constant_eta(self,x):
  if self is eta_module:
   assert len(x)==1 and x.device==eta_value.device
   return eta_value
  return old_eta(self,x)
 eta_type.__call__=constant_eta;model.stage3_eta_restore=(eta_type,old_eta)
 case=next(c for c in protocol['cases'] if c['index']==protocol['warm_indices'][0])
 # Complete the existing unmodified raw path before graph capture; no DINO
 # worker may still be launching kernels during a global capture.
 with torch.no_grad():model.run(payload(case),variant='affine',keep=True)
 last=model.last;z=last['z'].cuda();mask=last['mask'].cuda();aux=last['aux'].cuda()
 inputs=dict(z=z,mask=mask,aux=aux,delta=model.constant_delta,probe=native.noise(case['token'])[None])
 original_A=model.model.forward;original_G=native.chain
 def A(e):
  model.proxy_cache.set_context(e['mask'],e['delta']);model.proxy_cache.affine=True;model.proxy_cache.begin(True)
  value=original_A(e);model.stage3_A_hits=model.proxy_cache.hits;model.proxy_cache.end();return value
 begin=time.perf_counter();A_graph=GraphCall(A,inputs)
 def G(e):return original_G(model.head,e['z'],e['aux'],e['draws'],model.head_cache,True)
 G_graph=GraphCall(G,dict(z=z,aux=aux,draws=native.noise(case['token'])))
 build=time.perf_counter()-begin
 def A_forward(self,e):
  value=A_graph(e);model.proxy_cache.hits=model.stage3_A_hits;return value
 def G_forward(head,z,aux,draws,cache,cache_enabled):
  if head is model.head and cache is model.head_cache and cache_enabled:return G_graph(dict(z=z,aux=aux,draws=draws))
  return original_G(head,z,aux,draws,cache,cache_enabled)
 model.model.forward=types.MethodType(A_forward,model.model);native.chain=G_forward
 model.stage3_graphs=(A_graph,G_graph);model.stage3_original_A=original_A;model.stage3_original_G=original_G
 model.stage3_graph_metadata=dict(capture_case_index=case['index'],capture_from_declared_warmup_not_speed_selection=True,
  GPU_graph_build_seconds=build,capture_seconds=A_graph.capture_seconds+G_graph.capture_seconds,
  dynamic_inputs=['z','mask','aux','delta','S0_preview_draws','current_output_draws'],
  preview_A_three_steps=True,selected_original_G_five_steps=True,
  no_random_draw_frozen_in_graph=True,all_33_candidates_jointly_scored=True,
  scoring_F_not_replaced=True,CPU_image_pipeline_and_VLM_unchanged=True,
  original_kernel_execution_order_and_precision_preserved=True,
  graph_removes_repeated_host_launches_and_redundant_rotary_host_barriers=True,
  original_rotary_gathers_indices_and_cos_sin_buffers_preserved=True,
  constant_ddim_schedule_metadata_on_CPU_same_integer_values=True,
  frozen_EtaFixed_exact_value_cached=True,eta_original_single_call_counter=model.stage3_eta_counter,
  removed_steady_eta_calls=5,
  logical_KV_reuse_counts_are_capture_path_counts_not_reexecuted_Python_counters=True)
 model.last=None;torch.cuda.empty_cache();return model


def close_runtime(model):
 import b11_e2e_runtime as native
 model.model.forward=model.stage3_original_A;native.chain=model.stage3_original_G
 for module,old in model.stage3_rotary_restore:module.forward=old
 model.head.ddim_t=model.stage3_original_ddim_t
 eta_type,old=model.stage3_eta_restore;eta_type.__call__=old
 model.pool.shutdown(wait=True)


def DSW():
 import fcntl,torch,numpy as np
 lock=(B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX)
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 assert read(ROOT/'acceptance/OFFICIAL_BASELINE_V1.json')['new_optimization_needed']
 model=make_runtime();p=read(S2/'manifests/PROTOCOL.json');cases={c['index']:c for c in p['cases']};gold=np.load(p['reference_sources']['K32_MAIN']['reference']['path']);where={int(i):j for j,i in enumerate(gold['indices'])}
 full=read(X/'workflow/scorers/K32_MAIN_L1_S20261027_R2/formal/epoch4/evaluation/TEST/COMPLETE.json');scores=np.load(full['result']['path']);lookup={int(i):j for j,i in enumerate(scores['indices'])}
 gaps={i:float(np.diff(np.sort(scores['scores'][lookup[i]])[-2:])[0]) for i in p['main_indices']}
 ids=list(dict.fromkeys([p['main_indices'][j] for j in [0,1,32,127]]+sorted(gaps,key=gaps.get)[:4]));rows=[]
 from runtime_perf import payload
 with torch.no_grad():
  for i in ids:
   for n in range(5):
    value=model.run(payload(cases[i]),variant='affine',output_noise=n)
    assert value['choice']==int(gold['choices'][where[i],n]),(i,n,value['choice'],gold['choices'][where[i],n])
    error=float(abs(np.asarray(value['trajectory'])-gold['trajectories'][where[i],n]).max());assert error<2e-4,(i,n,error)
    rows.append(dict(index=i,noise=n,choice=value['choice'],maximum_trajectory_error=error,engineering_request_ms=value['end_to_end_ms'],score_gap=gaps[i]))
   print('B21_S3_GRAPH_DSW_CASE',i,flush=True)
 save(ROOT/'acceptance/DSW_MAIN_GRAPH_V5.json',dict(status='PASS_S3_STATIC_A3_AND_SELECTED_G5_GRAPHS_DSW',time=stamp(),rows=rows,metadata=model.stage3_graph_metadata,
  small_gap_cases_included=True,not_formal_latency_or_full_TEST_acceptance=True,weights_unchanged=True,not_an_A_to_G_prefix=True))
 close_runtime(model);print('B21_S3_MAIN_GRAPH_DSW_PASS',flush=True)


if __name__=='__main__':DSW()
