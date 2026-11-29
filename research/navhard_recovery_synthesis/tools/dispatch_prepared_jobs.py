"""Launch a prepared immutable manifest after exact container and occupant checks."""
import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import shlex

ROOT=Path(__file__).resolve().parents[1]
PYTHON='/root/miniconda3/envs/navsim/bin/python'
LAUNCHER='/mnt/project/skill/stable-gpu-job-launch/scripts/stable_gpu_launcher.py'
BINDINGS={
 'training-vlawm-tsinghua-zt4-worker-0':('53d41d45-7856-4946-b883-aa9f88a57cf8','pm-a2b10007'),
 'zhangt-tsinghua-worker-7-worker-0':('bc35d5d6-00fa-4870-938a-7a0cd5dd7443','pm-7f660001'),
 'zhangt-tsinghua-worker-4-worker-0':('3432cd00-5354-4c87-bc32-3b3b5198fa9c','pm-a2b10010'),
 'training-vlawm-tsinghua-zt5-worker-0':('f10d378b-ed2b-431f-b5e8-46284a2f4d1e','pm-dc2d0003'),
}

def require_current_resource_permission(host):
 """Latest task-specific user pauses override the historical resource grant."""
 path=ROOT/'operations/RESOURCE_USE_PAUSE_20261125.json'
 if path.exists():
  decision=json.loads(path.read_text())
  assert decision['task_root']==str(ROOT)
  assert host not in decision['paused_hosts'], f'Resource use paused by user: {host}'

def sharing_admission(spec, host):
 """Task-scoped user grant; old manifests retain their original occupancy rule."""
 require_current_resource_permission(host)
 if not spec.get('resource_sharing_authorization'):
  return None
 path=Path(spec['resource_sharing_authorization']).resolve()
 assert path==ROOT/'operations/RESOURCE_SHARING_AUTHORIZATION_20261125.json'
 auth=json.loads(path.read_text())
 assert auth['task_root']==str(ROOT) and host in auth['allowed_hosts']
 assert auth['gpu_colocation_with_available_memory_allowed'] is True
 assert auth['preserve_existing_jobs'] is True
 if spec.get('first_run_memory_probe')=='be726_idm_recovery_video':
  # First use of this reconstruction: pin the reviewed single-scene watchdog,
  # require shared-card headroom, and do not reuse a different asset's peak.
  out=ROOT/'operations/be726_idm_recovery_render_20261126'
  assert host=='zhangt-tsinghua-worker-4-worker-0' and spec['gpus']==[0]
  assert Path(spec['out_root']).resolve()==out and spec['maximum_optimizer_updates']==0
  lines=(out/'jobs.tsv').read_text().splitlines();assert len(lines)==1
  name,gpu,command=lines[0].split('\t',2);assert name=='be726_idm_recovery_render' and gpu=='0'
  for filename,digest in spec['pinned_scripts_sha256'].items():
   script_path=(ROOT/'tools'/filename).resolve();assert script_path.parent==ROOT/'tools'
   assert hashlib.sha256(script_path.read_bytes()).hexdigest()==digest
  assert set(spec['pinned_scripts_sha256'])=={'be726_idm_recovery_render_watchdog.py','render_be726_idm_recovery_pair.py'}
  argv=shlex.split(command)
  env=['env','OMP_NUM_THREADS=4','OPENBLAS_NUM_THREADS=4','MKL_NUM_THREADS=4','CUDA_HOME=/usr/local/cuda',
       'TORCH_CUDA_ARCH_LIST=8.0','MAX_JOBS=4',f'TORCH_EXTENSIONS_DIR={ROOT}/envs/torch_extensions',
       f'PATH={ROOT}/envs/renderer_packages/bin:/root/miniconda3/envs/navsim/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin']
  assert argv==env+['timeout','--signal=TERM','--kill-after=20s','630s',PYTHON,str(ROOT/'tools/be726_idm_recovery_render_watchdog.py')]
  return {'authorization':str(path),'admission_kind':'bounded_first_be726_MTGS_render',
    'torch_allocator_cap_bytes':8*1024**3,'native_cuda_not_allocator_capped':True,
    'maximum_optimizer_updates':0,'maximum_wall_seconds':650,'minimum_free_mb':max(spec['minimum_free_mb'],24576)}
 if spec.get('first_run_memory_probe') in ('alpasim_mtgs_shared_world','alpasim_mtgs_shared_world_v2','alpasim_mtgs_cache_guard'):
  lines=(Path(spec['out_root'])/'jobs.tsv').read_text().splitlines()
  assert len(lines)==1 and spec['gpus']==[5] and spec['maximum_optimizer_updates']==0
  name,gpu,command=lines[0].split('\t',2);argv=shlex.split(command)
  variant=spec['first_run_memory_probe'];v2=variant!='alpasim_mtgs_shared_world';guard=variant=='alpasim_mtgs_cache_guard'
  out=ROOT/({'alpasim_mtgs_shared_world':'operations/alpasim_mtgs_same_world_20261126','alpasim_mtgs_shared_world_v2':'operations/alpasim_mtgs_same_world_v2_20261126','alpasim_mtgs_cache_guard':'operations/alpasim_mtgs_cache_guard_20261126'}[variant])
  script=ROOT/('tools/probe_alpasim_mtgs_cache_guard_gpu.py' if guard else 'tools/probe_alpasim_mtgs_shared_world.py');pins=out/'PINS.json'
  expected_name={'alpasim_mtgs_shared_world':'alpasim_mtgs_same_world','alpasim_mtgs_shared_world_v2':'alpasim_mtgs_same_world_v2','alpasim_mtgs_cache_guard':'alpasim_mtgs_cache_guard'}[variant]
  assert Path(spec['out_root']).resolve()==out and name==expected_name and gpu=='5'
  assert hashlib.sha256(script.read_bytes()).hexdigest()==spec['script_sha256']
  assert hashlib.sha256(pins.read_bytes()).hexdigest()==spec['pins_sha256']
  w=ROOT/'operations/navhard_baseline_selection_20261125/worldengine_62c1_model_action_acquisition_t3_20261125/results/worlds.json'
  ref=ROOT/'operations/navhard_baseline_selection_20261125/worldengine_62c1_model_action_t3_render_20261125/renders/summary.json'
  env=['env','OMP_NUM_THREADS=4','OPENBLAS_NUM_THREADS=4','MKL_NUM_THREADS=4','CUDA_HOME=/usr/local/cuda','TORCH_CUDA_ARCH_LIST=8.0','MAX_JOBS=4',f'TORCH_EXTENSIONS_DIR={ROOT}/envs/torch_extensions',f'PYTHONPATH={ROOT}/envs/renderer_packages']
  if v2: env += [f'PATH={ROOT}/envs/renderer_packages/bin:/root/miniconda3/envs/navsim/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin']
  assert argv==env+['timeout','--signal=TERM','--kill-after=15s','600s','/root/miniconda3/envs/navsim/bin/python',str(script),'--worlds',str(w),'--worldengine-summary',str(ref),'--pins',str(pins),'--output',str(out/'results')]
  minimum=max(spec['minimum_free_mb'],32*1024)
  return {'authorization':str(path),'admission_kind':'bounded_AlpaSim_MTGS_same_scene_component',
   'torch_allocator_cap_bytes':8*1024**3,'native_cuda_not_allocator_capped':True,
   'maximum_optimizer_updates':0,'maximum_wall_seconds':615,'minimum_free_mb':minimum}
 if spec.get('first_run_memory_probe') in ('streetworld_visual_v2','streetworld_hug_anchor','streetworld_background_probe','streetworld_nosky_probe','streetworld_bbox_mask_probe'):
  lines=(Path(spec['out_root'])/'jobs.tsv').read_text().splitlines()
  assert len(lines)==1 and spec['gpus']==[1] and spec['maximum_optimizer_updates']==0
  name,gpu,command=lines[0].split('\t',2);argv=shlex.split(command)
  expected_path=':'.join(str(ROOT/p) for p in ('tools','envs/streetworld_nvdiffrast','envs/streetworld_packages','repos/StreetWorld-inspection/submodules/fast-gauss-paral','repos/StreetWorld-inspection/submodules/st-renderer/src'))
  variant=spec['first_run_memory_probe'];anchor=variant!='streetworld_visual_v2'
  expected_name={'streetworld_visual_v2':'streetworld_visual_v2','streetworld_hug_anchor':'streetworld_hug_anchor','streetworld_background_probe':'streetworld_background_probe','streetworld_nosky_probe':'streetworld_nosky_probe','streetworld_bbox_mask_probe':'streetworld_bbox_mask_probe'}[variant]
  watchdog={'streetworld_visual_v2':'streetworld_visual_probe_watchdog.py','streetworld_hug_anchor':'streetworld_hug_anchor_watchdog.py','streetworld_background_probe':'streetworld_background_watchdog.py','streetworld_nosky_probe':'streetworld_nosky_watchdog.py','streetworld_bbox_mask_probe':'streetworld_bbox_mask_watchdog.py'}[variant]
  visual={'streetworld_visual_v2':'streetworld_0071_visual_probe_v2.py','streetworld_hug_anchor':'streetworld_0071_hug_anchor.py','streetworld_background_probe':'streetworld_0071_background_probe.py','streetworld_nosky_probe':'streetworld_0071_nosky_probe.py','streetworld_bbox_mask_probe':'streetworld_0071_bbox_mask_probe.py'}[variant]
  assert name==expected_name and gpu=='1'
  assert argv==['env','OMP_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1',f'PYTHONPATH={expected_path}',
    'timeout','--signal=TERM','--kill-after=20s','630s','/root/miniconda3/envs/ddp/bin/python',
    str(ROOT/'tools'/watchdog)]
  for script,digest in spec['pinned_scripts_sha256'].items():
   assert Path(script).resolve().is_relative_to(ROOT/'tools')
   assert hashlib.sha256(Path(script).read_bytes()).hexdigest()==digest
  assert len(spec['pinned_scripts_sha256'])==3
  required={str(ROOT/'tools'/s) for s in [watchdog,visual,'streetworld_egl_guard.py']}
  assert set(spec['pinned_scripts_sha256'])==required
  receipt=json.loads((ROOT/'operations/streetworld_egl_interop_v2_20261126/results/summary.json').read_text())
  assert receipt['status']=='passed' and receipt['cuda_visible_device_0_pci']=='0000:16:00.0'
  if anchor:
   visual_receipt=json.loads((ROOT/'operations/streetworld_0071_visual_probe_v2_20261126/results/summary.json').read_text())
   monitor_receipt=json.loads((ROOT/'operations/streetworld_0071_visual_probe_v2_20261126/WATCHDOG.json').read_text())
   assert visual_receipt['status']=='rendered_visual_probe_only' and monitor_receipt['reason']=='child_exit' and monitor_receipt['child_returncode']==0
  if variant in ('streetworld_background_probe','streetworld_nosky_probe','streetworld_bbox_mask_probe'):
   r=json.loads((ROOT/'operations/streetworld_0071_hug_anchor_20261126/results/summary.json').read_text())
   assert r['status']=='rendered_visual_probe_only' and r['old_ghost_case']['previous_A_max_abs_diff']==0
  if variant in ('streetworld_nosky_probe','streetworld_bbox_mask_probe'):
   r=json.loads((ROOT/'operations/streetworld_0071_background_probe_20261126/results/summary.json').read_text())
   assert r['status']=='rendered_visual_probe_only' and r['background_only_available'] is True
  if variant=='streetworld_bbox_mask_probe':
   r=json.loads((ROOT/'operations/streetworld_0071_nosky_probe_20261126/results/summary.json').read_text())
   assert r['status']=='rendered_visual_probe_only' and r['sky_restoration_max_abs_diff']==0
  minimum=max(spec['minimum_free_mb'],24*1024)
  return {'authorization':str(path),'admission_kind':'bounded_streetworld_visual_only',
   'torch_allocator_cap_bytes':8*1024**3,'native_graphics_not_allocator_capped':True,
   'aggregate_free_watchdog_floor_MiB':16384,'aggregate_free_drop_stop_MiB':10240,
   'maximum_optimizer_updates':0,'maximum_wall_seconds':650,'minimum_free_mb':minimum}
 if spec.get('first_run_memory_probe') in ('streetworld_egl_interop_tiny','streetworld_egl_interop_tiny_v2'):
  lines=(Path(spec['out_root'])/'jobs.tsv').read_text().splitlines()
  assert len(lines)==1 and spec['gpus']==[1] and spec['maximum_optimizer_updates']==0
  name,gpu,command=lines[0].split('\t',2);argv=shlex.split(command)
  expected_path=':'.join(str(ROOT/p) for p in ('tools','envs/streetworld_packages','repos/StreetWorld-inspection/submodules/fast-gauss-paral'))
  variant=spec['first_run_memory_probe']
  expected_name='streetworld_egl_interop' if variant=='streetworld_egl_interop_tiny' else 'streetworld_egl_interop_v2'
  expected_script='streetworld_egl_interop_probe.py' if variant=='streetworld_egl_interop_tiny' else 'streetworld_egl_interop_probe_v2.py'
  assert name==expected_name and gpu=='1'
  assert argv==['env','OMP_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1',f'PYTHONPATH={expected_path}',
    'timeout','--signal=TERM','--kill-after=15s','120s','/root/miniconda3/envs/ddp/bin/python',
    str(ROOT/'tools'/expected_script)]
  minimum=max(spec['minimum_free_mb'],24*1024)
  return {'authorization':str(path),'admission_kind':'bounded_tiny_EGL_CUDA_interop_only',
   'explicit_gl_buffer_bytes':4096,'surface_wh':[16,16],
   'native_driver_allocation_not_allocator_capped':True,'measured_peak_allocated_bytes':None,
   'maximum_optimizer_updates':0,'maximum_wall_seconds':135,'minimum_free_mb':minimum}
 if spec.get('first_run_memory_probe') in ('hugsim_native_forward_12GiB','hugsim_cleanroom_forward_12GiB','hugsim_vehicle_forward_12GiB','hugsim_interaction_forward_12GiB','hugsim_front_leader_forward_12GiB','hugsim_visibility_forward_12GiB','hugsim_observed_6s_forward_12GiB','hugsim_future_poison_forward_12GiB'):
  # First CUDA use in the task-local HUGSIM environment: one bounded renderer
  # qualification only. Never infer a measured peak from another renderer.
  lines=(Path(spec['out_root'])/'jobs.tsv').read_text().splitlines()
  assert len(lines)==1 and len(spec['gpus'])==1
  name,gpu,command=lines[0].split('\t',2);argv=shlex.split(command)
  variants={'hugsim_native_forward_12GiB':('hugsim_native_renderer_smoke','smoke_hugsim_native_renderer.py'),
            'hugsim_cleanroom_forward_12GiB':('hugsim_cleanroom_renderer_witness','smoke_hugsim_native_renderer_cleanroom.py'),
            'hugsim_vehicle_forward_12GiB':('hugsim_vehicle_renderer_smoke','smoke_hugsim_vehicle_asset.py'),
            'hugsim_interaction_forward_12GiB':('hugsim_interaction_renderer_probe','render_hugsim_interaction_probe.py'),
            'hugsim_front_leader_forward_12GiB':('hugsim_front_leader_renderer_probe','render_hugsim_front_leader_probe.py'),
            'hugsim_visibility_forward_12GiB':('hugsim_vehicle_visibility','audit_hugsim_vehicle_visibility.py'),
            'hugsim_observed_6s_forward_12GiB':('hugsim_observed_6s_renderer','render_hugsim_front_leader_observed_6s.py'),
            'hugsim_future_poison_forward_12GiB':('hugsim_future_poison_renderer','render_hugsim_future_poison.py')}
  expected_name,script=variants[spec['first_run_memory_probe']]
  assert name==expected_name and int(gpu)==spec['gpus'][0]
  assert argv[:4]==['timeout','--signal=TERM','--kill-after=15s','600s']
  assert argv[4:6]==[str(ROOT/'envs/hugsim_py39/bin/python'),str(ROOT/'tools'/script)]
  assert len(argv)==6 and spec['maximum_optimizer_updates']==0
  minimum=max(spec['minimum_free_mb'],12*1024+8192)
  return {'authorization':str(path),'admission_kind':'bounded_first_HUGSIM_renderer_inference',
          'torch_allocator_cap_bytes':12*1024**3,'native_and_shared_headroom_MiB':8192,
          'maximum_optimizer_updates':0,'maximum_wall_seconds':615,'minimum_free_mb':minimum,
          'measured_peak_allocated_bytes':None}
 if spec.get('first_run_memory_probe')=='drivevla_m0_forward_16GiB':
  lines=(Path(spec['out_root'])/'jobs.tsv').read_text().splitlines()
  assert len(lines)==1 and len(spec['gpus'])==1
  name,gpu,command=lines[0].split('\t',2);argv=shlex.split(command)
  assert name=='drivevla_m0_forward_smoke' and int(gpu)==spec['gpus'][0]
  assert argv[:4]==['timeout','--signal=TERM','--kill-after=15s','600s']
  assert argv[4:6]==['/root/miniconda3/envs/ddp/bin/python',str(ROOT/'tools/smoke_drivevla_m0_navhard.py')]
  minimum=max(spec['minimum_free_mb'],16*1024+8192)
  return {'authorization':str(path),'admission_kind':'bounded_first_M0_inference_only',
          'torch_allocator_cap_bytes':16*1024**3,'native_and_shared_headroom_MiB':8192,
          'maximum_optimizer_updates':0,'maximum_wall_seconds':615,
          'measured_peak_allocated_bytes':None,'minimum_free_mb':minimum}
 if spec.get('first_run_memory_probe')=='chainflow_train_acquisition_24GiB':
  # Forward-only acquisition has a different peak from online backward. Bound
  # its first measured run instead of inventing a smaller measured receipt.
  lines=(Path(spec['out_root'])/'jobs.tsv').read_text().splitlines()
  assert len(lines)==1 and len(spec['gpus'])==1
  name,gpu,command=lines[0].split('\t',2)
  argv=shlex.split(command)
  assert name=='chainflow_train_acquisition' and int(gpu)==spec['gpus'][0]
  assert str(ROOT/'tools/infer_chainflow_train_states.py') in argv
  assert argv[argv.index('--manifest')+1]==str(ROOT/'data/manifests/chainflow_first13_train_inputs_20261125.json')
  assert argv[argv.index('--allocator-cap-gib')+1]=='24'
  assert argv[:4]==['timeout','--signal=TERM','--kill-after=15s','600s']
  minimum=max(spec['minimum_free_mb'],24*1024+8192)
  return {'authorization':str(path),'admission_kind':'bounded_first_VLA_forward_only_measurement',
          'torch_allocator_cap_bytes':24*1024**3,'native_and_shared_headroom_MiB':8192,
          'maximum_optimizer_updates':0,'maximum_wall_seconds':615,
          'measured_peak_allocated_bytes':None,'minimum_free_mb':minimum}
 if spec.get('first_run_memory_probe')=='chainflow_online_two_updates_32GiB':
  # First online/backward measurement for this model has no measured peak.
  # The exact two-update qualification caps its own Torch allocator at32GiB,
  # with at least8GiB outside that cap. Existing occupants are untouched.
  lines=(Path(spec['out_root'])/'jobs.tsv').read_text().splitlines()
  assert len(lines)==1 and len(spec['gpus'])==1
  name,gpu,command=lines[0].split('\t',2)
  argv=shlex.split(command)
  assert name=='chainflow_online_qualification' and int(gpu)==spec['gpus'][0]
  assert str(ROOT/'tools/qualify_chainflow_online.py') in argv
  assert argv[argv.index('--manifest')+1]==str(ROOT/'data/manifests/c1_source7cb_state_inputs_v1.json')
  assert argv[argv.index('--allocator-cap-gib')+1]=='32'
  assert argv[:4]==['timeout','--signal=TERM','--kill-after=15s','600s']
  minimum=max(spec['minimum_free_mb'],32*1024+8192)
  return {'authorization':str(path),'admission_kind':'bounded_first_VLA_memory_measurement',
          'torch_allocator_cap_bytes':32*1024**3,'native_and_shared_headroom_MiB':8192,
          'maximum_optimizer_updates':2,'maximum_wall_seconds':615,
          'measured_peak_allocated_bytes':None,'minimum_free_mb':minimum}
 if spec.get('first_run_memory_probe'):
  # A first backward pass cannot have a measured peak yet. Permit only this
  # fixed two-update research probe, whose Torch allocator is capped at12GiB.
  # This is explicitly not a fabricated measured-memory receipt.
  assert spec['first_run_memory_probe']=='policy_image_gradient_two_updates_12GiB'
  lines=(Path(spec['out_root'])/'jobs.tsv').read_text().splitlines()
  assert len(lines)==1 and len(spec['gpus'])==1
  name,gpu,command=lines[0].split('\t',2)
  argv=shlex.split(command)
  assert name=='image_policy_gradient' and int(gpu)==spec['gpus'][0]
  assert str(ROOT/'tools/qualify_policy_image_training.py') in argv
  assert argv[argv.index('--manifest')+1]==str(ROOT/'data/manifests/c1_source7cb_state_inputs_v1.json')
  minimum=max(spec['minimum_free_mb'],12*1024+8192)
  return {'authorization':str(path),'admission_kind':'bounded_first_memory_measurement',
          'torch_allocator_cap_bytes':12*1024**3,'native_and_shared_headroom_MiB':8192,
          'maximum_optimizer_updates':2,'measured_peak_allocated_bytes':None,
          'minimum_free_mb':minimum}
 measured=Path(spec['measured_memory_summary']).resolve()
 assert measured.is_relative_to(ROOT/'operations')
 evidence=json.loads(measured.read_text())
 assert evidence['status']=='passed'
 peak=evidence['peak_allocated_bytes']
 assert isinstance(peak,int) and peak>0
 assert spec.get('memory_measurement_scope')
 if spec.get('bounded_m0_inference_cap_gib') is not None:
  # The same 100-scene run measured a larger peak than the first 3-scene smoke.
  # The production forward sets a hard 16GiB Torch cap; reserve another 8GiB
  # for native allocations and other users, and allow only this inference job.
  assert spec['bounded_m0_inference_cap_gib']==16 and peak<16*1024**3
  assert measured==ROOT/'operations/navhard_baseline_selection_20261125/m0_throughput_probe/predictions/summary.json'
  assert len(spec['gpus'])==1 and spec['maximum_optimizer_updates']==0
  lines=(Path(spec['out_root'])/'jobs.tsv').read_text().splitlines()
  assert len(lines)==1
  name,gpu,cmd=lines[0].split('\t',2);argv=shlex.split(cmd)
  assert name=='m0_navhard_remaining' and int(gpu)==spec['gpus'][0]
  assert argv[:6]==['timeout','--signal=TERM','--kill-after=15s','7200s','/root/miniconda3/envs/ddp/bin/python',str(ROOT/'tools/infer_drivevla_m0_navhard.py')]
  assert argv[argv.index('--observations')+1]==str(ROOT/'operations/navhard_baseline_selection_20261125/full_input_export/observations/observations.json')
  assert argv[argv.index('--exclude-summary')+1]==str(measured)
  assert '--limit' not in argv and '--shard-index' not in argv and '--shard-count' not in argv
  assert argv[argv.index('--output')+1]==str(Path(spec['out_root'])/'predictions')
  minimum=max(spec['minimum_free_mb'],16*1024+8192)
  return {'authorization':str(path),'admission_kind':'measured_M0_forward_with_explicit_allocator_ceiling',
          'measured_memory_summary':str(measured),'measured_peak_allocated_bytes':peak,
          'torch_allocator_cap_bytes':16*1024**3,'native_and_shared_headroom_MiB':8192,
          'maximum_optimizer_updates':0,'maximum_wall_seconds':7215,'minimum_free_mb':minimum,
          'memory_measurement_scope':spec['memory_measurement_scope']}
 if spec.get('bounded_torch_allocator_cap_gib') is not None:
  # The existing online/backward peak is known, but doubling it exceeds
  # available shared capacity even though a hard32GiB allocator ceiling fits.
  # This exception is solely for this bounded, reviewed same-model pilot;
  # retain the generic2xpeak rule for every other runtime.
  assert spec['bounded_torch_allocator_cap_gib']==32 and peak<32*1024**3
  assert measured==ROOT/'operations/chainflow_online_qualification_20261125T013607Z/result/summary.json'
  assert 1<=len(spec['gpus'])<=4 and spec['maximum_optimizer_updates']<=50
  assert len(set(spec['gpus']))==len(spec['gpus']), 'One bounded online job per admitted GPU'
  lines=(Path(spec['out_root'])/'jobs.tsv').read_text().splitlines()
  assert len(lines)==len(spec['gpus'])
  for line in lines:
   argv=shlex.split(line.split('\t',2)[2])
   assert argv[:4]==['timeout','--signal=TERM','--kill-after=15s','600s']
   assert argv[4:6]==[PYTHON,str(ROOT/'tools/train_online_vla_recovery.py')]
   assert argv[argv.index('--allocator-cap-gib')+1]=='32'
   plan=json.loads(Path(argv[argv.index('--plan')+1]).read_text())
   assert plan['schema']=='joint_vla_g_first_pilot_v1' and plan['formal_experiment'] is False
   assert 1<=len(plan['schedule'])<=spec['maximum_optimizer_updates']
  minimum=max(spec['minimum_free_mb'],32*1024+8192)
  return {'authorization':str(path),'admission_kind':'measured_same_online_model_with_explicit_allocator_ceiling',
          'measured_memory_summary':str(measured),'measured_peak_allocated_bytes':peak,
          'torch_allocator_cap_bytes':32*1024**3,'native_and_shared_headroom_MiB':8192,
          'maximum_optimizer_updates_per_job':spec['maximum_optimizer_updates'],
          'maximum_wall_seconds_per_job':615,'minimum_free_mb':minimum,
          'memory_measurement_scope':spec['memory_measurement_scope']}
 minimum=max(spec['minimum_free_mb'], math.ceil(2*peak/(1024**2))+8192)
 return {'authorization':str(path),'measured_memory_summary':str(measured),
         'memory_measurement_scope':spec['memory_measurement_scope'],
         'measured_peak_allocated_bytes':peak,'minimum_free_mb':minimum}


def main():
 p=argparse.ArgumentParser();p.add_argument('spec',type=Path);args=p.parse_args()
 spec=json.loads(args.spec.read_text());out=Path(spec['out_root']).resolve()
 require_current_resource_permission(socket.gethostname())
 assert out.is_relative_to(ROOT/'operations') and (out/'jobs.tsv').exists()
 assert not (out/'launcher.pid').exists(), 'Already launched'
 policy=Path('/mnt/project/server_dispatch_policy.json').read_bytes()
 json.loads(policy)
 probe=json.loads(subprocess.check_output([PYTHON,str(ROOT/'tools/probe_resources.py')],text=True))
 host=socket.gethostname();assert host==spec['hostname'] and host in BINDINGS
 uid,node=BINDINGS[host];assert probe['pod_uids_from_mountinfo']==[uid]
 assert probe['shared_brief_visible']
 sharing=sharing_admission(spec,host)
 gpus={};apps={}
 for line in probe['gpu']['stdout'].splitlines():
  fields=[s.strip() for s in line.split(',')]
  gpus[int(fields[0])]={'uuid':fields[1],'free_mb':int(fields[5])}
 for line in probe['compute_apps']['stdout'].splitlines():
  fields=[s.strip() for s in line.split(',')]
  apps.setdefault(fields[3],[]).append(int(fields[0]))
 checked={}
 for gpu in spec['gpus']:
  required=sharing['minimum_free_mb'] if sharing else spec['minimum_free_mb']
  assert gpus[gpu]['free_mb']>=required, f'GPU {gpu} has insufficient free memory: {gpus[gpu]["free_mb"]} < {required} MiB'
  occupied=apps.get(gpus[gpu]['uuid'],[])
  checked[str(gpu)]=[]
  for pid in occupied:
   try:cmd=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
   except FileNotFoundError:continue
   assert sharing or any(path in cmd for path in spec['allowed_existing_command_paths']),f'Unknown occupant {pid}: {cmd}'
   checked[str(gpu)].append({'pid':pid,'cmd':cmd})
 lines=(out/'jobs.tsv').read_text().splitlines()
 manifest_gpus=[int(line.split('\t',2)[1]) for line in lines if line.split('\t',2)[1]!='-']
 assert sorted(manifest_gpus)==sorted(spec['gpus'])
 assert not ((out/'jobs.tsv').stat().st_mode&0o222),'Manifest must be read-only'
 command=[PYTHON,LAUNCHER,'--jobs-tsv',str(out/'jobs.tsv'),'--out-root',str(out),
          '--stagger-seconds',str(spec.get('stagger_seconds',0)),'--poll-seconds','2','--stop-on-launch-failure']
 (out/'resource_probe.json').write_text(json.dumps(probe,indent=2))
 with (out/'launcher.log').open('x') as log:
  process=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,
                           stderr=subprocess.STDOUT,start_new_session=True)
 (out/'launcher.pid').write_text(str(process.pid)+'\n')
 receipt={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'hostname':host,
          'pod_uid':uid,'authorized_node_binding':node,'node_verification':'UID/hostname match to authorized binding; direct API unavailable',
          'pid':process.pid,'pgid':os.getpgid(process.pid),'command':command,'default_wait':True,
          'dispatch_policy_sha256':hashlib.sha256(policy).hexdigest(),'spec':spec,'preserved_occupants':checked,
          'resource_sharing':sharing}
 (out/'launch_receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))

if __name__=='__main__':main()
