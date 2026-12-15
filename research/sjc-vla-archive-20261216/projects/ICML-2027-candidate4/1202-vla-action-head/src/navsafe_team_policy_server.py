"""Line-JSON policy worker for the native ReCogDrive IL head or a project plug-in."""
import argparse
import contextlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import traceback


def native_il():
    import torch
    w=Path('/mnt/workspace/ReCogDrive')
    dr=Path('/mnt/yehr_workspace/DrivoR')
    run=w/'1102-repair_framework_consolidation_batch13/stage8_multi_experts/IL_v2/run_v1'
    frozen=w/'1106-il_v2_k32_cross_benchmark_evaluation/transfer_final_10275c316f'
    engine=Path(os.environ['NAVSAFE_TEAM_ENGINE'])
    sys.path[:0]=[str(p) for p in (engine/'runtime_code',engine,dr,dr/'nuplan-devkit',run/'code',
        w/'1102-navsim_v2_epdms_evaluation/frozen_code/r031',
        w/'1101-repair_selection_integration_batch11/frozen_code/r099',
        w/'1031-latent_selection_bottleneck_batch10/frozen_code/r048',
        w/'1028-drivor_trajectory_selection_batch8/stage2/frozen_code/r022',
        w/'1016-rl_representation_analysis/code/upstream',w/'1016-rl_representation_analysis/deps',
        w/'1016-rl_representation_analysis/code',w/'1018-representation_repair_batch2/code')]
    import common
    common.compatibility()
    from hg_runtime_native_v2 import Runtime
    from observation_bridge import make_payload
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    manifest=json.loads((frozen/'resources/MODEL_FINAL.json').read_bytes())
    entry=dict(next(e for e in manifest['policies'] if e['policy']=='IL_REPAIR'),Base_only=True)
    runtime=Runtime(entry)
    if not runtime.base or any(getattr(runtime,k) is not None for k in ('model','parts','multi')):
        raise ValueError('Expected the unrepaired, single-candidate IL baseline exactly')
    print(f'[POLICY] historical IL base; native_head_source={runtime.cfg.get("native_head_source")}; simulator S0',file=sys.stderr)
    def predict(*,image,history,status,scenario,frame,seed):
        payload=make_payload(image,history,status,scenario=scenario,frame=frame,seed=seed)
        result=runtime.run(payload,variant='batch_kv_overlap',output_noise=0)
        if result['choice']!=0 or result['candidates']!=1:
            raise ValueError('The IL baseline must yield the single unmodified diffusion trajectory')
        return result['trajectory']
    return predict


def plugin():
    task=Path(__file__).resolve().parents[1]
    path=Path(os.environ['NAVSAFE_TEAM_CALLBACK']).resolve()
    if not path.is_relative_to(task) or path.suffix!='.py' or not path.is_file():
        raise ValueError('Place the callback module inside this task')
    spec=importlib.util.spec_from_file_location('candidate4_policy_callback',path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    instance=module.create_policy()
    if not callable(instance):
        raise TypeError('create_policy() must return the RGB/state-to-single-trajectory callable')
    return instance


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy',choices=('il-base','callback'),required=True)
    args=parser.parse_args()
    # Native PPU libraries can write directly to fd 1 during their first forward.
    # Reserve the original pipe for the line protocol before loading either model.
    protocol_output=os.fdopen(os.dup(sys.stdout.fileno()),'w',encoding='utf-8',buffering=1)
    sys.stdout.flush()
    os.dup2(sys.stderr.fileno(),sys.stdout.fileno())
    with contextlib.redirect_stdout(sys.stderr):
        import numpy as np
        predict=native_il() if args.policy=='il-base' else plugin()
    print('READY',file=protocol_output,flush=True)
    for line in sys.stdin:
        try:
            item=json.loads(line)
            rgb=np.load(item['image_npy'],allow_pickle=False)
            h=np.asarray(item['history'],dtype=np.float64)
            s=np.asarray(item['status'],dtype=np.float64)
            if rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[-1]!=3 or h.shape!=(4,3) or s.shape!=(8,):
                raise ValueError('Unexpected NavSafe RGB, history or current status shape')
            if not np.isfinite(h).all() or not np.isfinite(s).all() or not np.allclose(h[-1],0,atol=1e-6):
                raise ValueError('Require finite, current ego-local status')
            with contextlib.redirect_stdout(sys.stderr):
                traj=np.asarray(predict(image=rgb,history=h,status=s,scenario=str(item['scenario']),
                                        frame=int(item['frame']),seed=int(item['seed'])),dtype=np.float64)
            if traj.shape!=(8,3) or not np.isfinite(traj).all():
                raise ValueError('Expected one finite 8×3 native plan at 0.5 s intervals')
            from navsafe_candidate_trace import record
            record(image=rgb,history=h,status=s,trajectory=traj,scenario=item['scenario'],frame=item['frame'],seed=item['seed'])
            response={'trajectory':traj.tolist(),'choice':0,'candidates':1}
        except Exception as exc:
            response={'error':str(exc),'traceback':traceback.format_exc()}
        print(json.dumps(response,allow_nan=False,separators=(',',':')),file=protocol_output,flush=True)


if __name__=='__main__':
    main()
