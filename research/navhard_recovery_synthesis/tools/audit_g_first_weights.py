"""CPU comparison of actual pilot trainable weights to public initialization."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from chainflow_online_learning import ROOT, TRAIN_ROLES, parameter_role


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    assert not args.output.exists()
    torch.set_num_threads(4)
    reference=torch.load(ROOT/'checkpoints/chainflow/stage2_navtrainval_9485.ckpt',map_location='cpu',weights_only=False)['state_dict']
    qualification=json.loads((ROOT/'operations/chainflow_online_qualification_20261125T013607Z/result/summary.json').read_text())
    result={'status':'running','test_data_used':False,'GPU_hours':0,'arms':{},
            'scope':'Direct CPU comparison of every saved trainable parameter against public initialization and actual optimizer-step counters. Frozen foundation/scorer tensors are not exported by this checkpoint and are not directly re-compared here.'}
    with safe_open(ROOT/'checkpoints/chainflow/vlm_2b/model.safetensors',framework='pt',device='cpu') as vlm:
        for arm,phase in [('real_only','remaining'),('random_synthesis','first'),('model_selected_synthesis','remaining')]:
            summary=json.loads((args.run_root/phase/arm/'summary.json').read_text())
            assert summary['status']=='passed' and summary['optimizer_updates']==50
            checkpoint=torch.load(summary['checkpoint'],map_location='cpu',weights_only=False)
            assert checkpoint['schema']=='joint_vla_g_first_checkpoint_v1' and checkpoint['arm']==arm
            assert checkpoint['total_optimizer_updates']==50 and checkpoint['seed']==20261125
            groups={role:{'numel':0,'tensors':0,'changed_tensors':0,'max_abs_delta':0.} for role in TRAIN_ROLES}
            for name,value in checkpoint['trainable_state'].items():
                role=parameter_role(name);assert role in TRAIN_ROLES
                if name.startswith('planner.'):
                    original=reference['_chainflow_vla_model.'+name[len('planner.'):]]
                else:
                    assert name.startswith('vlm.model.mlp1.')
                    original=vlm.get_tensor(name[len('vlm.model.'):])
                original=original.to(dtype=value.dtype)
                assert original.shape==value.shape and torch.isfinite(value).all()
                delta=float((value.float()-original.float()).abs().max())
                entry=groups[role];entry['numel']+=value.numel();entry['tensors']+=1
                entry['changed_tensors']+=int(not torch.equal(original,value))
                entry['max_abs_delta']=max(entry['max_abs_delta'],delta)
            for role,stats in groups.items():
                assert stats['numel']==qualification['parameter_counts'][role]
                assert stats['changed_tensors']>0 and stats['max_abs_delta']>0
            steps=sorted({int(state['step']) for state in checkpoint['optimizer']['state'].values()})
            assert steps and max(steps)==50
            assert all(k in checkpoint for k in ['rng_python','rng_numpy','rng_torch','rng_cuda'])
            result['arms'][arm]={'checkpoint':summary['checkpoint'],'groups':groups,
                                 'optimizer_step_values':steps,'all_five_groups_changed':True,
                                 'trainable_parameter_count':sum(g['numel'] for g in groups.values())}
            del checkpoint
    assert not torch.cuda.is_initialized()
    result.update(status='passed',CUDA_initialized=False)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'status':result['status'],'arms':{a:{'all_five_groups_changed':v['all_five_groups_changed'],'trainable_parameter_count':v['trainable_parameter_count']} for a,v in result['arms'].items()}}))


if __name__=='__main__':main()
