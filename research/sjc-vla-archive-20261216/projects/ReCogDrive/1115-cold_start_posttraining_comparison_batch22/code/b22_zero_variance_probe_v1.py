"""Engineering only: prove a BC update is not misclassified as an RL update."""
from b22_common_v1 import *
import fcntl

class Ready:
    def result(self,timeout):return self.value
    def __init__(self,value):self.value=value
class FlatReward:
    def submit(self,fn,job):
        return Ready(dict(rewards=[0.]*len(job['trajectories']),components=[{}]*len(job['trajectories']),
            incoming_available=job['previous'] is not None,outgoing_available=job['following'] is not None,
            CPU_seconds=0.,wall_seconds=0.,snapshot=job['snapshot']))

def main():
    setup('zero_variance_probe');lock=(B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX)
    import torch
    from b22_model_v2 import Model,Reader
    torch.set_num_threads(1);torch.cuda.set_device(0);torch.manual_seed(SEED)
    source=ROOT/'engineering/training_inputs_v1/COMPLETE.json';reader=Reader('B22-GRPO-NAT',engineering=source)
    ids=read(source)['current_indices'][1:2];model=Model(dict(kind='GRPO'),reader,FlatReward())
    model.prepare_context(ids,0,'engineering_flat_reward_only');value=model(reader.batch(ids))
    params=[p for p in model.parameters() if p.requires_grad]
    with torch._dynamo.config.patch(disable=True):
        policy=torch.autograd.grad(model.last_losses['policy'],params,retain_graph=True,allow_unused=True)
        reference=torch.autograd.grad(model.last_losses['reference_BC'],params,allow_unused=True)
    norm=lambda values:float(torch.sqrt(sum(v.detach().float().square().sum() for v in values if v is not None)))
    pn,bn=norm(policy),norm(reference)
    assert pn==0. and bn>0.
    assert model.details['zero_variance_group_fraction']==1. and model.details['actual_policy_logprob_gradient_group_fraction']==0.
    save(ROOT/'acceptance/ZERO_VARIANCE_BRANCH_DSW_V1.json',dict(status='PASS_ZERO_REWARD_VARIANCE_POLICY_ZERO_REFERENCE_NONZERO',time=stamp(),
         policy_parameter_gradient_norm=pn,reference_parameter_gradient_norm=bn,details=model.details,
         total_loss_can_be_nonzero_without_RL_signal=True,engineering_mock_reward_only_not_production_supervision=True))
    print('B22_ZERO_VARIANCE_POLICY_VS_REFERENCE_PASS',pn,bn,flush=True)

if __name__=='__main__':main()
