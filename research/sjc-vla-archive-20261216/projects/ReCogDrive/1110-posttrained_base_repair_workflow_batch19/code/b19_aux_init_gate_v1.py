"""DSW only: new native G in A3 factory, exact initialization and real backward."""
from b19_common import *
import argparse,fcntl

def main(branch):
    lock=(B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX)
    os.environ['B19_BRANCH']=branch;sys.path.insert(0,str(ROOT/'frozen/workflow_v1'))
    import b13_common as ctx
    assert ctx.TASKROOT==ROOT and ctx.RUN==branch_root(branch)
    ctx.environment('aux_init_DSW/'+branch)
    import torch,numpy as np
    from b13_il_core import make_model
    from b19_model_v1 import Model
    from b10_driver_teacher import sample_chain
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    cfg=read(ROOT/f'configs/{branch}_K32_L1_S20261027.json');model=make_model(cfg).cuda().eval()
    native=Model(branch);case=read(branch_root(branch)/'pairs/CASES.json')['cases'][0];native.prepare(case)
    assert model.calls==3 and not torch.count_nonzero(model.bridge['noise'].weight)
    assert all(torch.equal(p,native.head.state_dict()[k]) for k,p in model.head.state_dict().items())
    with torch.no_grad():endpoint,plan=sample_chain(model.head,native.z,native.aux,case['token'])
    error=float((plan-native.predict(None,case['token'])).abs().max());assert error==0
    probe=np.load(W/'1031-latent_selection_bottleneck_batch10/shared_assets/probe_noise/formal/draws.npy',mmap_mode='r')
    e=dict(z=native.z,mask=native.mask[None],aux=native.aux,delta=torch.zeros(1,1,384,device='cuda'),
        probe=torch.tensor(np.array(probe[case['global_index']]),device='cuda')[None])
    before=model.frozen_hash();o=model(e);loss=16*(o['endpoints'][:,:,-1]-endpoint[2][None,None]).square().mean()
    loss.backward();gradient=float(torch.nn.utils.clip_grad_norm_([p for p in model.bridge.parameters() if p.requires_grad],1.,error_if_nonfinite=True))
    assert gradient>0 and model.frozen_hash()==before and model.head.feature_encoder.weight.grad is None
    save(branch_root(branch)/'acceptance/A3_FACTORY_DSW_V1.json',dict(status='PASS_B19_A3_OWN_NATIVE_INITIALIZATION_AND_BACKWARD',
         branch=branch,seed=20261027,native_G_chain_error=error,loss=float(loss),gradient=gradient,
         updated_projector_frozen=True,noise_adapter_zero=True,all_head_state_matches_new_Base=True))
    print('B19_A3_FACTORY_DSW_PASS',branch,gradient,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--branch',required=True,choices=BRANCHES);main(p.parse_args().branch)
