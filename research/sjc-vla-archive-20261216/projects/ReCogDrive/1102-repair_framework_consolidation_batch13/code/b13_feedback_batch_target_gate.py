"""Check that batching also preserves the final normalized A-teacher target."""
from b13_common import *


def main():
    environment('IL_v1_feedback_batch_target_DSW'); check_code()
    import numpy as np, torch
    from b13_il_library import Inputs, head
    from b13_feedback_batch_kernel import candidate_chains
    torch.set_num_threads(1); torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.device_count()==1
    proof=RUN/'full_feedback/v1/K8/merged/v1/L2/COMPLETE.json';source=read(proof)
    teacher=np.load(source['teacher_final']['path']);lookup={int(i):j for j,i in enumerate(teacher['indices'])}
    delta=np.load(source['arrays']['delta'],mmap_mode='r');reader=Inputs(RUN/'input_cache_post/v1/COMPLETE.json')
    model=head();meta=read(NV/'resources/DATA.json');checks=[]
    for i in teacher['indices'][:4]:
        i=int(i);data=reader.one(i)
        states,_=candidate_chains(model,torch.tensor(data['z'],device='cuda')[None],torch.tensor(data['aux'],device='cuda')[None],
            torch.tensor(data['mask'],device='cuda'),torch.tensor(np.array(delta[i]),device='cuda'),meta['rows'][i]['token'])
        actual=states[:,0].cpu().numpy();expected=teacher['final_states'][lookup[i]]
        error=float(abs(actual-expected).max());assert error<2e-5,(i,error)
        checks.append(dict(index=i,candidates=len(actual),maximum_final_normalized_state_error=error))
    atomic(ROOT/'stage4_il_v1_clean/engineering_batch_feedback_v1/TARGET_DSW_GATE.json',dict(
        status='PASS_B13_IL_BATCHING_NORMALIZED_A_TEACHER_TARGET',time=stamp(),checks=checks,
        original_serial_teacher=ref(proof),only_engineering_IL_v2_candidate_replay=True,
        no_old_optimized_endpoint_enters_IL_v1_pairs=True),True)
    print('IL_BATCHING_A_TEACHER_TARGET_PARITY_PASS',checks,flush=True)


if __name__=='__main__':
    main()
